"""Fit the independent Math amp offline and score it on unseen 48 kHz signals."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import ctypes as ct
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from scipy.optimize import minimize
from scipy.signal import correlate, correlation_lags

from Tools.Validation.aidax_ref import load_all_models
from Tools.Validation.signals import log_sweep, multitone, sine, synthetic_guitar_di


ROOT = Path(__file__).resolve().parents[2]
NAMES = ("california_clean", "california_crunch", "blues_deluxe", "blues_solo",
         "british_rhythm", "british_lead")
CENTER = np.full(5, .5)
INITIAL = np.array([65, .2, 5, .05, 1., 1.8, .05, 1., 55, 5500, 1., 1., 1., 1.])
LOW = np.array([8, -.90, .15, -.60, 0, .15, -.65, .04, 8, 800, .10, .10, .10, .10])
HIGH = np.array([550, 3.5, 30, .60, 8, 10, .65, 8., 500, 20000, 5., 5., 5., 5.])
WARMUP = 384
MARGIN = 240


class Renderer:
    def __init__(self, path):
        dylib = ct.CDLL(str(path))
        array = np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS")
        args = [array, array, ct.c_size_t, ct.c_int, array, ct.c_uint]
        self.math = dylib.render_math
        self.math.argtypes = [*args, ct.POINTER(ct.c_double)]
        self.math.restype = None
        self.circuit = dylib.render_circuit
        self.circuit.argtypes = args
        self.circuit.restype = ct.c_int

    def render(self, x, mode, pots=CENTER, switches=0, p=None, circuit=False):
        y = np.empty_like(x)
        if circuit:
            errors = self.circuit(x, y, len(x), mode, pots, switches)
            if errors or not np.isfinite(y).all():
                raise ValueError(f"Circuit render failed for mode {mode}, switches {switches}: {errors}")
        else:
            ptr = None if p is None else p.ctypes.data_as(ct.POINTER(ct.c_double))
            self.math(x, y, len(x), mode, pots, switches, ptr)
        return y


def stimuli(train):
    tones = [(160, .08), (720, .35), (1600, .70)] if train else [(240, .12), (990, .25), (2550, .55)]
    inputs = [sine(f, .065, amplitude=a) for f, a in tones]
    inputs += [
        log_sweep(70 if train else 95, 5800 if train else 7600, .11, amplitude=.14 if train else .24),
        multitone([113, 317, 851, 2219] if train else [137, 389, 971, 2789], .09, amplitude=.5),
        synthetic_guitar_di(duration_s=.19, f0_hz=110 if train else 147, amplitude=.63, seed=0 if train else 41),
        synthetic_guitar_di(duration_s=.18, f0_hz=165 if train else 196, amplitude=.28, seed=7 if train else 73),
    ]
    return [np.ascontiguousarray(np.pad(x, (WARMUP, MARGIN))) for x in inputs]


def rms(x):
    return float(np.sqrt(np.mean(x * x)))


def centered(x):
    return x - np.mean(x)


def envelope(x):
    frame = 240
    pad = (-len(x)) % frame
    return np.sqrt(np.mean(np.pad(x, (0, pad)).reshape(-1, frame) ** 2, axis=1))


def spectrum(x):
    magnitude = np.abs(np.fft.rfft(np.hanning(len(x)) * x, n=8192))
    indices = np.unique(np.rint(np.geomspace(12, 1600, 76)).astype(int))
    return np.log(np.maximum(magnitude[indices], max(magnitude.max() * .002, 1e-8)))


def aligned(x, lag):
    return centered(x[WARMUP + lag : len(x) - MARGIN + lag])


def alignment(ref, raw):
    scores = np.zeros(2 * MARGIN + 1)
    for x, y in zip(ref, raw):
        xc, yc = centered(x[WARMUP:]), centered(y[WARMUP:])
        lags = correlation_lags(len(yc), len(xc))
        scores += correlate(yc, xc, method="fft")[abs(lags) <= MARGIN] / max(np.linalg.norm(xc) * np.linalg.norm(yc), 1e-12)
    lag = int(np.argmax(scores)) - MARGIN
    yy = [aligned(y, lag) for y in raw]
    xx = [aligned(x, 0) for x in ref]
    gain = sum(np.dot(x,y) / max(np.dot(x,x),1e-12) for x,y in zip(xx,yy))
    gain /= max(sum(np.dot(y,y) / max(np.dot(x,x),1e-12) for x,y in zip(xx,yy)), 1e-12)
    return lag, float(np.clip(gain, .02, 20))


def features(ref):
    return [(x, rms(x), spectrum(x), envelope(x)) for x in [aligned(r, 0) for r in ref]]


def error(target, raw, lag, gain):
    rows = []
    for (x, ref_rms, spec, env), raw_y in zip(target, raw):
        y = aligned(raw_y, lag) * gain
        rows.append((np.mean((x-y)**2) / max(ref_rms**2,1e-12),
                     rms(spectrum(y) - spec),
                     rms(envelope(y)-env) / max(ref_rms, 1e-9)))
    return np.mean(rows, axis=0)


def fit_one(job):
    lib, mode, tag, x, refs, x_test, refs_test, iterations = job
    render = Renderer(lib)
    target, target_test = features(refs), features(refs_test)
    # Establish the closest circuit reference position using training signals alone.
    pot_candidates = [CENTER, *[np.array([g, m, .5, .5, .5]) for g in (.30,.70) for m in (.35,.65)]]
    b = None
    for pots in pot_candidates:
        raw = [render.render(s, mode, pots, circuit=True) for s in x]
        lag, gain = alignment(refs, raw)
        e = error(target, raw, lag, gain)
        if b is None or np.sum(e) < np.sum(b[0]):
            b = (e, lag, gain, pots)
    baseline_train, base_lag, base_gain, pots = b
    base_test = error(target_test, [render.render(s, mode, pots, circuit=True) for s in x_test], base_lag, base_gain)
    scale = np.maximum(baseline_train, .02)

    # One fixed topology and parameter bounds for all six regions of the front panel.
    init = INITIAL.copy()
    init[2] = 8 if mode % 2 else 3
    log_indices = [0,2,5,7,8,9,10,11,12,13]
    lo, hi = LOW.copy(), HIGH.copy()
    lo[log_indices], hi[log_indices] = np.log(lo[log_indices]), np.log(hi[log_indices])
    z = init.copy()
    z[log_indices] = np.log(z[log_indices])
    z = (z-lo)/(hi-lo)

    def parameters(z):
        p = lo + z*(hi-lo)
        p[log_indices] = np.exp(p[log_indices])
        return p

    def outputs(z, inputs=x):
        p = parameters(z)
        return [render.render(s, mode, pots, p=p) for s in inputs]

    z0 = z.copy()
    seed_lag, seed_gain = alignment(refs, outputs(z))
    best = None
    delay_seeds = (seed_lag, 16, 48, 80) if mode == 5 else (seed_lag,)
    for lag in dict.fromkeys(delay_seeds):
        z = z0.copy()
        gain = seed_gain
        z, lag, gain = optimize(z, lag, gain, scale, target, refs, outputs, iterations)
        score = np.mean(error(target, outputs(z), lag, gain) / scale)
        if best is None or score < best[0]:
            best = (score, z, lag, gain)
    _, z, lag, gain = best
    p = parameters(z)
    p[7] *= gain
    return p, (base_test, pots, lag, base_lag, base_gain)


def optimize(z, lag, gain, scale, target, refs, outputs, iterations):
    z0 = z.copy()
    for _ in range(2):
        def objective(v):
            raw = outputs(v)
            e = error(target, raw, lag, gain) / scale
            # Keep absolute levels close and regularize otherwise underdetermined shapes.
            level = np.mean([(np.log(max(rms(aligned(y, lag)),1e-9)/max(t[1],1e-9)))**2
                             for t,y in zip(target,raw)])
            return float(np.mean(e) + .025*level + .016*np.mean((v-z0)**2))
        result = minimize(objective, z, method="L-BFGS-B", bounds=[(0,1)]*len(z),
                          options={"maxiter": iterations, "ftol": 2e-5, "eps": 7e-5})
        z = result.x
        lag, gain = alignment(refs, outputs(z))
    return z, lag, gain


CONTROL_TONES = (107, 331, 1147, 4373)
CONTROL_SIGNAL = multitone(CONTROL_TONES, .14, amplitude=.28)
CONTROL_N = len(CONTROL_SIGNAL) // 2
CONTROL_BASIS = np.exp(-2j*np.pi*np.outer(CONTROL_TONES, np.arange(CONTROL_N))/48000)


def control_levels(render, mode, pots=CENTER, switches=0, p=None, circuit=False):
    y = render.render(CONTROL_SIGNAL, mode, pots, switches, p=p, circuit=circuit)[-CONTROL_N:]
    return 20*np.log10(np.maximum(np.abs(CONTROL_BASIS @ y)/CONTROL_N,1e-9))


def guide_control_centers(render, results):
    params = [p.copy() for p,_ in results]
    anchors = [data[1].copy() for _,data in results]

    def adjust(mode, index, objective, transform, lower):
        original = anchors[mode][index]
        p = params[mode]
        if objective(p) >= 0:
            return
        lo, hi = lower, original
        if objective(transform(p, original, lo)) >= 0:
            for _ in range(12):
                mid = (lo+hi)*.5
                if objective(transform(p, original, mid)) >= 0:
                    lo = mid
                else:
                    hi = mid
        params[mode] = transform(p, original, lo)
        anchors[mode][index] = lo

    def master_transform(p, old, new):
        p = p.copy()
        p[5] *= (.10 + 1.80*old) / (.10 + 1.80*new)
        p[7] *= (.02 + 1.96*old) / (.02 + 1.96*new)
        return p

    # The circuit-derived EQ defines the control movement around the fit anchor.
    for clean in (0, 2, 4):
        clean_db = np.mean(control_levels(render, clean, p=params[clean]))
        def hot_level(p):
            return np.mean(control_levels(render, clean+1, p=p)) - clean_db - 1
        adjust(clean+1, 1, hot_level, master_transform, .04)
    return params, anchors


def control_measurements(render):
    rows = []
    for mode in range(6):
        for circuit in (True, False):
            def levels(pots=CENTER, switches=0):
                return control_levels(render, mode, pots, switches, circuit=circuit)
            center = levels()
            moves = []
            for i in range(5):
                lo,hi = CENTER.copy(),CENTER.copy()
                lo[i],hi[i] = .10,.90
                delta = levels(hi) - levels(lo)
                moves.append(float(np.mean(delta) if i < 2 else delta[{2:0,3:2,4:3}[i]]))
            for k,lo,hi in ((1,0,3),(2,3,0),(4,0,3),(8,2,0)):
                delta = levels(switches=(k|1)) - levels(switches=1) if k == 4 else levels(switches=k) - center
                moves.append(float(delta[lo] - delta[hi]))
            def voice_levels(other_mode):
                return control_levels(render, other_mode, circuit=circuit)
            hot_delta = voice_levels(mode | 1) - voice_levels(mode & ~1)
            moves.append(float(np.mean(hot_delta)))
            for voicing in (2, 4):
                voice_delta = voice_levels(voicing + mode % 2) - voice_levels(mode % 2)
                moves.append(float(voice_delta[0] - voice_delta[3]))
            rows.append((mode, "Circuit" if circuit else "Math", *moves))
    return rows


def write_coefficients(path, fits):
    s = (ROOT/"Source/Math/MathCoefficients.h").read_text()
    start = s.index("kVoicings{{") + len("kVoicings{{")
    end = s.index("\n}};", start)
    line = lambda values: ", ".join(format(float(v), ".12g") for v in values)
    rows = [f"    {{{line(p[:10])}, {{{line(p[10:])}}}}}," for p in fits]
    path.write_text(s[:start] + "\n" + "\n".join(rows) + s[end:])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--coefficients", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--iterations", type=int, default=45)
    args = ap.parse_args()
    models = {m.name.removeprefix("tw40_").removesuffix("_deerinkstudios"): m
              for m in load_all_models(ROOT/"References/AIDA-X")}
    train, test = stimuli(True), stimuli(False)
    with tempfile.TemporaryDirectory(prefix="tweaker40-math-fit-") as tmp:
        lib = Path(tmp)/"fit.so"
        cmd = ["c++","-std=c++20","-O3","-shared","-fPIC","-fvisibility=hidden","-I"+str(ROOT/"Source"),
               str(ROOT/"Tools/Validation/math_amp_harness.cpp"),"-o",str(lib)]
        subprocess.run(cmd,check=True)
        holdout_targets = [[models[name].evaluate(x) for x in test] for name in NAMES]
        jobs = [(lib,i,name,train,[models[name].evaluate(x) for x in train],
                 test,holdout_targets[i],args.iterations) for i,name in enumerate(NAMES)]
        with ProcessPoolExecutor(max_workers=min(3,os.cpu_count() or 1)) as pool:
            results = list(pool.map(fit_one,jobs))
        reference = Renderer(lib)
        params, anchors = guide_control_centers(reference, results)
        write_coefficients(args.coefficients,params)
        # Rebuild with the emitted rows so the control check exercises the shipped configuration.
        include = Path(tmp)/"include"/"Math"
        include.mkdir(parents=True)
        (include/"MathAmp.h").write_text((ROOT/"Source/Math/MathAmp.h").read_text())
        (include/"MathCoefficients.h").write_text(args.coefficients.read_text())
        final_lib = Path(tmp)/"fitted.so"
        subprocess.run(cmd[:6] + ["-I"+str(include.parent)] + cmd[6:-1] + [str(final_lib)], check=True)
        actual = Renderer(final_lib)
        for i, (p, metadata) in enumerate(results):
            probe = train[0]
            expected = reference.render(probe, i, metadata[1], p=p)
            anchored = reference.render(probe, i, anchors[i], p=params[i])
            shipped = actual.render(probe, i, anchors[i])
            np.testing.assert_allclose(anchored, expected, atol=1e-11, rtol=1e-10)
            np.testing.assert_allclose(shipped, anchored, atol=1e-10, rtol=1e-10)
        controls = control_measurements(actual)
        scores_by_capture = []
        for i, (_, (baseline, _, lag, _, _)) in enumerate(results):
            target = features(holdout_targets[i])
            y = [actual.render(x, i, anchors[i]) for x in test]
            fit = error(target, y, lag, 1)
            level = np.mean([20*np.log10(max(rms(aligned(raw,lag)),1e-9)/max(t[1],1e-9))
                             for t,raw in zip(target,y)])
            scores_by_capture.append((float(np.mean(fit / np.maximum(baseline,.02))), baseline, fit, level))
            print(f"{NAMES[i]}: {scores_by_capture[-1][0]:.4f}", flush=True)

    lines = ["# Tweaker 40 Math fitting report", "",
             "Held-out 48 kHz results use control positions, gain, and delay selected on training signals. "
             "The score averages waveform energy error, log-spectrum RMS error, and RMS envelope error, each divided by the calibrated circuit baseline with a 0.02 floor.",
             "", "| Capture | Relative score | Circuit ESR / spectrum / envelope | Math ESR / spectrum / envelope | Math level error |",
             "|---|---:|---|---|---:|"]
    scores = []
    for name,(score,baseline,fit,level) in zip(NAMES,scores_by_capture):
        scores.append(score)
        triplet = lambda x: " / ".join(f"{v:.3f}" for v in x)
        lines.append(f"| {name} | {score:.3f} | {triplet(baseline)} | {triplet(fit)} | {level:+.2f} dB |")
    median = float(np.median(scores))
    improved = sum(s < 1 for s in scores)
    passed = median <= .85 and improved >= 5 and max(scores) <= 1.10
    lines += ["",f"Median improvement **{100*(1-median):.1f}%**. Improved captures **{improved}/6**. Worst relative score **{max(scores):.3f}**. Tonal gate **{'PASS' if passed else 'FAIL'}**.",
              "", "## Control sweep", "", "Values show dB movement on the selected band or band contrast. Deep is measured from Tight engaged. The final columns show Hot minus Clean overall and the AC and BRIT low-to-high contrasts relative to USA. Positive values for the knob columns indicate increased gain or band energy.",
              "", "| Mode | Engine | Gain | Master | Bass | Mid | Treble | Tight | Bright | Deep | Modern | Hot vs Clean | AC vs USA | BRIT vs USA |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for mode,engine,*deltas in controls:
        lines.append(f"| {NAMES[mode]} | {engine} | " + " | ".join(f"{v:+.2f}" for v in deltas) + " |")
    controls_ok = all(
        all(abs(a) < .15 or a*b > 0 for a,b in zip(before[2:],after[2:]))
        for before,after in zip(controls[::2],controls[1::2])
    )
    lines += ["",f"Control direction gate **{'PASS' if controls_ok else 'FAIL'}**. Circuit changes below 0.15 dB are treated as neutral.",
              "", "## Estimated reference positions", "",
              "The positions below are offline fitting inputs in Gain, Master, Bass, Mid, Treble order.",
              "", "| Capture | Circuit | Math |", "|---|---|---|"]
    pos = lambda row: ", ".join(f"{x:.3f}" for x in row)
    for i,name in enumerate(NAMES):
        lines.append(f"| {name} | {pos(results[i][1][1])} | {pos(anchors[i])} |")
    args.report.write_text("\n".join(lines)+"\n")
    print(f"Median improvement {100*(1-median):.1f}%, improved {improved}/6, worst score {max(scores):.3f}")
    return 0 if passed and controls_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
