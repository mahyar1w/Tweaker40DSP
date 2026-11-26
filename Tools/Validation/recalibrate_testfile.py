"""Fit the two amp engines against AIDA-X renders of a recorded guitar input."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import ctypes as ct
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np
from scipy.io import wavfile
from scipy.optimize import minimize
from scipy.signal import correlate, correlation_lags, welch

from Tools.Validation.aidax_ref import load_model
from Tools.Validation.fit_math_amp import CENTER, NAMES, ROOT, Renderer, write_coefficients
from Tools.Validation.signals import load_di_wav


RATE = 48000
TAIL = RATE // 4
MARGIN = RATE // 200
MATH_LATENCY = 16
WARMUP = RATE // 12


def math_rows(path):
    text = path.read_text().split("kVoicings{{", 1)[1].split("}};", 1)[0]
    rows = np.array([[float(x) for x in re.findall(r"[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?", line)]
                     for line in text.splitlines() if line.strip()], dtype=np.float64)
    if rows.shape != (6, 14) or not np.isfinite(rows).all():
        raise ValueError("Expected six finite Math coefficient rows")
    return rows


def crops(x, y, start, stop, width, count):
    # A preceding slice warms the native DSP. The capture retains its full history.
    starts = np.linspace(start + WARMUP, stop - width - MARGIN, count, dtype=int)
    inputs = [np.ascontiguousarray(x[i-WARMUP:i+width+MARGIN]) for i in starts]
    refs = [y[i:i+width] for i in starts]
    return inputs, refs


def rms(y):
    return float(np.sqrt(np.mean(y*y)))


def db(x):
    return 20*np.log10(max(x, 1e-12))


def analysis(y):
    y = y - np.mean(y)
    _, density = welch(y, fs=RATE, nperseg=2048)
    bands = np.unique(np.rint(np.geomspace(4, 400, 56)).astype(int))
    log_power = 10*np.log10(np.maximum(density[bands], np.max(density)*1e-6 + 1e-14))
    n = len(y) // 480
    env = np.sqrt(np.mean(y[:n*480].reshape(-1, 480)**2, axis=1))
    return y, max(rms(y), 1e-8), log_power, env


def metrics(targets, raw, lag, gain):
    rows = []
    for (x, scale, spectrum, env), unaligned in zip(targets, raw):
        y, level, spec, envelope = analysis(gain*unaligned[WARMUP+lag:WARMUP+lag+len(x)])
        rows.append((rms(x-y)**2/scale**2, rms(spec-spectrum), rms(envelope-env)/scale, db(level/scale)))
    return np.mean(rows, axis=0)


def align(targets, raw):
    votes = np.zeros(2*MARGIN+1)
    for (x, level, _, _), y in zip(targets, raw):
        segment = y[WARMUP-MARGIN:WARMUP+len(x)+MARGIN]
        cc = correlate(segment-np.mean(segment), x, mode="valid", method="fft")
        votes += cc/max(level*rms(segment)*len(x),1e-12)
    return int(np.argmax(votes))-MARGIN


def calibration_gain(targets, raw, lag):
    ratios = []
    for (x, level, _, _), y in zip(targets, raw):
        segment = y[WARMUP+lag:WARMUP+lag+len(x)]
        ratios.append(level/max(rms(segment-np.mean(segment)),1e-10))
    return float(np.clip(np.exp(np.mean(np.log(ratios))), .05, 32.))


def render_circuit(lib, x, mode, drive=1.0, level=1.0):
    y = np.empty_like(x)
    status = lib(x, y, x.size, mode, CENTER, 0, drive, level)
    if status < 0 or not np.isfinite(y).all():
        raise RuntimeError(f"Circuit render failed with status {status} in mode {mode}")
    return y, status


def load_scaled(path):
    handle = ct.CDLL(str(path))
    func = handle.render_circuit_scaled
    array = np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS")
    func.argtypes = [array,array,ct.c_size_t,ct.c_int,array,ct.c_uint,ct.c_double,ct.c_double]
    func.restype = ct.c_int
    return func


def fit(job):
    library, mode, x, target, seed, split, out = job
    inputs, refs = crops(x, target, 0, split, RATE//8, 5)
    train = [analysis(y) for y in refs]
    renderer = Renderer(library)
    circuit = load_scaled(library)

    def score(errors, base):
        return float(np.mean(errors[:3] / np.maximum(base[:3], (.03, .5, .03))) + .04*abs(errors[3]))

    nominal = [render_circuit(circuit, z, mode)[0] for z in inputs]
    nominal_lag = align(train, nominal)
    baseline = metrics(train, nominal, nominal_lag, 1)
    best = (score(baseline, baseline), 1., 1., nominal_lag)
    for drive in (.5, .75, 1., 1.4, 2., 2.8):
        rendered = [render_circuit(circuit, z, mode, drive) for z in inputs]
        if any(status for _,status in rendered):
            continue
        raw = [v for v,_ in rendered]
        lag = align(train, raw)
        level_match = calibration_gain(train, raw, lag)
        for blend in (.35, .70, 1.):
            gain = level_match**blend
            candidate = (score(metrics(train, raw, lag, gain), baseline), drive, gain, lag)
            if candidate[0] < best[0]:
                best = candidate
    _, drive, level, circuit_lag = best

    def math_render(p):
        return [renderer.render(z, mode, p=p) for z in inputs]

    raw = math_render(seed)
    seed_lag = align(train, raw)
    base_math = metrics(train, raw, seed_lag, 1)
    best_math = (score(base_math, base_math), seed.copy(), seed_lag)
    p = seed.copy()
    p[7] *= calibration_gain(train, raw, seed_lag)
    log_idx = np.array([0, 2, 5, 8, 9, 10, 11, 12, 13])

    def coefficients(z):
        v = p.copy()
        v[log_idx] *= np.exp(z[:len(log_idx)])
        v[[1,3,4,6]] += z[len(log_idx):]
        return v

    def objective(z):
        v = coefficients(z)
        audio = math_render(v)
        gain = calibration_gain(train, audio, seed_lag)
        return score(metrics(train, audio, seed_lag, gain), base_math) + .035*np.mean(z*z)

    optimum = minimize(objective, np.zeros(13), method="L-BFGS-B",
                       bounds=[(-.55,.55)]*9 + [(-.35,.35),(-.17,.17),(max(-p[4],-.5),.65),(-.17,.17)],
                       options={"maxiter": 24, "eps": 2e-4, "ftol": 1e-5})
    for candidate in (p, coefficients(optimum.x)):
        audio = math_render(candidate)
        lag = align(train, audio)
        gain = calibration_gain(train, audio, lag)
        trial = (score(metrics(train, audio, lag, gain), base_math), candidate.copy(), lag)
        trial[1][7] *= gain
        if trial[0] < best_math[0]:
            best_math = trial
    _, fitted_math, math_lag = best_math

    # Render the entire recording after the fit. The last 30% was never used above.
    start = split + RATE // 4
    end = len(x)
    holdout = [analysis(target[start:end])]

    def heldout(audio, lag):
        raw = audio[start-WARMUP:end+MARGIN]
        return metrics(holdout, [raw], lag, 1)

    extended = np.pad(x, (0, TAIL + MATH_LATENCY))
    circuit_old, old_status = render_circuit(circuit, extended, mode)
    circuit_new, new_status = render_circuit(circuit, extended, mode, drive, level)
    math_old = renderer.render(extended, mode, p=seed)
    math_new = renderer.render(extended, mode, p=fitted_math)
    if new_status:
        raise RuntimeError(f"{NAMES[mode]} fitted circuit had {new_status} failed samples")
    # Fixed FIR latency is compensated in the exports; the metrics use training lags.
    for name,audio in (("aidax",target), ("circuit",circuit_new), ("math",math_new[MATH_LATENCY:])):
        checked = audio[:len(x)+TAIL]
        if not np.isfinite(checked).all():
            raise ValueError(f"{NAMES[mode]} {name} output is not finite")
        wavfile.write(out/f"{NAMES[mode]}-{name}.wav", RATE, checked.astype(np.float32))
    before_c, after_c = heldout(circuit_old, nominal_lag), heldout(circuit_new, circuit_lag)
    before_m, after_m = heldout(math_old, seed_lag), heldout(math_new, math_lag)
    print(NAMES[mode], "circuit", before_c.round(3), "->", after_c.round(3),
          "math", before_m.round(3), "->", after_m.round(3), flush=True)
    return (drive, level), fitted_math, (before_c, after_c, before_m, after_m), (old_status,new_status)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("recording", type=Path)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--math-baseline", type=Path, default=ROOT/"Source/Math/MathCoefficients.h")
    ap.add_argument("--reference-renders", type=Path,
                    help="Reuse AIDA-X array renders of this exact recording with the same tail padding")
    args = ap.parse_args()
    x,sr = load_di_wav(args.recording)
    if sr != RATE or len(x) < 3*RATE:
        raise ValueError("The 48 kHz calibration requires at least three seconds of input")
    args.output.mkdir(parents=True, exist_ok=True)
    seeds = math_rows(args.math_baseline)
    split = int(.70*len(x))

    with tempfile.TemporaryDirectory(prefix="tw40-recording-fit-") as tmp:
        library = Path(tmp)/"fit.so"
        subprocess.run(["c++","-std=c++20","-O3","-shared","-fPIC","-fvisibility=hidden",
                        "-I"+str(ROOT/"Source"),str(ROOT/"Tools/Validation/math_amp_harness.cpp"),
                        "-o",str(library)],check=True)
        jobs = []
        for mode,name in enumerate(NAMES):
            model = load_model(ROOT/"References/AIDA-X"/f"tw40_{name}_deerinkstudios.json")
            if args.reference_renders is not None:
                ref = np.load(args.reference_renders/f"{model.name}.npy",allow_pickle=False)
            else:
                ref = model.evaluate(np.pad(x,(0,TAIL+MATH_LATENCY)))
            if ref.shape != (x.size+TAIL+MATH_LATENCY,) or not np.isfinite(ref).all():
                raise ValueError(f"Invalid reference render for {model.name}")
            jobs.append((library,mode,x,ref,seeds[mode],split,args.output))
        with ProcessPoolExecutor(max_workers=3) as pool:
            results = list(pool.map(fit,jobs))

    write_coefficients(args.output/"MathCoefficients.h", [p for _,p,_,_ in results])
    lines = ["#pragma once", "", "#include <array>", "", "namespace tweaker40::amp {", "",
             "// Input and output multipliers relative to nominal plugin calibration.",
             "inline constexpr std::array<std::array<double, 2>, 6> kReferenceCalibration{{"]
    for (drive,level),_,_,_ in results:
        lines.append(f"    {{{drive:.12g}, {level:.12g}}},")
    lines += ["}};", "", "} // namespace tweaker40::amp"]
    (args.output/"ReferenceCalibration.h").write_text("\n".join(lines)+"\n")

    report = ["# testfile.wav recalibration", "",
              f"The fit used five excerpts from the first {split/RATE:.3f} seconds of the recording. "
              f"The held-out comparison starts at {split/RATE+.25:.3f} seconds and runs to the end. "
              "Both plugins use 50% knob positions, Vintage mode and default switches. AIDA-X evaluated the original 48 kHz recording offline.",
              "", "The error columns report waveform ESR, spectral error in dB, normalized envelope error, and signed RMS level error in dB. "
              "The metric pass removes DC and uses each engine's training-selected lag. The test receives no additional gain fit.",
              "", "| Mode | Engine | Before | After | Solver failures before / after |",
              "|---|---|---|---|---:|"]
    def fmt(row):
        return " / ".join(f"{x:.3f}" for x in row)
    for name,(_,_,(bc,ac,bm,am),(old,new)) in zip(NAMES,results):
        report += [f"| {name} | Circuit | {fmt(bc)} | {fmt(ac)} | {old} / {new} |",
                   f"| {name} | Math | {fmt(bm)} | {fmt(am)} | — |"]
    report += ["", "The companion float WAVs preserve actual output levels and include a quarter-second tail. "
               "The Math export compensates its 16 samples of FIR latency. The circuit calibration uses input and output gain multipliers."]
    (args.output/"comparison.md").write_text("\n".join(report)+"\n")


if __name__ == "__main__":
    main()
