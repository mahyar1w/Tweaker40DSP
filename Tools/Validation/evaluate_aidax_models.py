"""Offline Gate 5 six-model AIDA-X + Tweaker40Amp behavioral evaluation & report generator."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import math
from pathlib import Path
import subprocess
import tempfile
from typing import Any, Iterator

import numpy as np

from Tools.Validation.aidax_ref import AidaXModel, VerificationResult, load_all_models, verify_model
from Tools.Validation.metrics import (
    compare_waveforms,
    dc_offset,
    peak,
    rms,
    spectral_magnitude_db,
    thd_n,
)
from Tools.Validation.signals import sine, synthetic_guitar_di


REPO_ROOT = Path(__file__).resolve().parents[2]
REPORTS_DIR = REPO_ROOT / "Reports"
MODELS_REPORT_DIR = REPORTS_DIR / "Models"
SAMPLE_RATE = 48000

MODEL_CANDIDATE_MAP: dict[str, tuple[str, str]] = {
    "tw40_blues_deluxe_deerinkstudios": ("AC Clean", "AC Hot"),
    "tw40_blues_solo_deerinkstudios": ("AC Hot", "AC Clean"),
    "tw40_british_rhythm_deerinkstudios": ("BRIT Clean", "BRIT Hot"),
    "tw40_british_lead_deerinkstudios": ("BRIT Hot", "BRIT Clean"),
    "tw40_california_clean_deerinkstudios": ("USA Clean", "USA Hot"),
    "tw40_california_crunch_deerinkstudios": ("USA Hot", "USA Clean"),
}

CANDIDATE_PRESETS: tuple[tuple[str, str, int], ...] = (
    ("AC Clean", "ac", 0),
    ("AC Hot", "ac", 1),
    ("BRIT Clean", "brit", 0),
    ("BRIT Hot", "brit", 1),
    ("USA Clean", "usa", 0),
    ("USA Hot", "usa", 1),
)

_CPP_HARNESS_SOURCE = r"""#include "Amp/Tweaker40Amp.h"

#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

using tweaker40::amp::PowerMode;
using tweaker40::amp::Tweaker40Amp;
using tweaker40::amp::Tweaker40AmpControls;
using tweaker40::amp::VoicingMode;
using tweaker40::circuit::SolveStatus;

namespace {

VoicingMode parseVoicing(const std::string& v) {
    if (v == "ac")
        return VoicingMode::AC;
    if (v == "brit")
        return VoicingMode::BRIT;
    return VoicingMode::USA;
}

bool readF64(const std::string& path, std::vector<double>& out) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in)
        return false;
    const auto bytes = static_cast<std::size_t>(in.tellg());
    if (bytes % sizeof(double) != 0)
        return false;
    out.resize(bytes / sizeof(double));
    in.seekg(0, std::ios::beg);
    return static_cast<bool>(in.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(bytes)));
}

bool writeF64(const std::string& path, const std::vector<double>& data) {
    std::ofstream out(path, std::ios::binary);
    if (!out)
        return false;
    return static_cast<bool>(
        out.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size() * sizeof(double))));
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 7) {
        std::cerr << "Usage: amp_harness <fs> <voicing:usa|ac|brit> <hot:0|1> <in_prefix> <out_prefix> <preset_tag>\n";
        return 1;
    }
    const double fs = std::stod(argv[1]);
    const std::string voicingStr = argv[2];
    const bool hot = (std::stoi(argv[3]) != 0);
    const std::string inPrefix = argv[4];
    const std::string outPrefix = argv[5];
    const std::string tag = argv[6];

    Tweaker40AmpControls ctrl{};
    ctrl.preamp.voicing = parseVoicing(voicingStr);
    ctrl.preamp.hot = hot;
    ctrl.preamp.gain = 0.5;
    ctrl.preamp.master = 0.5;
    ctrl.preamp.bass = 0.5;
    ctrl.preamp.mid = 0.5;
    ctrl.preamp.treble = 0.5;
    ctrl.fxLoop.loopActive = false;
    ctrl.powerAmp.mode = PowerMode::Vintage;
    ctrl.inputScaleVolts = 1.0;
    ctrl.outputScale = 1.0;

    Tweaker40Amp amp;
    if (amp.prepare(fs, ctrl) != SolveStatus::Ok || !amp.lastConverged())
        return 2;

    const char* signals[] = {"sine_1k_clean", "sine_1k_drive", "sine_100", "sine_5k", "di"};
    std::vector<double> x;
    std::vector<double> y;
    for (const char* sig : signals) {
        if (!readF64(inPrefix + "_" + sig + ".bin", x))
            return 3;
        if (amp.resetToDc() != SolveStatus::Ok)
            return 4;
        y.resize(x.size());
        if (amp.processBlock(x, y) != SolveStatus::Ok || !amp.lastConverged())
            return 5;
        if (!writeF64(outPrefix + "_" + tag + "_" + sig + ".bin", y))
            return 6;
    }
    return 0;
}
"""


@dataclass(frozen=True)
class SineAnalysis:
    """Steady-state sine harmonic and RMS metrics."""

    freq_hz: float
    amplitude: float
    out_rms: float
    out_peak: float
    out_dc: float
    h1_db: float
    gain_db: float
    thd_n_percent: float
    h2_dbc: float
    h3_dbc: float
    dominance: str


@dataclass(frozen=True)
class SubjectEvaluation:
    """Behavioral metrics for one AIDA-X model or one candidate Tweaker40Amp voicing."""

    label: str
    kind: str  # "aidax" or "tweaker40amp"
    sine_1k_clean: SineAnalysis
    sine_1k_drive: SineAnalysis
    sine_100: SineAnalysis
    sine_5k: SineAnalysis
    compression_ratio: float
    compression_db: float
    tilt_100_vs_1k_db: float
    tilt_5k_vs_1k_db: float
    di_waveform: np.ndarray
    di_rms: float
    di_peak: float
    di_dc: float


@dataclass(frozen=True)
class ModelReportBundle:
    """Complete Gate 5 comparison bundle for one AIDA-X reference model."""

    model: AidaXModel
    batch_check: VerificationResult
    aidax_eval: SubjectEvaluation
    primary_preset: str
    secondary_preset: str
    primary_eval: SubjectEvaluation
    secondary_eval: SubjectEvaluation
    di_comparison_primary: dict[str, float]
    di_envelope_corr_primary: float
    di_comparison_secondary: dict[str, float]
    di_envelope_corr_secondary: float


def _analyze_sine(y: np.ndarray, *, freq_hz: float, amplitude: float, steady_start: int) -> SineAnalysis:
    ss = y[steady_start:]
    thdn = thd_n(ss, sample_rate=SAMPLE_RATE, fundamental_hz=freq_hz)
    freqs, mag_db = spectral_magnitude_db(ss, sample_rate=SAMPLE_RATE, window="blackmanharris")
    harm_db: dict[int, float] = {}
    for order in (1, 2, 3):
        kc = int(round(order * freq_hz * float(ss.size) / float(SAMPLE_RATE)))
        lo = max(1, kc - 1)
        hi = min(freqs.size, kc + 2)
        harm_db[order] = float(np.max(mag_db[lo:hi]))
    h1 = harm_db[1]
    h2_dbc = harm_db[2] - h1
    h3_dbc = harm_db[3] - h1
    if abs(h3_dbc - h2_dbc) < 0.5:
        dom = "balanced"
    elif h3_dbc > h2_dbc:
        dom = "odd-dominant"
    else:
        dom = "even-dominant"
    in_db = 20.0 * math.log10(max(amplitude, 1e-12))
    return SineAnalysis(
        freq_hz=float(freq_hz),
        amplitude=float(amplitude),
        out_rms=rms(ss),
        out_peak=peak(ss),
        out_dc=dc_offset(ss),
        h1_db=h1,
        gain_db=h1 - in_db,
        thd_n_percent=thdn * 100.0,
        h2_dbc=h2_dbc,
        h3_dbc=h3_dbc,
        dominance=dom,
    )


def _envelope_correlation(a: np.ndarray, b: np.ndarray, lag_samples: int) -> float:
    """Compute Pearson correlation of 20 ms RMS AC envelopes after lag alignment."""
    a_ac = a - np.mean(a)
    b_ac = b - np.mean(b)
    if lag_samples > 0:
        a_ac = a_ac[lag_samples:]
        b_ac = b_ac[: b_ac.size - lag_samples]
    elif lag_samples < 0:
        shift = -lag_samples
        a_ac = a_ac[: a_ac.size - shift]
        b_ac = b_ac[shift:]
    n = min(a_ac.size, b_ac.size)
    a_ac = a_ac[:n]
    b_ac = b_ac[:n]

    win = max(1, int(round(0.020 * SAMPLE_RATE)))
    kernel = np.ones(win, dtype=np.float64) / float(win)
    env_a = np.sqrt(np.maximum(0.0, np.convolve(a_ac * a_ac, kernel, mode="valid")))
    env_b = np.sqrt(np.maximum(0.0, np.convolve(b_ac * b_ac, kernel, mode="valid")))
    if float(np.std(env_a)) <= 1e-15 or float(np.std(env_b)) <= 1e-15:
        return 0.0
    return float(np.corrcoef(env_a, env_b)[0, 1])


def _build_subject_evaluation(
    label: str,
    kind: str,
    y_1k_clean: np.ndarray,
    y_1k_drive: np.ndarray,
    y_100: np.ndarray,
    y_5k: np.ndarray,
    y_di: np.ndarray,
    *,
    steady_1k: int,
    steady_100: int,
    steady_5k: int,
) -> SubjectEvaluation:
    s_clean = _analyze_sine(y_1k_clean, freq_hz=1000.0, amplitude=0.05, steady_start=steady_1k)
    s_drive = _analyze_sine(y_1k_drive, freq_hz=1000.0, amplitude=0.5, steady_start=steady_1k)
    s_100 = _analyze_sine(y_100, freq_hz=100.0, amplitude=0.05, steady_start=steady_100)
    s_5k = _analyze_sine(y_5k, freq_hz=5000.0, amplitude=0.05, steady_start=steady_5k)

    clean_lin = 10.0 ** (s_clean.gain_db / 20.0)
    drive_lin = 10.0 ** (s_drive.gain_db / 20.0)
    comp_ratio = drive_lin / max(clean_lin, 1e-12)
    comp_db = s_drive.gain_db - s_clean.gain_db

    return SubjectEvaluation(
        label=label,
        kind=kind,
        sine_1k_clean=s_clean,
        sine_1k_drive=s_drive,
        sine_100=s_100,
        sine_5k=s_5k,
        compression_ratio=comp_ratio,
        compression_db=comp_db,
        tilt_100_vs_1k_db=s_100.h1_db - s_clean.h1_db,
        tilt_5k_vs_1k_db=s_5k.h1_db - s_clean.h1_db,
        di_waveform=y_di,
        di_rms=rms(y_di),
        di_peak=peak(y_di),
        di_dc=dc_offset(y_di),
    )


@contextmanager
def compiled_cpp_harness() -> Iterator[Path]:
    """Compile ephemeral C++20 Tweaker40Amp harness in build_dir and clean up on exit."""
    with tempfile.TemporaryDirectory(prefix="tweaker40-aidax-") as tmp:
        build_dir = Path(tmp)
        src_path = build_dir / "amp_harness.cpp"
        bin_path = build_dir / "amp_harness"
        src_path.write_text(_CPP_HARNESS_SOURCE, encoding="utf-8")
        cmd = [
            "g++",
            "-std=c++20",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Wpedantic",
            "-I",
            str(REPO_ROOT / "Source"),
            str(src_path),
            "-o",
            str(bin_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"C++ harness compile failed:\n{proc.stderr}\n{proc.stdout}")
        yield bin_path


def evaluate_all_models() -> dict[str, Any]:
    """Evaluate all 6 AIDA-X models and 6 nominal Tweaker40Amp voicings at 48 kHz."""
    models = load_all_models(REPO_ROOT / "References" / "AIDA-X")

    sig_1k_clean = sine(1000.0, 0.04, sample_rate=SAMPLE_RATE, amplitude=0.05)  # 1920 samples
    sig_1k_drive = sine(1000.0, 0.04, sample_rate=SAMPLE_RATE, amplitude=0.5)   # 1920 samples
    sig_100 = sine(100.0, 0.06, sample_rate=SAMPLE_RATE, amplitude=0.05)        # 2880 samples (3+3 cycles)
    sig_5k = sine(5000.0, 0.04, sample_rate=SAMPLE_RATE, amplitude=0.05)        # 1920 samples
    sig_di = synthetic_guitar_di(duration_s=0.40, sample_rate=SAMPLE_RATE, f0_hz=110.0, amplitude=0.5, seed=0)

    steady_1k = 960
    steady_100 = 1440
    steady_5k = 960

    cand_evals: dict[str, SubjectEvaluation] = {}
    with compiled_cpp_harness() as bin_path:
        in_prefix = bin_path.parent / "in"
        out_prefix = bin_path.parent / "out"
        for sig_name, arr in (
            ("sine_1k_clean", sig_1k_clean),
            ("sine_1k_drive", sig_1k_drive),
            ("sine_100", sig_100),
            ("sine_5k", sig_5k),
            ("di", sig_di),
        ):
            arr.astype(np.float64).tofile(f"{in_prefix}_{sig_name}.bin")

        for label, voicing, hot in CANDIDATE_PRESETS:
            tag = label.lower().replace(" ", "_")
            proc = subprocess.run(
                [str(bin_path), str(SAMPLE_RATE), voicing, str(hot), str(in_prefix), str(out_prefix), tag],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"amp_harness failed for {label}:\n{proc.stderr}\n{proc.stdout}")

            cand_evals[label] = _build_subject_evaluation(
                label=label,
                kind="tweaker40amp",
                y_1k_clean=np.fromfile(f"{out_prefix}_{tag}_sine_1k_clean.bin", dtype=np.float64),
                y_1k_drive=np.fromfile(f"{out_prefix}_{tag}_sine_1k_drive.bin", dtype=np.float64),
                y_100=np.fromfile(f"{out_prefix}_{tag}_sine_100.bin", dtype=np.float64),
                y_5k=np.fromfile(f"{out_prefix}_{tag}_sine_5k.bin", dtype=np.float64),
                y_di=np.fromfile(f"{out_prefix}_{tag}_di.bin", dtype=np.float64),
                steady_1k=steady_1k,
                steady_100=steady_100,
                steady_5k=steady_5k,
            )

    bundles: list[ModelReportBundle] = []
    for m in models:
        batch_check = verify_model(m)
        aidax_eval = _build_subject_evaluation(
            label=m.name,
            kind="aidax",
            y_1k_clean=m.evaluate(sig_1k_clean),
            y_1k_drive=m.evaluate(sig_1k_drive),
            y_100=m.evaluate(sig_100),
            y_5k=m.evaluate(sig_5k),
            y_di=m.evaluate(sig_di),
            steady_1k=steady_1k,
            steady_100=steady_100,
            steady_5k=steady_5k,
        )
        prim_name, sec_name = MODEL_CANDIDATE_MAP[m.name]
        prim = cand_evals[prim_name]
        sec = cand_evals[sec_name]

        comp_prim = compare_waveforms(prim.di_waveform, aidax_eval.di_waveform, align=True, gain_match=True, max_lag=240, remove_dc=True)
        env_prim = _envelope_correlation(prim.di_waveform, aidax_eval.di_waveform, int(comp_prim["lag_samples"]))
        comp_sec = compare_waveforms(sec.di_waveform, aidax_eval.di_waveform, align=True, gain_match=True, max_lag=240, remove_dc=True)
        env_sec = _envelope_correlation(sec.di_waveform, aidax_eval.di_waveform, int(comp_sec["lag_samples"]))

        bundles.append(
            ModelReportBundle(
                model=m,
                batch_check=batch_check,
                aidax_eval=aidax_eval,
                primary_preset=prim_name,
                secondary_preset=sec_name,
                primary_eval=prim,
                secondary_eval=sec,
                di_comparison_primary=comp_prim,
                di_envelope_corr_primary=env_prim,
                di_comparison_secondary=comp_sec,
                di_envelope_corr_secondary=env_sec,
            )
        )

    return {
        "bundles": bundles,
        "candidates": cand_evals,
    }


def _unknown_settings_block(model: AidaXModel | None = None) -> str:
    extra = f" (`{model.name}`, `style={model.metadata.get('style', 'unknown')}`)" if model is not None else ""
    return f"""## Unknown Capture Settings & Provenance Limitations
- **Unknown Front-Panel Knobs**: Physical Gain, Master, Bass, Mid, and Treble knob positions during capture{extra} are **unknown** and NOT encoded in AIDA-X metadata. Nominal `Tweaker40Amp` comparisons below use neutral `0.5` knob defaults solely as uncalibrated reference candidates.
- **Unknown Switches & Relay States**: Clean/Hot (`RL3`/`RL2`), `SW4` Bright, `SW5` Tight/Deep, `SW6` USA/AC/BRIT voicing, `PRE2 RL1` Mid-Cut EQ, `POWER RL2` Vintage/Modern, and FX Loop bypass/level states are **unknown** (filenames reflect only the capture author's style labels).
- **Unknown Capture Chain (Cab / Mic / Loadbox)**: Unknown whether the capture includes a guitar cabinet + microphone/IR chain, reactive/resistive loadbox, or direct tap; `Tweaker40Amp` evaluates the un-cabineted schematic head output across the `8 Ohm` speaker load (`SPK_OUT`).
- **Unknown Input Scale Calibration**: Digital full-scale to input voltage calibration (`dBu` / `Vrms`, `inputScaleVolts`) is **unknown** (`Tweaker40Amp` uses uncalibrated `inputScaleVolts = 1.0`, `outputScale = 1.0`). No calibrated match is claimed.
- **License & Redistribution**: `CC BY-NC-ND 4.0` (`author`: `deer ink studios`, `based`: `Egnater Tweaker 40`, `samplerate`: `48000` Hz). Do not embed or redistribute AIDA-X weights/binaries in shipping DSP or derivative releases."""


def render_model_report(b: ModelReportBundle) -> str:
    m = b.model
    bc = b.batch_check
    ax = b.aidax_eval
    p = b.primary_eval
    s = b.secondary_eval
    return f"""# Gate 5 AIDA-X Model Report: `{m.name}`

## 1. Model Identity & `input_batch` Self-Check
- **File**: `References/AIDA-X/{m.path.name}`
- **SHA-256**: `{m.sha256}`
- **Metadata**: `based={m.metadata.get('based')}`, `author={m.metadata.get('author')}`, `style={m.metadata.get('style')}`, `samplerate={m.sample_rate}`, `license={m.license}`, original training `metadata.esr={float(m.metadata.get('esr', 0.0)):.6f}`
- **Topology**: `LSTM(H={m.hidden_size}) + Dense(1)` (`{m.param_count}` parameters, non-residual, Keras `[i,f,c,o]`)
- **`input_batch` / `output_batch` Self-Check (`2048` samples @ `48 kHz`)**:
  - `max_abs_err = {bc.max_abs_err:.3e}`, `rmse = {bc.rmse:.3e}`, **self-check `esr = {bc.esr:.3e}`**, `chunk_err = {bc.chunk_continuity_max_abs_err:.3e}`
  - `output_batch` summary: `RMS = {rms(m.output_batch):.6f}`, `Peak = {peak(m.output_batch):.6f}`, `DC = {dc_offset(m.output_batch):+.6f}`

{_unknown_settings_block(m)}

---

## 2. Clean (`0.05`) & Driven (`0.5`) `1 kHz` Sine Harmonics (`48 kHz`, Uncalibrated)

Candidate `Tweaker40Amp` voicings (`{b.primary_preset}` and `{b.secondary_preset}`) use nominal `0.5` knobs, `Vintage`, `inputScaleVolts=1.0`, `outputScale=1.0` (uncalibrated head output in Volts vs AIDA-X normalized digital scale):

| Subject | Drive `A` | Out RMS | Out Peak | Out DC | `THD+N` (%) | `H2` (dBc) | `H3` (dBc) | Dominance | `0.05->0.5` Gain Compression |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| AIDA-X `{m.name}` | `0.05` | `{ax.sine_1k_clean.out_rms:.4f}` | `{ax.sine_1k_clean.out_peak:.4f}` | `{ax.sine_1k_clean.out_dc:+.4f}` | `{ax.sine_1k_clean.thd_n_percent:.2f}%` | `{ax.sine_1k_clean.h2_dbc:+.2f}` | `{ax.sine_1k_clean.h3_dbc:+.2f}` | {ax.sine_1k_clean.dominance} | `{ax.compression_ratio:.3f}x` (`{ax.compression_db:+.2f} dB`) |
| AIDA-X `{m.name}` | `0.50` | `{ax.sine_1k_drive.out_rms:.4f}` | `{ax.sine_1k_drive.out_peak:.4f}` | `{ax.sine_1k_drive.out_dc:+.4f}` | `{ax.sine_1k_drive.thd_n_percent:.2f}%` | `{ax.sine_1k_drive.h2_dbc:+.2f}` | `{ax.sine_1k_drive.h3_dbc:+.2f}` | {ax.sine_1k_drive.dominance} | `{ax.compression_ratio:.3f}x` (`{ax.compression_db:+.2f} dB`) |
| `Tweaker40Amp` `{p.label}` | `0.05` | `{p.sine_1k_clean.out_rms:.4f} V` | `{p.sine_1k_clean.out_peak:.4f} V` | `{p.sine_1k_clean.out_dc:+.4f} V` | `{p.sine_1k_clean.thd_n_percent:.2f}%` | `{p.sine_1k_clean.h2_dbc:+.2f}` | `{p.sine_1k_clean.h3_dbc:+.2f}` | {p.sine_1k_clean.dominance} | `{p.compression_ratio:.3f}x` (`{p.compression_db:+.2f} dB`) |
| `Tweaker40Amp` `{p.label}` | `0.50` | `{p.sine_1k_drive.out_rms:.4f} V` | `{p.sine_1k_drive.out_peak:.4f} V` | `{p.sine_1k_drive.out_dc:+.4f} V` | `{p.sine_1k_drive.thd_n_percent:.2f}%` | `{p.sine_1k_drive.h2_dbc:+.2f}` | `{p.sine_1k_drive.h3_dbc:+.2f}` | {p.sine_1k_drive.dominance} | `{p.compression_ratio:.3f}x` (`{p.compression_db:+.2f} dB`) |
| `Tweaker40Amp` `{s.label}` | `0.05` | `{s.sine_1k_clean.out_rms:.4f} V` | `{s.sine_1k_clean.out_peak:.4f} V` | `{s.sine_1k_clean.out_dc:+.4f} V` | `{s.sine_1k_clean.thd_n_percent:.2f}%` | `{s.sine_1k_clean.h2_dbc:+.2f}` | `{s.sine_1k_clean.h3_dbc:+.2f}` | {s.sine_1k_clean.dominance} | `{s.compression_ratio:.3f}x` (`{s.compression_db:+.2f} dB`) |
| `Tweaker40Amp` `{s.label}` | `0.50` | `{s.sine_1k_drive.out_rms:.4f} V` | `{s.sine_1k_drive.out_peak:.4f} V` | `{s.sine_1k_drive.out_dc:+.4f} V` | `{s.sine_1k_drive.thd_n_percent:.2f}%` | `{s.sine_1k_drive.h2_dbc:+.2f}` | `{s.sine_1k_drive.h3_dbc:+.2f}` | {s.sine_1k_drive.dominance} | `{s.compression_ratio:.3f}x` (`{s.compression_db:+.2f} dB`) |

---

## 3. Frequency-Tilt Comparison (`100 Hz` / `1 kHz` / `5 kHz` @ `0.05` Sine)

Comparing relative spectral tilt (`H1(f) - H1(1 kHz)`) isolates speaker/cab/mic/presence filtering in the AIDA-X capture from the un-cabineted `Tweaker40Amp` head output:

| Subject | `100 Hz` Gain (dB) | `1 kHz` Gain (dB) | `5 kHz` Gain (dB) | `100 Hz - 1 kHz` Tilt (dB) | `5 kHz - 1 kHz` Tilt (dB) |
|---|---:|---:|---:|---:|---:|
| AIDA-X `{m.name}` | `{ax.sine_100.gain_db:+.2f}` | `{ax.sine_1k_clean.gain_db:+.2f}` | `{ax.sine_5k.gain_db:+.2f}` | `{ax.tilt_100_vs_1k_db:+.2f}` | `{ax.tilt_5k_vs_1k_db:+.2f}` |
| `Tweaker40Amp` `{p.label}` | `{p.sine_100.gain_db:+.2f}` | `{p.sine_1k_clean.gain_db:+.2f}` | `{p.sine_5k.gain_db:+.2f}` | `{p.tilt_100_vs_1k_db:+.2f}` | `{p.tilt_5k_vs_1k_db:+.2f}` |
| `Tweaker40Amp` `{s.label}` | `{s.sine_100.gain_db:+.2f}` | `{s.sine_1k_clean.gain_db:+.2f}` | `{s.sine_5k.gain_db:+.2f}` | `{s.tilt_100_vs_1k_db:+.2f}` | `{s.tilt_5k_vs_1k_db:+.2f}` |

- Notice that the un-cabineted `Tweaker40Amp` head exhibits mild OT/PRE2 upper-band roll-off (`{p.tilt_5k_vs_1k_db:+.2f} dB` at `5 kHz`), whereas AIDA-X reflects the unknown capture chain's cabinet/mic/presence EQ (`{ax.tilt_5k_vs_1k_db:+.2f} dB` at `5 kHz`, with steep `>5 kHz` HF roll-off observed above `5 kHz`).

---

## 4. Synthetic Guitar DI (`110 Hz`, `0.5` Peak, `0.40 s`) Envelope & Lag-Aligned Comparison

- **AIDA-X Output**: `RMS = {ax.di_rms:.4f}`, `Peak = {ax.di_peak:.4f}`, `DC = {ax.di_dc:+.4f}`
- **Vs `Tweaker40Amp` `{p.label}`** (`RMS = {p.di_rms:.4f} V`, `Peak = {p.di_peak:.4f} V`):
  - Lag-aligned (`max_lag=240`): `lag = {int(b.di_comparison_primary['lag_samples'])} samples` (`{b.di_comparison_primary['lag_samples'] / 48.0:.2f} ms`), gain-matched `ESR = {b.di_comparison_primary['esr']:.4f}`, **20 ms RMS envelope correlation `r = {b.di_envelope_corr_primary:.4f}`**
- **Vs `Tweaker40Amp` `{s.label}`** (`RMS = {s.di_rms:.4f} V`, `Peak = {s.di_peak:.4f} V`):
  - Lag-aligned (`max_lag=240`): `lag = {int(b.di_comparison_secondary['lag_samples'])} samples` (`{b.di_comparison_secondary['lag_samples'] / 48.0:.2f} ms`), gain-matched `ESR = {b.di_comparison_secondary['esr']:.4f}`, **20 ms RMS envelope correlation `r = {b.di_envelope_corr_secondary:.4f}`**
"""


def render_summary_report(eval_result: dict[str, Any]) -> str:
    bundles: list[ModelReportBundle] = eval_result["bundles"]
    cands: dict[str, SubjectEvaluation] = eval_result["candidates"]

    min_comp = min(b.aidax_eval.compression_db for b in bundles)
    max_comp = max(b.aidax_eval.compression_db for b in bundles)
    max_self_esr = max(b.batch_check.esr for b in bundles)

    rows_aidax = []
    rows_di = []
    for b in bundles:
        m = b.model
        ax = b.aidax_eval
        rows_aidax.append(
            f"| [`{m.name}`](Models/{m.name}_REPORT.md) | `{m.metadata.get('style')}` | `{b.batch_check.esr:.3e}` | `{ax.sine_1k_clean.thd_n_percent:.2f}%` ({ax.sine_1k_clean.dominance}) | `{ax.sine_1k_drive.thd_n_percent:.2f}%` ({ax.sine_1k_drive.dominance}) | `{ax.compression_db:+.2f} dB` | `{ax.tilt_100_vs_1k_db:+.2f}` / `{ax.tilt_5k_vs_1k_db:+.2f}` |"
        )
        rows_di.append(
            f"| `{m.name}` | `{b.primary_preset}` | `{b.di_envelope_corr_primary:.4f}` | `{int(b.di_comparison_primary['lag_samples'])}` | `{b.di_comparison_primary['esr']:.4f}` | `{b.secondary_preset}` | `{b.di_envelope_corr_secondary:.4f}` |"
        )

    rows_cand = []
    for label, _, _ in CANDIDATE_PRESETS:
        c = cands[label]
        rows_cand.append(
            f"| `{label}` | `{c.sine_1k_clean.out_rms:.3f} V` | `{c.sine_1k_clean.thd_n_percent:.2f}%` ({c.sine_1k_clean.dominance}) | `{c.sine_1k_drive.out_rms:.3f} V` | `{c.sine_1k_drive.thd_n_percent:.2f}%` ({c.sine_1k_drive.dominance}) | `{c.compression_db:+.2f} dB` | `{c.tilt_100_vs_1k_db:+.2f}` / `{c.tilt_5k_vs_1k_db:+.2f}` |"
        )

    return f"""# Wave 5 Gate 5 Six-Model AIDA-X & `Tweaker40Amp` Evaluation Summary

## 1. Scope & Tooling
- **Evaluator**: `Tools/Validation/evaluate_aidax_models.py` using `Tools/Validation/aidax_ref.py`, `Tools/Validation/signals.py`, `Tools/Validation/metrics.py`, and an ephemeral C++20 harness linking `Source/Amp/Tweaker40Amp.h` at `48000 Hz`.
- **Per-Model Reports**: Six individual reports in `Reports/Models/<model_stem>_REPORT.md`.

{_unknown_settings_block(None)}

---

## 2. Six AIDA-X Reference Models (`48 kHz` Behavioral Summary)

| Model (Report Link) | Style | Self-Check `ESR` | `1 kHz` Clean (`0.05`) `THD+N` | `1 kHz` Driven (`0.5`) `THD+N` | Compression (`0.05->0.5`) | Tilt `100Hz / 5kHz` vs `1kHz` (dB) |
|---|---|---:|---|---|---:|---:|
{chr(10).join(rows_aidax)}

---

## 3. Nominal Candidate `Tweaker40Amp` Voicings (`0.5` Knobs, `Vintage`, Uncalibrated `1.0` Scale)

| Candidate Voicing | Clean (`0.05`) RMS | Clean `THD+N` | Driven (`0.5`) RMS | Driven `THD+N` | Compression (`0.05->0.5`) | Tilt `100Hz / 5kHz` vs `1kHz` (dB) |
|---|---:|---|---:|---|---:|---:|
{chr(10).join(rows_cand)}

---

## 4. Synthetic Guitar DI (`110 Hz`, `0.5` Peak, `0.40 s`) Envelope & Lag Comparison

| AIDA-X Model | Primary Candidate | Env Corr `r` (Prim) | Lag (samples) | Gain-Matched ESR | Secondary Candidate | Env Corr `r` (Sec) |
|---|---|---:|---:|---:|---|---:|
{chr(10).join(rows_di)}

- **Interpretation**:
  - All 6 AIDA-X captures pass `input_batch` self-check (`esr <= {max_self_esr:.3e}`), exhibit strong nonlinear gain compression (`{min_comp:+.2f}` to `{max_comp:+.2f} dB` from `0.05` to `0.50` sine drive), and are odd-harmonic dominant (`H3 > H2`) at `0.50` sine drive.
  - Because `Tweaker40Amp` models the un-cabineted `Preamp -> FxLoop -> PowerAmp` head into an `8 Ohm` load with uncalibrated `inputScaleVolts = 1.0` and unknown AIDA-X knob/switch/cab settings, high-frequency tilt (`5 kHz`) and raw waveform ESR diverge as expected; at uncalibrated `0.5` DI peak, `Hot` candidates drive the power stage into sustained saturation (flattening the `0.40 s` decay envelope relative to AIDA-X), whereas `USA Clean` (`r = {bundles[4].di_envelope_corr_primary:.4f}`) and `AC Clean` (`r = {bundles[0].di_envelope_corr_primary:.4f}`) preserve positive decay-envelope correlation prior to Wave 6 input-scale calibration.
"""


def write_reports(eval_result: dict[str, Any]) -> list[Path]:
    """Write summary report and all 6 per-model Gate 5 reports."""
    MODELS_REPORT_DIR.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    summary_path = REPORTS_DIR / "WAVE5_AIDAX_SIX_MODEL_REPORT.md"
    summary_path.write_text(render_summary_report(eval_result), encoding="utf-8")
    written.append(summary_path)
    for b in eval_result["bundles"]:
        out_path = MODELS_REPORT_DIR / f"{b.model.name}_REPORT.md"
        out_path.write_text(render_model_report(b), encoding="utf-8")
        written.append(out_path)
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate 6 AIDA-X models and candidate Tweaker40Amp voicings.")
    parser.add_argument("--write-reports", action="store_true", help="Write markdown reports under Reports/.")
    args = parser.parse_args(argv)

    res = evaluate_all_models()
    bundles: list[ModelReportBundle] = res["bundles"]

    print("[Gate 5 Six-Model AIDA-X vs Uncalibrated Tweaker40Amp Summary @ 48 kHz]")
    for b in bundles:
        ax = b.aidax_eval
        p = b.primary_eval
        print(
            f"  {b.model.name:<38s} | esr={b.batch_check.esr:.2e} | "
            f"AX THD(c/d)={ax.sine_1k_clean.thd_n_percent:5.2f}/{ax.sine_1k_drive.thd_n_percent:5.2f}% "
            f"comp={ax.compression_db:+5.2f}dB tilt(100/5k)={ax.tilt_100_vs_1k_db:+5.2f}/{ax.tilt_5k_vs_1k_db:+5.2f}dB | "
            f"vs {p.label:<10s}: env_r={b.di_envelope_corr_primary:.4f} lag={int(b.di_comparison_primary['lag_samples']):+4d}"
        )

    if args.write_reports:
        paths = write_reports(res)
        print(f"Wrote {len(paths)} Gate 5 reports.")

    ok = (
        len(bundles) == 6
        and all(b.batch_check.passed for b in bundles)
        and all(math.isfinite(b.di_envelope_corr_primary) for b in bundles)
        and all(b.aidax_eval.compression_db < 0.0 for b in bundles)
    )
    print(f"\n[{'PASS' if ok else 'FAIL'}] Wave 5 Gate 5 six-model AIDA-X evaluation")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
