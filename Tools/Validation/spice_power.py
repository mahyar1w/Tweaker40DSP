"""Offline ngspice + ephemeral C++ PowerAmpStage validation harness for Tweaker 40 Wave 4."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import math
from pathlib import Path
import re
import subprocess
import tempfile
from typing import Any, Iterator, Sequence

import numpy as np

from Tools.Validation.aidax_ref import load_all_models
from Tools.Validation.metrics import dc_offset, esr, max_abs_err, peak, rms, rmse, spectral_magnitude_db, thd_n
from Tools.Validation.spice_v1a import DEFAULT_NGSPICE_BIN, _parse_scalar, resolve_ngspice, run_ngspice


REPO_ROOT = Path(__file__).resolve().parents[2]
VINTAGE_CIR = REPO_ROOT / "CircuitData" / "Spice" / "power_amp_vintage.cir"
MODERN_CIR = REPO_ROOT / "CircuitData" / "Spice" / "power_amp_modern.cir"
POWER_AC_FREQS_HZ: tuple[float, ...] = (60.0, 1000.0, 5000.0)
DC_NODES: tuple[str, ...] = (
    "b_plus_ot_ct",
    "b_plus_screen",
    "b_plus_pi",
    "v4a_p",
    "v4b_p",
    "pi_k",
    "pi_tail",
    "pi_nfb",
    "v1_g1",
    "v2_g1",
    "pa_k",
    "spk_out",
)

_CPP_HARNESS_SOURCE = r"""#include "Amp/PowerAmpStage.h"

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numbers>
#include <string>

using tweaker40::amp::PowerAmpControls;
using tweaker40::amp::PowerAmpStage;
using tweaker40::amp::PowerMode;
using tweaker40::circuit::SolveStatus;

namespace {

PowerMode parseMode(const std::string& s) {
    return (s == "modern") ? PowerMode::Modern : PowerMode::Vintage;
}

int runDc(const std::string& modeStr) {
    PowerAmpStage stage;
    PowerAmpControls ctrl{};
    ctrl.mode = parseMode(modeStr);
    if (stage.prepare(48000.0, ctrl) != SolveStatus::Ok || !stage.lastConverged())
        return 2;

    std::cout << std::setprecision(15);
    std::cout << "b_plus_ot_ct=" << stage.bPlusOtCtVolts() << "\n"
              << "b_plus_screen=" << stage.bPlusScreenVolts() << "\n"
              << "b_plus_pi=" << stage.bPlusPiVolts() << "\n"
              << "v4a_p=" << stage.v4aPlateVolts() << "\n"
              << "v4b_p=" << stage.v4bPlateVolts() << "\n"
              << "pi_k=" << stage.piCathodeVolts() << "\n"
              << "pi_tail=" << stage.piTailVolts() << "\n"
              << "pi_nfb=" << stage.piNfbVolts() << "\n"
              << "v1_g1=" << stage.v1Grid1Volts() << "\n"
              << "v2_g1=" << stage.v2Grid1Volts() << "\n"
              << "pa_k=" << stage.cathodeSenseVolts() << "\n"
              << "spk_out=" << stage.speakerOutVolts() << "\n";
    return 0;
}

int runGain(const std::string& modeStr, double fs, double amp, double freq, int settleCycles, int measCycles) {
    PowerAmpStage stage;
    PowerAmpControls ctrl{};
    ctrl.mode = parseMode(modeStr);
    if (stage.prepare(fs, ctrl) != SolveStatus::Ok)
        return 2;

    const long long spc = std::llround(fs / freq);
    const long long settleN = static_cast<long long>(settleCycles) * spc;
    const long long measN = static_cast<long long>(measCycles) * spc;
    const double dt = 1.0 / fs;
    const double omega = 2.0 * std::numbers::pi * freq;

    double s1 = 0.0;
    double c1 = 0.0;
    for (long long i = 1; i <= settleN + measN; ++i) {
        const double t = static_cast<double>(i) * dt;
        const double vin = amp * std::sin(omega * t);
        double vout = 0.0;
        if (stage.processSample(vin, vout) != SolveStatus::Ok)
            return 3;
        if (i > settleN) {
            const double ph = omega * t;
            s1 += vout * std::sin(ph);
            c1 += vout * std::cos(ph);
        }
    }
    const double scale = 2.0 / static_cast<double>(measN);
    const double aSin = scale * s1;
    const double aCos = scale * c1;
    const double h1 = std::hypot(aSin, aCos);
    std::cout << std::setprecision(15)
              << "gain_db=" << 20.0 * std::log10(h1 / amp) << "\n"
              << "phase_rad=" << std::atan2(aCos, aSin) << "\n";
    return 0;
}

int runTran(const std::string& modeStr, double fs, double freq, double amp, double totalSec, const std::string& outPath) {
    PowerAmpStage stage;
    PowerAmpControls ctrl{};
    ctrl.mode = parseMode(modeStr);
    if (stage.prepare(fs, ctrl) != SolveStatus::Ok)
        return 2;

    std::ofstream out(outPath);
    if (!out)
        return 4;
    out << std::setprecision(12);

    const long long nSamples = std::llround(totalSec * fs);
    const double dt = 1.0 / fs;
    const double omega = 2.0 * std::numbers::pi * freq;
    for (long long i = 1; i <= nSamples; ++i) {
        const double t = static_cast<double>(i) * dt;
        const double vin = amp * std::sin(omega * t);
        double vout = 0.0;
        if (stage.processSample(vin, vout) != SolveStatus::Ok)
            return 3;
        out << t << " " << vout << " " << stage.bPlusOtCtVolts() << " "
            << stage.bPlusScreenVolts() << " " << stage.bPlusPiVolts() << " "
            << stage.cathodeSenseVolts() << " " << stage.v1PlateVolts() << " "
            << stage.v2PlateVolts() << "\n";
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 3)
        return 1;
    const std::string cmd = argv[1];
    const std::string mode = argv[2];
    if (cmd == "dc")
        return runDc(mode);
    if (cmd == "gain" && argc == 8)
        return runGain(mode, std::stod(argv[3]), std::stod(argv[4]), std::stod(argv[5]),
                       std::stoi(argv[6]), std::stoi(argv[7]));
    if (cmd == "tran" && argc == 8)
        return runTran(mode, std::stod(argv[3]), std::stod(argv[4]), std::stod(argv[5]),
                       std::stod(argv[6]), argv[7]);
    return 1;
}
"""


@dataclass(frozen=True)
class PowerAmpDcPoint:
    """Quiescent DC node voltages for PowerAmpStage / ngspice."""

    mode: str
    nodes: dict[str, float]


@dataclass(frozen=True)
class PowerAmpAcSummary:
    """Small-signal gain (dB) at 60 Hz, 1 kHz, 5 kHz plus 1 kHz phase."""

    mode: str
    gain_db: dict[float, float]
    phase_1khz_rad: float


@dataclass(frozen=True)
class PowerAmpTransientResult:
    """Transient steady-state and B+ sag metrics for ngspice or C++ PowerAmpStage."""

    mode: str
    source: str
    drive_peak_v: float
    freq_hz: float
    sample_rate: int
    time_s: np.ndarray
    spk_out_v: np.ndarray
    b_plus_ot_ct_v: np.ndarray
    b_plus_screen_v: np.ndarray
    b_plus_pi_v: np.ndarray
    pa_k_v: np.ndarray
    v1_p_v: np.ndarray
    v2_p_v: np.ndarray
    b_plus_ot_ct_drop_v: float
    b_plus_screen_drop_v: float
    b_plus_pi_drop_v: float
    out_rms_v: float
    out_peak_v: float
    out_dc_v: float
    thd_n_ratio: float
    thd_n_percent: float
    fundamental_dbv: float
    harmonics_dbc: dict[int, float]


@dataclass(frozen=True)
class PowerAmpComparison:
    """Paired C++ vs ngspice validation metrics for Vintage or Modern mode."""

    mode: str
    dc_ngspice: PowerAmpDcPoint
    dc_cpp: PowerAmpDcPoint
    dc_error_mv: dict[str, float]
    max_dc_error_mv: float
    ac_ngspice: PowerAmpAcSummary
    ac_cpp: PowerAmpAcSummary
    cir_tran_summary: dict[str, float]
    tran_ngspice: PowerAmpTransientResult
    tran_cpp: PowerAmpTransientResult
    waveform_nrmse: float
    waveform_esr: float
    waveform_max_abs_err_v: float
    b_plus_ot_ct_nrmse: float


def _cir_path_for_mode(mode: str) -> Path:
    if mode == "vintage":
        return VINTAGE_CIR
    if mode == "modern":
        return MODERN_CIR
    raise ValueError(f"mode must be 'vintage' or 'modern', got {mode!r}")


def _parse_kv(stdout: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for line in stdout.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = float(v.strip())
    return out


def _compute_transient_metrics(
    *,
    mode: str,
    source: str,
    drive_peak_v: float,
    freq_hz: float,
    sample_rate: int,
    time_s: np.ndarray,
    spk_out_v: np.ndarray,
    b_plus_ot_ct_v: np.ndarray,
    b_plus_screen_v: np.ndarray,
    b_plus_pi_v: np.ndarray,
    pa_k_v: np.ndarray,
    v1_p_v: np.ndarray,
    v2_p_v: np.ndarray,
    idle_dc: PowerAmpDcPoint,
    steady_start_idx: int,
) -> PowerAmpTransientResult:
    steady_out = spk_out_v[steady_start_idx:]
    thdn = thd_n(steady_out, sample_rate=sample_rate, fundamental_hz=freq_hz)
    fft_freqs, mag_db = spectral_magnitude_db(steady_out, sample_rate=sample_rate, window="blackmanharris")

    harm_db: dict[int, float] = {}
    for order in range(1, 6):
        target_f = freq_hz * float(order)
        if target_f >= 0.49 * float(sample_rate):
            break
        k_center = int(round(target_f * float(steady_out.size) / float(sample_rate)))
        lo = max(1, k_center - 1)
        hi = min(fft_freqs.size, k_center + 2)
        harm_db[order] = float(np.max(mag_db[lo:hi]))

    h1_dbv = harm_db[1]
    harmonics_dbc = {order: val - h1_dbv for order, val in harm_db.items() if order >= 2}

    return PowerAmpTransientResult(
        mode=mode,
        source=source,
        drive_peak_v=float(drive_peak_v),
        freq_hz=float(freq_hz),
        sample_rate=int(sample_rate),
        time_s=time_s,
        spk_out_v=spk_out_v,
        b_plus_ot_ct_v=b_plus_ot_ct_v,
        b_plus_screen_v=b_plus_screen_v,
        b_plus_pi_v=b_plus_pi_v,
        pa_k_v=pa_k_v,
        v1_p_v=v1_p_v,
        v2_p_v=v2_p_v,
        b_plus_ot_ct_drop_v=idle_dc.nodes["b_plus_ot_ct"] - float(np.min(b_plus_ot_ct_v)),
        b_plus_screen_drop_v=idle_dc.nodes["b_plus_screen"] - float(np.min(b_plus_screen_v)),
        b_plus_pi_drop_v=idle_dc.nodes["b_plus_pi"] - float(np.min(b_plus_pi_v)),
        out_rms_v=rms(steady_out),
        out_peak_v=peak(steady_out),
        out_dc_v=dc_offset(steady_out),
        thd_n_ratio=thdn,
        thd_n_percent=thdn * 100.0,
        fundamental_dbv=h1_dbv,
        harmonics_dbc=harmonics_dbc,
    )


def run_cir_baseline(
    mode: str,
    *,
    ngspice_bin: str = DEFAULT_NGSPICE_BIN,
) -> tuple[PowerAmpDcPoint, PowerAmpAcSummary, dict[str, float]]:
    """Run ngspice -b directly on CircuitData/Spice/power_amp_{vintage,modern}.cir."""
    cir_path = _cir_path_for_mode(mode)
    exe = resolve_ngspice(ngspice_bin)
    proc = subprocess.run(
        [exe, "-b", str(cir_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ngspice exited with {proc.returncode}:\n{proc.stderr}\n{proc.stdout}")
    stdout = proc.stdout

    dc_nodes = {n: _parse_scalar(stdout, f"v({n})") for n in DC_NODES}
    ac_gains = {
        60.0: _parse_scalar(stdout, "gain_60hz"),
        1000.0: _parse_scalar(stdout, "gain_1khz"),
        5000.0: _parse_scalar(stdout, "gain_5khz"),
    }
    ph_1khz = _parse_scalar(stdout, "ph_1khz")
    tran_summary = {
        "vspk_max_v": _parse_scalar(stdout, "vspk_max"),
        "vspk_min_v": _parse_scalar(stdout, "vspk_min"),
        "bp_min_v": _parse_scalar(stdout, "bp_min"),
    }
    return (
        PowerAmpDcPoint(mode=mode, nodes=dc_nodes),
        PowerAmpAcSummary(mode=mode, gain_db=ac_gains, phase_1khz_rad=ph_1khz),
        tran_summary,
    )


def _build_tran_netlist_from_cir(
    mode: str,
    *,
    drive_peak_v: float,
    freq_hz: float,
    total_s: float,
    max_step_s: float,
    dat_path: Path,
) -> str:
    text = _cir_path_for_mode(mode).read_text(encoding="utf-8")
    body = re.sub(r"\n\.control\b.*?\.endc\b", "", text, flags=re.DOTALL)
    body = re.sub(r"\n\.end\s*$", "", body.strip(), flags=re.MULTILINE)
    body, n_sub = re.subn(
        r"^Vin\s+pi_in\s+0\s+.*$",
        f"Vin pi_in 0 SIN(0 {drive_peak_v:.12g} {freq_hz:.12g})",
        body,
        flags=re.MULTILINE,
    )
    if n_sub != 1:
        raise RuntimeError(f"Failed to replace Vin source in {_cir_path_for_mode(mode)}")

    return f"""{body}
.control
set wr_singlescale
tran {max_step_s:.12g} {total_s:.12g} 0 {max_step_s:.12g}
wrdata {dat_path} v(spk_out) v(b_plus_ot_ct) v(b_plus_screen) v(b_plus_pi) v(pa_k) v(v1_p) v(v2_p)
.endc
.end
"""


def run_ngspice_transient(
    mode: str,
    idle_dc: PowerAmpDcPoint,
    *,
    drive_peak_v: float = 5.0,
    freq_hz: float = 1000.0,
    sample_rate: int = 96000,
    settle_s: float = 0.025,
    measure_s: float = 0.015,
    max_step_s: float = 5e-6,
    ngspice_bin: str = DEFAULT_NGSPICE_BIN,
) -> PowerAmpTransientResult:
    """Run ngspice Class AB transient from canonical .cir body and resample to sample_rate."""
    if not np.isfinite(drive_peak_v) or drive_peak_v <= 0.0:
        raise ValueError(f"drive_peak_v must be positive, got {drive_peak_v!r}")
    if not np.isfinite(freq_hz) or freq_hz <= 0.0:
        raise ValueError(f"freq_hz must be positive, got {freq_hz!r}")
    if sample_rate <= 0 or settle_s < 0.0 or measure_s <= 0.0 or max_step_s <= 0.0:
        raise ValueError("Invalid sample_rate or transient duration")

    total_s = settle_s + measure_s
    n_settle = int(round(settle_s * sample_rate))
    n_total = int(round(total_s * sample_rate))
    t_u = np.arange(1, n_total + 1, dtype=np.float64) / float(sample_rate)

    with tempfile.TemporaryDirectory(prefix="tweaker40_pwr_tran_") as tmp:
        tmp_dir = Path(tmp)
        dat_path = tmp_dir / "tran.dat"
        netlist = _build_tran_netlist_from_cir(
            mode,
            drive_peak_v=drive_peak_v,
            freq_hz=freq_hz,
            total_s=total_s,
            max_step_s=max_step_s,
            dat_path=dat_path,
        )
        run_ngspice(netlist, ngspice_bin=ngspice_bin, work_dir=tmp_dir)
        raw = np.loadtxt(dat_path, dtype=np.float64)

    if raw.ndim != 2 or raw.shape[1] != 8 or raw.shape[0] < 16:
        raise RuntimeError(f"Unexpected ngspice wrdata shape {raw.shape}")

    t_sp = raw[:, 0]
    return _compute_transient_metrics(
        mode=mode,
        source="ngspice",
        drive_peak_v=drive_peak_v,
        freq_hz=freq_hz,
        sample_rate=sample_rate,
        time_s=t_u,
        spk_out_v=np.interp(t_u, t_sp, raw[:, 1]),
        b_plus_ot_ct_v=np.interp(t_u, t_sp, raw[:, 2]),
        b_plus_screen_v=np.interp(t_u, t_sp, raw[:, 3]),
        b_plus_pi_v=np.interp(t_u, t_sp, raw[:, 4]),
        pa_k_v=np.interp(t_u, t_sp, raw[:, 5]),
        v1_p_v=np.interp(t_u, t_sp, raw[:, 6]),
        v2_p_v=np.interp(t_u, t_sp, raw[:, 7]),
        idle_dc=idle_dc,
        steady_start_idx=n_settle,
    )


@contextmanager
def compiled_cpp_harness() -> Iterator[Path]:
    """Compile ephemeral C++20 PowerAmpStage harness in build_dir and clean it up on exit."""
    with tempfile.TemporaryDirectory(prefix="tweaker40-power-cpp-") as tmp:
        build_dir = Path(tmp)
        src_path = build_dir / "harness.cpp"
        bin_path = build_dir / "power_harness"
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


def _run_harness(bin_path: Path, args: Sequence[str]) -> str:
    proc = subprocess.run([str(bin_path), *args], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"C++ harness failed ({args}):\n{proc.stderr}\n{proc.stdout}")
    return proc.stdout


def measure_cpp_dc(bin_path: Path, mode: str) -> PowerAmpDcPoint:
    kv = _parse_kv(_run_harness(bin_path, ("dc", mode)))
    return PowerAmpDcPoint(mode=mode, nodes={n: kv[n] for n in DC_NODES})


def measure_cpp_ac(
    bin_path: Path,
    mode: str,
    *,
    sample_rate: int = 96000,
    amp_vpk: float = 0.1,
) -> PowerAmpAcSummary:
    gains: dict[float, float] = {}
    ph_1k = 0.0
    for f in POWER_AC_FREQS_HZ:
        settle_cycles = 12 if f < 200.0 else 20
        kv = _parse_kv(
            _run_harness(
                bin_path,
                ("gain", mode, str(sample_rate), f"{amp_vpk:.12g}", f"{f:.12g}", str(settle_cycles), "4"),
            )
        )
        gains[f] = kv["gain_db"]
        if f == 1000.0:
            ph_1k = kv["phase_rad"]
    return PowerAmpAcSummary(mode=mode, gain_db=gains, phase_1khz_rad=ph_1k)


def run_cpp_transient(
    bin_path: Path,
    mode: str,
    idle_dc: PowerAmpDcPoint,
    *,
    drive_peak_v: float = 5.0,
    freq_hz: float = 1000.0,
    sample_rate: int = 96000,
    settle_s: float = 0.025,
    measure_s: float = 0.015,
) -> PowerAmpTransientResult:
    total_s = settle_s + measure_s
    n_settle = int(round(settle_s * sample_rate))
    dat_path = bin_path.parent / f"cpp_tran_{mode}.dat"
    _run_harness(
        bin_path,
        ("tran", mode, str(sample_rate), f"{freq_hz:.12g}", f"{drive_peak_v:.12g}", f"{total_s:.12g}", str(dat_path)),
    )
    raw = np.loadtxt(dat_path, dtype=np.float64)
    return _compute_transient_metrics(
        mode=mode,
        source="cpp",
        drive_peak_v=drive_peak_v,
        freq_hz=freq_hz,
        sample_rate=sample_rate,
        time_s=raw[:, 0],
        spk_out_v=raw[:, 1],
        b_plus_ot_ct_v=raw[:, 2],
        b_plus_screen_v=raw[:, 3],
        b_plus_pi_v=raw[:, 4],
        pa_k_v=raw[:, 5],
        v1_p_v=raw[:, 6],
        v2_p_v=raw[:, 7],
        idle_dc=idle_dc,
        steady_start_idx=n_settle,
    )


def summarize_aidax_level3_context() -> list[dict[str, Any]]:
    """Qualitative Level-3 reference context when optional AIDA-X captures are present."""
    try:
        models = load_all_models(REPO_ROOT / "References" / "AIDA-X")
    except FileNotFoundError:
        return []
    return [
        {
            "name": m.name,
            "sample_rate": m.sample_rate,
            "output_rms": rms(m.output_batch),
            "output_peak": peak(m.output_batch),
            "output_dc": dc_offset(m.output_batch),
        }
        for m in models
    ]


def run_validation_suite(
    *,
    drive_peak_v: float = 5.0,
    freq_hz: float = 1000.0,
    sample_rate: int = 96000,
    settle_s: float = 0.025,
    measure_s: float = 0.015,
    ngspice_bin: str = DEFAULT_NGSPICE_BIN,
) -> dict[str, Any]:
    """Run full Wave 4 PowerAmpStage vs ngspice DC, AC, and Class AB overdrive validation."""
    comparisons: dict[str, PowerAmpComparison] = {}
    with compiled_cpp_harness() as bin_path:
        for mode in ("vintage", "modern"):
            dc_sp, ac_sp, cir_tran = run_cir_baseline(mode, ngspice_bin=ngspice_bin)
            dc_cpp = measure_cpp_dc(bin_path, mode)
            dc_err_mv = {n: abs(dc_cpp.nodes[n] - dc_sp.nodes[n]) * 1000.0 for n in DC_NODES}

            ac_cpp = measure_cpp_ac(bin_path, mode, sample_rate=sample_rate)

            tran_sp = run_ngspice_transient(
                mode,
                dc_sp,
                drive_peak_v=drive_peak_v,
                freq_hz=freq_hz,
                sample_rate=sample_rate,
                settle_s=settle_s,
                measure_s=measure_s,
                ngspice_bin=ngspice_bin,
            )
            tran_cpp = run_cpp_transient(
                bin_path,
                mode,
                dc_cpp,
                drive_peak_v=drive_peak_v,
                freq_hz=freq_hz,
                sample_rate=sample_rate,
                settle_s=settle_s,
                measure_s=measure_s,
            )

            n_settle = int(round(settle_s * sample_rate))
            cpp_steady = tran_cpp.spk_out_v[n_settle:]
            sp_steady = tran_sp.spk_out_v[n_settle:]
            wf_esr = esr(cpp_steady, sp_steady)
            wf_nrmse = math.sqrt(wf_esr)
            wf_max_err = max_abs_err(cpp_steady, sp_steady)
            bp_nrmse = rmse(tran_cpp.b_plus_ot_ct_v[n_settle:], tran_sp.b_plus_ot_ct_v[n_settle:]) / rms(
                tran_sp.b_plus_ot_ct_v[n_settle:]
            )

            comparisons[mode] = PowerAmpComparison(
                mode=mode,
                dc_ngspice=dc_sp,
                dc_cpp=dc_cpp,
                dc_error_mv=dc_err_mv,
                max_dc_error_mv=max(dc_err_mv.values()),
                ac_ngspice=ac_sp,
                ac_cpp=ac_cpp,
                cir_tran_summary=cir_tran,
                tran_ngspice=tran_sp,
                tran_cpp=tran_cpp,
                waveform_nrmse=wf_nrmse,
                waveform_esr=wf_esr,
                waveform_max_abs_err_v=wf_max_err,
                b_plus_ot_ct_nrmse=bp_nrmse,
            )

        # Small-signal 0.25 Vpk comparison for compression check in Modern mode.
        modern_small_cpp = run_cpp_transient(
            bin_path,
            "modern",
            comparisons["modern"].dc_cpp,
            drive_peak_v=0.25,
            freq_hz=freq_hz,
            sample_rate=sample_rate,
            settle_s=settle_s,
            measure_s=measure_s,
        )

    return {
        "comparisons": comparisons,
        "modern_small_cpp": modern_small_cpp,
        "aidax_context": summarize_aidax_level3_context(),
    }


def main() -> int:
    res = run_validation_suite()
    comps: dict[str, PowerAmpComparison] = res["comparisons"]
    vint = comps["vintage"]
    mod = comps["modern"]

    print("[DC Operating Point: C++ vs ngspice]")
    for mode, c in comps.items():
        print(
            f"  {mode.upper():<7s} | B+_OT={c.dc_cpp.nodes['b_plus_ot_ct']:.4f}V "
            f"B+_SCR={c.dc_cpp.nodes['b_plus_screen']:.4f}V B+_PI={c.dc_cpp.nodes['b_plus_pi']:.4f}V "
            f"PaK={c.dc_cpp.nodes['pa_k']:.6f}V Spk={c.dc_cpp.nodes['spk_out']:+.2e}V | "
            f"max|dV|={c.max_dc_error_mv:.4f} mV"
        )

    print("\n[AC Small-Signal Gain (dB) @ 60, 1k, 5k Hz & Modern-Vintage Delta]")
    for f in POWER_AC_FREQS_HZ:
        dv_sp = mod.ac_ngspice.gain_db[f] - vint.ac_ngspice.gain_db[f]
        dv_cpp = mod.ac_cpp.gain_db[f] - vint.ac_cpp.gain_db[f]
        print(
            f"  {f:5.0f} Hz | SPICE: Vint={vint.ac_ngspice.gain_db[f]:+6.3f} Mod={mod.ac_ngspice.gain_db[f]:+6.3f} "
            f"(d={dv_sp:+.3f}dB) | C++: Vint={vint.ac_cpp.gain_db[f]:+6.3f} Mod={mod.ac_cpp.gain_db[f]:+6.3f} "
            f"(d={dv_cpp:+.3f}dB)"
        )

    print("\n[Class AB Overdrive Transient: 5.0 Vpk @ 1 kHz, 96 kHz]")
    for mode, c in comps.items():
        sp = c.tran_ngspice
        cp = c.tran_cpp
        print(
            f"  {mode.upper():<7s} SPICE | Vrms={sp.out_rms_v:6.3f}V Vpk={sp.out_peak_v:6.3f}V "
            f"THD+N={sp.thd_n_percent:6.3f}% (H2={sp.harmonics_dbc[2]:+.2f}dBc, H3={sp.harmonics_dbc[3]:+.2f}dBc) "
            f"Sag(OT/SCR/PI)={sp.b_plus_ot_ct_drop_v:.3f}/{sp.b_plus_screen_drop_v:.3f}/{sp.b_plus_pi_drop_v:.4f}V"
        )
        print(
            f"  {mode.upper():<7s} C++   | Vrms={cp.out_rms_v:6.3f}V Vpk={cp.out_peak_v:6.3f}V "
            f"THD+N={cp.thd_n_percent:6.3f}% (H2={cp.harmonics_dbc[2]:+.2f}dBc, H3={cp.harmonics_dbc[3]:+.2f}dBc) "
            f"Sag(OT/SCR/PI)={cp.b_plus_ot_ct_drop_v:.3f}/{cp.b_plus_screen_drop_v:.3f}/{cp.b_plus_pi_drop_v:.4f}V | "
            f"NRMSE={c.waveform_nrmse * 100.0:.4f}% maxErr={c.waveform_max_abs_err_v:.4f}V"
        )

    small_mod: PowerAmpTransientResult = res["modern_small_cpp"]
    small_gain = small_mod.out_rms_v / (0.25 / math.sqrt(2.0))
    heavy_gain = mod.tran_cpp.out_rms_v / (5.0 / math.sqrt(2.0))
    print(f"\n[Compression] Modern gain 0.25Vpk={small_gain:.3f} -> 5.0Vpk={heavy_gain:.3f}")
    print(f"[Level-3 AIDA-X Context] Loaded {len(res['aidax_context'])} reference captures (preamp+power+cab+unknown knobs; qualitative only)")

    ok = (
        vint.max_dc_error_mv <= 25.0
        and mod.max_dc_error_mv <= 25.0
        and all(mod.ac_ngspice.gain_db[f] > vint.ac_ngspice.gain_db[f] for f in POWER_AC_FREQS_HZ)
        and all(mod.ac_cpp.gain_db[f] > vint.ac_cpp.gain_db[f] for f in POWER_AC_FREQS_HZ)
        and vint.tran_cpp.b_plus_ot_ct_drop_v > 4.0
        and mod.tran_cpp.b_plus_ot_ct_drop_v > 4.0
        and heavy_gain < 0.7 * small_gain
        and vint.waveform_nrmse <= 0.03
        and mod.waveform_nrmse <= 0.03
    )
    print(f"\n[{'PASS' if ok else 'FAIL'}] Wave 4 Power Amp SPICE vs C++ validation suite")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
