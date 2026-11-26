"""Offline ngspice + ephemeral C++ FxLoopStage validation harness for Tweaker 40 Wave 5."""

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

from Tools.Validation.metrics import dc_offset, esr, max_abs_err, peak, rms, spectral_magnitude_db, thd_n
from Tools.Validation.spice_v1a import DEFAULT_NGSPICE_BIN, _parse_scalar, resolve_ngspice, run_ngspice


REPO_ROOT = Path(__file__).resolve().parents[2]
CIR_FILES: dict[str, Path] = {
    "bypass": REPO_ROOT / "CircuitData" / "Spice" / "fx_loop_bypass.cir",
    "active_inst": REPO_ROOT / "CircuitData" / "Spice" / "fx_loop_active_inst.cir",
    "active_line": REPO_ROOT / "CircuitData" / "Spice" / "fx_loop_active_line.cir",
}
FX_AC_FREQS_HZ: tuple[float, ...] = (60.0, 1000.0, 5000.0)
DC_NODES: tuple[str, ...] = (
    "v3_bplus",
    "v3a_g",
    "v3a_k",
    "v3a_k_tap",
    "v3b_p",
    "v3b_g",
    "v3b_k",
    "fx_send_jack",
    "pi_in_from_fx",
)

_CPP_HARNESS_SOURCE = r"""#include "Amp/FxLoopStage.h"

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numbers>
#include <string>

using tweaker40::amp::FxLoopControls;
using tweaker40::amp::FxLoopLevel;
using tweaker40::amp::FxLoopStage;
using tweaker40::circuit::SolveStatus;

namespace {

FxLoopControls makeControls(const std::string& modeStr, bool muted) {
    FxLoopControls c{};
    c.muted = muted;
    if (modeStr == "active_inst") {
        c.loopActive = true;
        c.level = FxLoopLevel::Instrument;
    } else if (modeStr == "active_line") {
        c.loopActive = true;
        c.level = FxLoopLevel::Line;
    } else {
        c.loopActive = false;
        c.level = FxLoopLevel::Instrument;
    }
    return c;
}

int runDc(const std::string& modeStr) {
    FxLoopStage stage;
    if (stage.prepare(48000.0, makeControls(modeStr, false)) != SolveStatus::Ok || !stage.lastConverged())
        return 2;

    std::cout << std::setprecision(15);
    std::cout << "v3_bplus=" << stage.v3BPlusVolts() << "\n"
              << "v3a_g=" << stage.v3aGridVolts() << "\n"
              << "v3a_k=" << stage.v3aCathodeVolts() << "\n"
              << "v3a_k_tap=" << stage.v3aTapVolts() << "\n"
              << "v3b_p=" << stage.v3bPlateVolts() << "\n"
              << "v3b_g=" << stage.v3bGridVolts() << "\n"
              << "v3b_k=" << stage.v3bCathodeVolts() << "\n"
              << "fx_send_jack=" << stage.sendJackVolts() << "\n"
              << "pi_in_from_fx=" << stage.outputVolts() << "\n";
    return 0;
}

int runGain(const std::string& modeStr, bool muted, double fs, double amp, double freq, int settleCycles, int measCycles) {
    FxLoopStage stage;
    if (stage.prepare(fs, makeControls(modeStr, muted)) != SolveStatus::Ok)
        return 2;

    const long long spc = std::llround(fs / freq);
    const long long settleN = static_cast<long long>(settleCycles) * spc;
    const long long measN = static_cast<long long>(measCycles) * spc;
    const double dt = 1.0 / fs;
    const double omega = 2.0 * std::numbers::pi * freq;

    double sOut = 0.0, cOut = 0.0;
    double sSend = 0.0, cSend = 0.0;
    for (long long i = 1; i <= settleN + measN; ++i) {
        const double t = static_cast<double>(i) * dt;
        const double vin = amp * std::sin(omega * t);
        double vout = 0.0;
        if (stage.processSample(vin, vout) != SolveStatus::Ok)
            return 3;
        if (i > settleN) {
            const double ph = omega * t;
            const double sn = std::sin(ph);
            const double cs = std::cos(ph);
            sOut += vout * sn;
            cOut += vout * cs;
            const double vsend = stage.sendJackVolts();
            sSend += vsend * sn;
            cSend += vsend * cs;
        }
    }
    const double scale = 2.0 / static_cast<double>(measN);
    const double aSin = scale * sOut;
    const double aCos = scale * cOut;
    const double h1Out = std::hypot(aSin, aCos);
    const double h1Send = std::hypot(scale * sSend, scale * cSend);
    const double floorVal = 1e-12;
    std::cout << std::setprecision(15)
              << "gain_db=" << 20.0 * std::log10(std::max(h1Out, floorVal) / amp) << "\n"
              << "send_db=" << 20.0 * std::log10(std::max(h1Send, floorVal) / amp) << "\n"
              << "phase_rad=" << std::atan2(aCos, aSin) << "\n";
    return 0;
}

int runTran(const std::string& modeStr, double fs, double freq, double amp, double totalSec, const std::string& outPath) {
    FxLoopStage stage;
    if (stage.prepare(fs, makeControls(modeStr, false)) != SolveStatus::Ok)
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
        out << t << " " << vout << " " << stage.sendJackVolts() << "\n";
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
    if (cmd == "gain" && argc == 9)
        return runGain(mode, std::stoi(argv[3]) != 0, std::stod(argv[4]), std::stod(argv[5]),
                       std::stod(argv[6]), std::stoi(argv[7]), std::stoi(argv[8]));
    if (cmd == "tran" && argc == 8)
        return runTran(mode, std::stod(argv[3]), std::stod(argv[4]), std::stod(argv[5]),
                       std::stod(argv[6]), argv[7]);
    return 1;
}
"""


@dataclass(frozen=True)
class FxLoopDcPoint:
    """Quiescent DC node voltages for FxLoopStage / ngspice."""

    mode: str
    nodes: dict[str, float]


@dataclass(frozen=True)
class FxLoopAcSummary:
    """Small-signal gain (dB) at 60 Hz, 1 kHz, 5 kHz plus 1 kHz send gain and phase."""

    mode: str
    gain_db: dict[float, float]
    send_1khz_db: float
    phase_1khz_rad: float


@dataclass(frozen=True)
class FxLoopTransientResult:
    """Transient steady-state metrics for ngspice or C++ FxLoopStage."""

    mode: str
    source: str
    drive_peak_v: float
    freq_hz: float
    sample_rate: int
    time_s: np.ndarray
    pi_in_v: np.ndarray
    send_jack_v: np.ndarray
    out_rms_v: float
    out_peak_v: float
    out_dc_v: float
    send_rms_v: float
    thd_n_ratio: float
    thd_n_percent: float


@dataclass(frozen=True)
class FxLoopComparison:
    """Paired C++ vs ngspice validation metrics for one FX loop mode."""

    mode: str
    dc_ngspice: FxLoopDcPoint
    dc_cpp: FxLoopDcPoint
    dc_error_mv: dict[str, float]
    max_dc_error_mv: float
    ac_ngspice: FxLoopAcSummary
    ac_cpp: FxLoopAcSummary
    cir_tran_summary: dict[str, float]
    tran_ngspice: FxLoopTransientResult
    tran_cpp: FxLoopTransientResult
    waveform_nrmse: float
    waveform_esr: float
    waveform_max_abs_err_v: float


@dataclass(frozen=True)
class FxLoopMuteResult:
    """U3 opto-mute attenuation metrics comparing unmuted vs muted states."""

    unmuted_gain_1khz_db_cpp: float
    muted_gain_1khz_db_cpp: float
    mute_attenuation_db_cpp: float
    unmuted_gain_1khz_db_ngspice: float
    muted_gain_1khz_db_ngspice: float
    mute_attenuation_db_ngspice: float


def _cir_path_for_mode(mode: str) -> Path:
    if mode not in CIR_FILES:
        raise ValueError(f"mode must be one of {tuple(CIR_FILES)}, got {mode!r}")
    return CIR_FILES[mode]


def _cir_body(mode: str) -> str:
    text = _cir_path_for_mode(mode).read_text(encoding="utf-8")
    body = re.sub(r"\n\.control\b.*?\.endc\b", "", text, flags=re.DOTALL)
    return re.sub(r"\n\.end\s*$", "", body.strip(), flags=re.MULTILINE)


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
    pi_in_v: np.ndarray,
    send_jack_v: np.ndarray,
    steady_start_idx: int,
) -> FxLoopTransientResult:
    steady_out = pi_in_v[steady_start_idx:]
    steady_send = send_jack_v[steady_start_idx:]
    thdn = thd_n(steady_out, sample_rate=sample_rate, fundamental_hz=freq_hz)
    return FxLoopTransientResult(
        mode=mode,
        source=source,
        drive_peak_v=float(drive_peak_v),
        freq_hz=float(freq_hz),
        sample_rate=int(sample_rate),
        time_s=time_s,
        pi_in_v=pi_in_v,
        send_jack_v=send_jack_v,
        out_rms_v=rms(steady_out),
        out_peak_v=peak(steady_out),
        out_dc_v=dc_offset(steady_out),
        send_rms_v=rms(steady_send),
        thd_n_ratio=thdn,
        thd_n_percent=thdn * 100.0,
    )


def run_cir_baseline(
    mode: str,
    *,
    ngspice_bin: str = DEFAULT_NGSPICE_BIN,
) -> tuple[FxLoopDcPoint, FxLoopAcSummary, dict[str, float]]:
    """Run ngspice -b directly on CircuitData/Spice/fx_loop_{mode}.cir."""
    cir_path = _cir_path_for_mode(mode)
    exe = resolve_ngspice(ngspice_bin)
    proc = subprocess.run([exe, "-b", str(cir_path)], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ngspice exited with {proc.returncode}:\n{proc.stderr}\n{proc.stdout}")
    stdout = proc.stdout

    dc_nodes = {n: _parse_scalar(stdout, f"v({n})") for n in DC_NODES}
    ac_gains = {
        60.0: _parse_scalar(stdout, "gain_60hz"),
        1000.0: _parse_scalar(stdout, "gain_1khz"),
        5000.0: _parse_scalar(stdout, "gain_5khz"),
    }
    send_1khz = _parse_scalar(stdout, "send_1khz")
    ph_1khz = _parse_scalar(stdout, "ph_1khz")
    tran_summary = {
        "vout_max_v": _parse_scalar(stdout, "vout_max"),
        "vout_min_v": _parse_scalar(stdout, "vout_min"),
        "vsend_max_v": _parse_scalar(stdout, "vsend_max"),
    }
    return (
        FxLoopDcPoint(mode=mode, nodes=dc_nodes),
        FxLoopAcSummary(mode=mode, gain_db=ac_gains, send_1khz_db=send_1khz, phase_1khz_rad=ph_1khz),
        tran_summary,
    )


def measure_ngspice_muted_1khz(
    mode: str = "bypass",
    *,
    r_u3_muted_ohms: float = 100.0,
    ngspice_bin: str = DEFAULT_NGSPICE_BIN,
) -> float:
    """Measure 1 kHz output gain (dB) in ngspice with R_U3_MUTE set to r_u3_muted_ohms."""
    if not np.isfinite(r_u3_muted_ohms) or r_u3_muted_ohms <= 0.0:
        raise ValueError(f"r_u3_muted_ohms must be positive, got {r_u3_muted_ohms!r}")
    body = _cir_body(mode)
    body, n_sub = re.subn(
        r"^R_U3_MUTE\s+fx_mute_node\s+0\s+.*$",
        f"R_U3_MUTE fx_mute_node 0 {r_u3_muted_ohms:.12g}",
        body,
        flags=re.MULTILINE,
    )
    if n_sub != 1:
        raise RuntimeError(f"Failed to replace R_U3_MUTE in {mode}")
    netlist = f"""{body}
.control
set noaskquit
ac lin 1 1000 1000
print vdb(pi_in_from_fx)
quit
.endc
.end
"""
    stdout = run_ngspice(netlist, ngspice_bin=ngspice_bin)
    return _parse_scalar(stdout, "vdb(pi_in_from_fx)")


def run_ngspice_transient(
    mode: str,
    *,
    drive_peak_v: float = 1.0,
    freq_hz: float = 1000.0,
    sample_rate: int = 96000,
    settle_s: float = 0.025,
    measure_s: float = 0.015,
    max_step_s: float = 5e-6,
    ngspice_bin: str = DEFAULT_NGSPICE_BIN,
) -> FxLoopTransientResult:
    """Run ngspice FX loop transient from canonical .cir body and resample to sample_rate."""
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

    body = _cir_body(mode)
    body, n_sub = re.subn(
        r"^Vin\s+fx_in\s+0\s+.*$",
        f"Vin fx_in 0 SIN(0 {drive_peak_v:.12g} {freq_hz:.12g})",
        body,
        flags=re.MULTILINE,
    )
    if n_sub != 1:
        raise RuntimeError(f"Failed to replace Vin source in {mode}")

    with tempfile.TemporaryDirectory(prefix="tweaker40_fx_tran_") as tmp:
        tmp_dir = Path(tmp)
        dat_path = tmp_dir / "tran.dat"
        netlist = f"""{body}
.control
set wr_singlescale
tran {max_step_s:.12g} {total_s:.12g} 0 {max_step_s:.12g}
wrdata {dat_path} v(pi_in_from_fx) v(fx_send_jack)
.endc
.end
"""
        run_ngspice(netlist, ngspice_bin=ngspice_bin, work_dir=tmp_dir)
        raw = np.loadtxt(dat_path, dtype=np.float64)

    if raw.ndim != 2 or raw.shape[1] != 3 or raw.shape[0] < 16:
        raise RuntimeError(f"Unexpected ngspice wrdata shape {raw.shape}")

    t_sp = raw[:, 0]
    return _compute_transient_metrics(
        mode=mode,
        source="ngspice",
        drive_peak_v=drive_peak_v,
        freq_hz=freq_hz,
        sample_rate=sample_rate,
        time_s=t_u,
        pi_in_v=np.interp(t_u, t_sp, raw[:, 1]),
        send_jack_v=np.interp(t_u, t_sp, raw[:, 2]),
        steady_start_idx=n_settle,
    )


@contextmanager
def compiled_cpp_harness() -> Iterator[Path]:
    """Compile ephemeral C++20 FxLoopStage harness in build_dir and clean it up on exit."""
    with tempfile.TemporaryDirectory(prefix="tweaker40-fx-cpp-") as tmp:
        build_dir = Path(tmp)
        src_path = build_dir / "harness.cpp"
        bin_path = build_dir / "fx_harness"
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


def measure_cpp_dc(bin_path: Path, mode: str) -> FxLoopDcPoint:
    kv = _parse_kv(_run_harness(bin_path, ("dc", mode)))
    return FxLoopDcPoint(mode=mode, nodes={n: kv[n] for n in DC_NODES})


def measure_cpp_ac(
    bin_path: Path,
    mode: str,
    *,
    muted: bool = False,
    sample_rate: int = 96000,
    amp_vpk: float = 0.1,
) -> FxLoopAcSummary:
    gains: dict[float, float] = {}
    send_1k = 0.0
    ph_1k = 0.0
    for f in FX_AC_FREQS_HZ:
        settle_cycles = 12 if f < 200.0 else 20
        kv = _parse_kv(
            _run_harness(
                bin_path,
                ("gain", mode, "1" if muted else "0", str(sample_rate), f"{amp_vpk:.12g}", f"{f:.12g}", str(settle_cycles), "4"),
            )
        )
        gains[f] = kv["gain_db"]
        if f == 1000.0:
            send_1k = kv["send_db"]
            ph_1k = kv["phase_rad"]
    return FxLoopAcSummary(mode=mode, gain_db=gains, send_1khz_db=send_1k, phase_1khz_rad=ph_1k)


def run_cpp_transient(
    bin_path: Path,
    mode: str,
    *,
    drive_peak_v: float = 1.0,
    freq_hz: float = 1000.0,
    sample_rate: int = 96000,
    settle_s: float = 0.025,
    measure_s: float = 0.015,
) -> FxLoopTransientResult:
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
        pi_in_v=raw[:, 1],
        send_jack_v=raw[:, 2],
        steady_start_idx=n_settle,
    )


def run_validation_suite(
    *,
    drive_peak_v: float = 1.0,
    freq_hz: float = 1000.0,
    sample_rate: int = 96000,
    settle_s: float = 0.025,
    measure_s: float = 0.015,
    ngspice_bin: str = DEFAULT_NGSPICE_BIN,
) -> dict[str, Any]:
    """Run full Wave 5 FxLoopStage vs ngspice DC, AC, U3 opto-mute, and transient suite."""
    comparisons: dict[str, FxLoopComparison] = {}
    with compiled_cpp_harness() as bin_path:
        for mode in CIR_FILES:
            dc_sp, ac_sp, cir_tran = run_cir_baseline(mode, ngspice_bin=ngspice_bin)
            dc_cpp = measure_cpp_dc(bin_path, mode)
            dc_err_mv = {n: abs(dc_cpp.nodes[n] - dc_sp.nodes[n]) * 1000.0 for n in DC_NODES}
            ac_cpp = measure_cpp_ac(bin_path, mode, muted=False, sample_rate=sample_rate)

            tran_sp = run_ngspice_transient(
                mode,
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
                drive_peak_v=drive_peak_v,
                freq_hz=freq_hz,
                sample_rate=sample_rate,
                settle_s=settle_s,
                measure_s=measure_s,
            )

            n_settle = int(round(settle_s * sample_rate))
            cpp_steady = tran_cpp.pi_in_v[n_settle:]
            sp_steady = tran_sp.pi_in_v[n_settle:]
            wf_esr = esr(cpp_steady, sp_steady)
            comparisons[mode] = FxLoopComparison(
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
                waveform_nrmse=math.sqrt(wf_esr),
                waveform_esr=wf_esr,
                waveform_max_abs_err_v=max_abs_err(cpp_steady, sp_steady),
            )

        muted_cpp_1khz = _parse_kv(
            _run_harness(bin_path, ("gain", "bypass", "1", str(sample_rate), "0.1", "1000", "20", "4"))
        )["gain_db"]
        muted_sp_1khz = measure_ngspice_muted_1khz("bypass", r_u3_muted_ohms=100.0, ngspice_bin=ngspice_bin)

    unmuted_cpp_1khz = comparisons["bypass"].ac_cpp.gain_db[1000.0]
    unmuted_sp_1khz = comparisons["bypass"].ac_ngspice.gain_db[1000.0]
    mute_result = FxLoopMuteResult(
        unmuted_gain_1khz_db_cpp=unmuted_cpp_1khz,
        muted_gain_1khz_db_cpp=muted_cpp_1khz,
        mute_attenuation_db_cpp=unmuted_cpp_1khz - muted_cpp_1khz,
        unmuted_gain_1khz_db_ngspice=unmuted_sp_1khz,
        muted_gain_1khz_db_ngspice=muted_sp_1khz,
        mute_attenuation_db_ngspice=unmuted_sp_1khz - muted_sp_1khz,
    )
    return {
        "comparisons": comparisons,
        "mute": mute_result,
    }


def main() -> int:
    res = run_validation_suite()
    comps: dict[str, FxLoopComparison] = res["comparisons"]
    mute: FxLoopMuteResult = res["mute"]

    print("[DC Operating Point: C++ FxLoopStage vs ngspice]")
    for mode, c in comps.items():
        dc = c.dc_cpp.nodes
        print(
            f"  {mode.upper():<12s} | V3B+={dc['v3_bplus']:.4f}V V3A(G/K)={dc['v3a_g']:.4f}/{dc['v3a_k']:.4f}V "
            f"V3B(P/K)={dc['v3b_p']:.4f}/{dc['v3b_k']:.4f}V Out={dc['pi_in_from_fx']:+.2e}V | "
            f"max|dV|={c.max_dc_error_mv:.4f} mV"
        )

    print("\n[AC Small-Signal Gain (dB) @ 60, 1k, 5k Hz & Send Jack @ 1 kHz]")
    for mode, c in comps.items():
        sp_g = c.ac_ngspice.gain_db
        cp_g = c.ac_cpp.gain_db
        print(
            f"  {mode.upper():<12s} SPICE | 60Hz={sp_g[60.0]:+7.3f} 1kHz={sp_g[1000.0]:+7.3f} 5kHz={sp_g[5000.0]:+7.3f} dB | "
            f"Send1k={c.ac_ngspice.send_1khz_db:+8.3f} dB ph={c.ac_ngspice.phase_1khz_rad:+.4f} rad"
        )
        print(
            f"  {mode.upper():<12s} C++   | 60Hz={cp_g[60.0]:+7.3f} 1kHz={cp_g[1000.0]:+7.3f} 5kHz={cp_g[5000.0]:+7.3f} dB | "
            f"Send1k={c.ac_cpp.send_1khz_db:+8.3f} dB ph={c.ac_cpp.phase_1khz_rad:+.4f} rad"
        )

    send_boost_sp = comps["active_line"].ac_ngspice.send_1khz_db - comps["active_inst"].ac_ngspice.send_1khz_db
    send_boost_cp = comps["active_line"].ac_cpp.send_1khz_db - comps["active_inst"].ac_cpp.send_1khz_db
    print(f"\n[SW1 Send Boost (LINE - INST @ 1 kHz)] SPICE={send_boost_sp:+.4f} dB | C++={send_boost_cp:+.4f} dB")
    print(
        f"[U3 Opto-Mute (R_U3_MUTE=100R, Bypass @ 1 kHz)] "
        f"SPICE: {mute.unmuted_gain_1khz_db_ngspice:+.3f} -> {mute.muted_gain_1khz_db_ngspice:+.3f} dB "
        f"(delta={mute.mute_attenuation_db_ngspice:.3f} dB) | "
        f"C++: {mute.unmuted_gain_1khz_db_cpp:+.3f} -> {mute.muted_gain_1khz_db_cpp:+.3f} dB "
        f"(delta={mute.mute_attenuation_db_cpp:.3f} dB)"
    )

    print("\n[1 kHz Transient Waveform Parity (1.0 Vpk @ 96 kHz)]")
    for mode, c in comps.items():
        print(
            f"  {mode.upper():<12s} | SPICE Vrms={c.tran_ngspice.out_rms_v:.4f}V THD+N={c.tran_ngspice.thd_n_percent:.3f}% | "
            f"C++ Vrms={c.tran_cpp.out_rms_v:.4f}V THD+N={c.tran_cpp.thd_n_percent:.3f}% | "
            f"NRMSE={c.waveform_nrmse * 100.0:.4f}% maxErr={c.waveform_max_abs_err_v:.4e}V"
        )

    ok = (
        all(c.max_dc_error_mv <= 5.0 for c in comps.values())
        and all(c.waveform_nrmse <= 0.015 for c in comps.values())
        and abs(comps["active_inst"].ac_cpp.send_1khz_db - (-21.74)) < 0.1
        and abs(comps["active_line"].ac_cpp.send_1khz_db - (-5.94)) < 0.1
        and abs(send_boost_cp - 15.80) < 0.1
        and mute.mute_attenuation_db_cpp > 39.0
        and mute.mute_attenuation_db_ngspice > 39.0
    )
    print(f"\n[{'PASS' if ok else 'FAIL'}] Wave 5 FX Loop SPICE vs C++ validation suite")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
