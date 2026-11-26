"""Gate 6 callback deadline measurements and offline SPICE/AIDA-X checks."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import math
from pathlib import Path
import re
import subprocess
import tempfile
import time
from typing import Any, Iterator

from Tools.Validation import evaluate_aidax_models, spice_fx_loop, spice_power, spice_preamp, spice_v1a


REPO_ROOT = Path(__file__).resolve().parents[2]
BENCH_SOURCE = REPO_ROOT / "Benchmarks" / "AmpRealtimeBenchmark.cpp"

_BENCH_LINE_RE = re.compile(
    r"^BENCH\s+"
    r"stage=(?P<stage>\S+)\s+"
    r"fs=(?P<fs>\d+)\s+"
    r"bs=(?P<bs>\d+)\s+"
    r"samples=(?P<samples>\d+)\s+"
    r"audioMs=(?P<audio_ms>[+-]?\d+(?:\.\d+)?)\s+"
    r"elapsedMs=(?P<elapsed_ms>[+-]?\d+(?:\.\d+)?)\s+"
    r"rtFactor=(?P<rt_factor>[+-]?\d+(?:\.\d+)?)x\s+"
    r"meanCpu=(?P<mean_cpu>[+-]?\d+(?:\.\d+)?)%\s+"
    r"maxCpu=(?P<max_cpu>[+-]?\d+(?:\.\d+)?)%\s+"
    r"overruns=(?P<overruns>\d+)\s+"
    r"allocs=(?P<allocs>\d+)\s+"
    r"nonFinite=(?P<non_finite>\d+)\s+"
    r"woodbury=(?P<woodbury>[01])\s+"
    r"converged=(?P<converged>[01])\s*$"
)
_MONITOR_LINE_RE = re.compile(r"^\[PASS\] RealtimeSafetyMonitor unit checks \(ftz=([01])\)\s*$")


@dataclass(frozen=True)
class BenchmarkRow:
    """Parsed structured metrics from one BENCH output line."""

    stage: str
    fs: int
    bs: int
    samples: int
    audio_ms: float
    elapsed_ms: float
    rt_factor: float
    mean_cpu_percent: float
    max_cpu_percent: float
    overruns: int
    allocs: int
    non_finite: int
    woodbury: bool
    converged: bool


@dataclass(frozen=True)
class BenchmarkResult:
    """Compile and execution metrics for Benchmarks/AmpRealtimeBenchmark.cpp."""

    compile_warnings: str
    monitor_unit_passed: bool
    ftz_enabled: bool
    rows: tuple[BenchmarkRow, ...]
    wall_ms: float


@dataclass(frozen=True)
class ParitySummary:
    """Wave 2-5 SPICE and AIDA-X parity summary under Wave 6 optimizations."""

    v1a_ok: bool
    preamp_ok: bool
    power_max_dc_error_mv: float
    power_max_transient_nrmse: float
    fx_max_dc_error_mv: float
    fx_max_transient_nrmse: float
    aidax_all_passed: bool
    aidax_max_self_esr: float
    aidax_wall_ms: float
    v1a_res: dict[str, Any]
    preamp_res: dict[str, Any]
    power_res: dict[str, Any]
    fx_res: dict[str, Any]
    aidax_res: dict[str, Any]


@contextmanager
def compiled_realtime_benchmark() -> Iterator[tuple[Path, str]]:
    """Compile AmpRealtimeBenchmark.cpp with -O3 -Wfloat-equal -Werror and clean up on exit."""
    with tempfile.TemporaryDirectory(prefix="tweaker40-bench-") as tmp:
        build_dir = Path(tmp)
        bin_path = build_dir / "rt_bench"
        cmd = [
            "g++",
            "-std=c++20",
            "-O3",
            "-Wall",
            "-Wextra",
            "-Wpedantic",
            "-Wfloat-equal",
            "-Werror",
            "-I",
            str(REPO_ROOT / "Source"),
            str(BENCH_SOURCE),
            "-o",
            str(bin_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"AmpRealtimeBenchmark compile failed:\n{proc.stderr}\n{proc.stdout}")
        yield bin_path, proc.stderr.strip()


def parse_benchmark_output(stdout: str, *, compile_warnings: str = "", wall_ms: float = 0.0) -> BenchmarkResult:
    """Parse structured BENCH and RealtimeSafetyMonitor lines from benchmark stdout."""
    monitor_passed = False
    ftz_enabled = False
    rows: list[BenchmarkRow] = []

    for line in stdout.splitlines():
        m_mon = _MONITOR_LINE_RE.match(line.strip())
        if m_mon:
            monitor_passed = True
            ftz_enabled = m_mon.group(1) == "1"
            continue
        m_row = _BENCH_LINE_RE.match(line.strip())
        if m_row:
            rows.append(
                BenchmarkRow(
                    stage=m_row.group("stage"),
                    fs=int(m_row.group("fs")),
                    bs=int(m_row.group("bs")),
                    samples=int(m_row.group("samples")),
                    audio_ms=float(m_row.group("audio_ms")),
                    elapsed_ms=float(m_row.group("elapsed_ms")),
                    rt_factor=float(m_row.group("rt_factor")),
                    mean_cpu_percent=float(m_row.group("mean_cpu")),
                    max_cpu_percent=float(m_row.group("max_cpu")),
                    overruns=int(m_row.group("overruns")),
                    allocs=int(m_row.group("allocs")),
                    non_finite=int(m_row.group("non_finite")),
                    woodbury=(m_row.group("woodbury") == "1"),
                    converged=(m_row.group("converged") == "1"),
                )
            )

    return BenchmarkResult(
        compile_warnings=compile_warnings,
        monitor_unit_passed=monitor_passed,
        ftz_enabled=ftz_enabled,
        rows=tuple(rows),
        wall_ms=wall_ms,
    )


def run_realtime_benchmark() -> BenchmarkResult:
    """Compile and execute AmpRealtimeBenchmark.cpp and assert Gate 6 real-time invariants."""
    with compiled_realtime_benchmark() as (bin_path, warnings):
        if warnings:
            raise AssertionError(f"Expected zero compiler warnings, got:\n{warnings}")
        t0 = time.perf_counter()
        proc = subprocess.run([str(bin_path)], capture_output=True, text=True, check=False)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        if proc.returncode != 0:
            raise RuntimeError(f"AmpRealtimeBenchmark failed ({proc.returncode}):\n{proc.stderr}\n{proc.stdout}")

    res = parse_benchmark_output(proc.stdout, compile_warnings=warnings, wall_ms=wall_ms)
    if not res.monitor_unit_passed or not res.rows:
        raise AssertionError("Missing RealtimeSafetyMonitor or BENCH output rows")

    for row in res.rows:
        assert row.allocs == 0, f"Unexpected heap allocation in {row.stage} fs={row.fs} bs={row.bs}"
        assert row.non_finite == 0, f"Non-finite samples in {row.stage} fs={row.fs} bs={row.bs}"
        assert row.converged, f"Solver non-convergence in {row.stage} fs={row.fs} bs={row.bs}"
        assert row.woodbury, f"Expected Woodbury active in {row.stage} fs={row.fs} bs={row.bs}"

    return res


def realtime_deadline_failures(bench: BenchmarkResult) -> list[str]:
    required = {
        ("Tweaker40Amp_OD", rate, size)
        for rate in (44100, 48000, 96000)
        for size in (32, 64, 128, 256, 512)
    } | {
        (stage, 48000, 128)
        for stage in ("Tweaker40Amp_48k_Clean", "Tweaker40Amp_48k_OD", "Tweaker40Amp_AutomationStress")
    }
    measured = {(row.stage, row.fs, row.bs) for row in bench.rows}
    failures = [f"Missing {stage} fs={rate} bs={size}" for stage, rate, size in sorted(required - measured)]
    failures.extend(
        f"{row.stage} fs={row.fs} bs={row.bs}: {row.overruns} overruns (max {row.max_cpu_percent:.2f}% of budget)"
        for row in bench.rows
        if (row.stage, row.fs, row.bs) in required and row.overruns > 0
    )
    return failures


def _check_v1a_suite(res: dict[str, Any]) -> bool:
    dc_hot = res["dc_hot"]
    core_diff_1k = res["core_hot"].gain_db[1000.0] - res["core_clean"].gain_db[1000.0]
    tight_diff_180 = res["full_hot_tight_norm"].gain_db[180.0] - res["full_hot_deep_norm"].gain_db[180.0]
    bright_4k_025 = (
        res["bright_curves"][0.25]["bright"].gain_db[4000.0]
        - res["bright_curves"][0.25]["normal"].gain_db[4000.0]
    )
    return (
        abs(dc_hot.plate_v - 245.5286) < 0.05
        and abs(dc_hot.cathode_v - 2.0494) < 0.005
        and abs(dc_hot.bplus_v1_v - 321.4325) < 0.05
        and 8.0 < core_diff_1k < 10.5
        and -7.5 < tight_diff_180 < -5.5
        and bright_4k_025 > 4.5
        and res["c7_anomaly"].delta_db[1000.0] < -20.0
        and res["transient"][(True, 2.5)].thd_n_percent > res["transient"][(False, 2.5)].thd_n_percent
    )


def _check_preamp_suite(res: dict[str, Any]) -> bool:
    dc_hot = res["dc_hot"]
    mc = res["mid_cut"]
    hot_clean_1k = res["voicing_ac"]["usa"].gain_db[1000.0] - res["clean_ac"].gain_db[1000.0]
    tight_180 = res["full_tight"].gain_db[180.0] - res["full_deep"].gain_db[180.0]
    bright_4k = res["full_bright_lowg"].gain_db[4000.0] - res["full_norm_lowg"].gain_db[4000.0]
    return (
        abs(dc_hot.ic1a_out_v - 18.0) < 0.01
        and abs(dc_hot.ic1b_out_v) < 0.01
        and dc_hot.v1b_plate_v > 150.0
        and dc_hot.v1b_cathode_v > 0.5
        and res["voicing_ac"]["brit"].gain_db[180.0] > res["voicing_ac"]["usa"].gain_db[180.0] + 2.0
        and res["voicing_ac"]["usa"].gain_db[1000.0] > res["voicing_ac"]["ac"].gain_db[1000.0] + 0.5
        and hot_clean_1k > 12.0
        and tight_180 < -5.5
        and bright_4k > 5.0
        and 400.0 <= mc.notch_freq_hz <= 750.0
        and mc.notch_delta_vs_bypass_db < -4.0
        and mc.notch_depth_vs_passband_db > 5.0
        and res["transient"][(True, 1.0)].thd_n_percent > res["transient"][(False, 1.0)].thd_n_percent
    )


def run_parity_checks() -> ParitySummary:
    """Check SPICE baselines, direct power/FX comparisons, and AIDA-X evaluator self-checks."""
    v1a_res = spice_v1a.run_validation_suite()
    v1a_ok = _check_v1a_suite(v1a_res)
    assert v1a_ok, "Wave 2 V1A ngspice baseline check failed"

    preamp_res = spice_preamp.run_validation_suite()
    preamp_ok = _check_preamp_suite(preamp_res)
    assert preamp_ok, "Wave 3 Preamp ngspice baseline check failed"

    power_res = spice_power.run_validation_suite()
    power_comps = power_res["comparisons"]
    power_max_dc_mv = max(c.max_dc_error_mv for c in power_comps.values())
    power_max_nrmse = max(c.waveform_nrmse for c in power_comps.values())
    assert power_max_dc_mv <= 0.5, f"PowerAmp max DC error {power_max_dc_mv:.4f} mV > 0.5 mV"
    assert power_max_nrmse <= 0.015, f"PowerAmp max NRMSE {power_max_nrmse * 100.0:.4f}% > 1.5%"

    fx_res = spice_fx_loop.run_validation_suite()
    fx_comps = fx_res["comparisons"]
    fx_max_dc_mv = max(c.max_dc_error_mv for c in fx_comps.values())
    fx_max_nrmse = max(c.waveform_nrmse for c in fx_comps.values())
    assert fx_max_dc_mv <= 0.5, f"FxLoop max DC error {fx_max_dc_mv:.4f} mV > 0.5 mV"
    assert fx_max_nrmse <= 0.015, f"FxLoop max NRMSE {fx_max_nrmse * 100.0:.4f}% > 1.5%"

    t0 = time.perf_counter()
    aidax_dir = REPO_ROOT / "References" / "AIDA-X"
    if any(aidax_dir.glob("tw40_*.json")):
        aidax_res = evaluate_aidax_models.evaluate_all_models()
        aidax_wall_ms = (time.perf_counter() - t0) * 1000.0
        bundles = aidax_res["bundles"]
        aidax_all_passed = len(bundles) == 6 and all(b.batch_check.passed for b in bundles)
        assert aidax_all_passed, "Wave 5 AIDA-X evaluator self-check failed"
        assert all(math.isfinite(b.di_envelope_corr_primary) for b in bundles), "Non-finite circuit envelope correlation"
        aidax_max_esr = max(b.batch_check.esr for b in bundles)
    else:
        aidax_res = {"bundles": [], "candidates": {}, "skipped": True}
        aidax_wall_ms = 0.0
        aidax_all_passed = True
        aidax_max_esr = 0.0

    return ParitySummary(
        v1a_ok=v1a_ok,
        preamp_ok=preamp_ok,
        power_max_dc_error_mv=power_max_dc_mv,
        power_max_transient_nrmse=power_max_nrmse,
        fx_max_dc_error_mv=fx_max_dc_mv,
        fx_max_transient_nrmse=fx_max_nrmse,
        aidax_all_passed=aidax_all_passed,
        aidax_max_self_esr=aidax_max_esr,
        aidax_wall_ms=aidax_wall_ms,
        v1a_res=v1a_res,
        preamp_res=preamp_res,
        power_res=power_res,
        fx_res=fx_res,
        aidax_res=aidax_res,
    )


def verify_gate6() -> dict[str, Any]:
    """Run the offline checks and collect benchmark measurements."""
    parity = run_parity_checks()
    bench = run_realtime_benchmark()
    return {"benchmark": bench, "parity": parity}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-only", action="store_true",
                        help="Report deadline misses without failing. Use the default on a controlled, idle runner.")
    args = parser.parse_args()
    res = verify_gate6()
    bench: BenchmarkResult = res["benchmark"]
    parity: ParitySummary = res["parity"]

    print(
        f"[Gate 6 Benchmark] wall={bench.wall_ms:.1f} ms | warnings=0 | "
        f"monitorUnit={'PASS' if bench.monitor_unit_passed else 'FAIL'} | "
        f"rows={len(bench.rows)}"
    )
    for row in bench.rows:
        if row.bs == 128 and (row.fs == 48000 or row.stage == "Tweaker40Amp_OD"):
            print(
                f"  {row.stage:<30s} fs={row.fs} bs={row.bs:3d} | "
                f"elapsed={row.elapsed_ms:6.2f}/{row.audio_ms:6.2f} ms | "
                f"RT={row.rt_factor:5.2f}x | CPU(mean/max)={row.mean_cpu_percent:5.2f}/{row.max_cpu_percent:6.2f}% | "
                f"overruns={row.overruns:2d} allocs={row.allocs} nonFinite={row.non_finite} woodbury={int(row.woodbury)}"
            )

    aidax_status = (
        "SKIPPED (no References/AIDA-X captures)"
        if parity.aidax_res.get("skipped")
        else f"{'PASS' if parity.aidax_all_passed else 'FAIL'} (6 models, max self-ESR={parity.aidax_max_self_esr:.3e}, wall={parity.aidax_wall_ms:.1f} ms)"
    )
    print(
        f"\n[Gate 6 Offline Checks]\n"
        f"  V1A ngspice baseline   : {'PASS' if parity.v1a_ok else 'FAIL'} (direct comparison: v1a_stage CTest)\n"
        f"  Preamp ngspice baseline: {'PASS' if parity.preamp_ok else 'FAIL'} (direct comparison: preamp_stage CTest)\n"
        f"  Power C++ vs ngspice   : maxDC={parity.power_max_dc_error_mv:.5f} mV (<=0.5), maxNRMSE={parity.power_max_transient_nrmse * 100.0:.4f}% (<=1.5%)\n"
        f"  FX loop C++ vs ngspice : maxDC={parity.fx_max_dc_error_mv:.5f} mV (<=0.5), maxNRMSE={parity.fx_max_transient_nrmse * 100.0:.4f}% (<=1.5%)\n"
        f"  AIDA-X evaluator       : {aidax_status}"
    )
    failures = realtime_deadline_failures(bench)
    if failures:
        print("\n[MISSED] Full-amp real-time deadlines")
        print("\n".join(failures))
    else:
        print("\n[PASS] Full-amp real-time deadlines")
    return int(bool(failures) and not args.report_only)


if __name__ == "__main__":
    raise SystemExit(main())
