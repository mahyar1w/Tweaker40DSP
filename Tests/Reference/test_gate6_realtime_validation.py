"""Gate 6 real-time benchmark and Wave 2-5 SPICE/AIDA-X parity validation tests."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from subprocess import CompletedProcess

import pytest

from Tools.Validation.verify_gate6 import (
    BenchmarkResult,
    compiled_realtime_benchmark,
    parse_benchmark_output,
    realtime_deadline_failures,
    run_parity_checks,
    run_realtime_benchmark,
)


@pytest.fixture(scope="module")
def gate6_benchmark() -> BenchmarkResult:
    return run_realtime_benchmark()


def test_gate6_benchmark_zero_warnings_and_safety(gate6_benchmark: BenchmarkResult) -> None:
    bench = gate6_benchmark
    assert bench.compile_warnings == ""
    assert bench.monitor_unit_passed
    assert len(bench.rows) >= 75

    stages = {r.stage for r in bench.rows}
    expected_stages = {
        "V1AStage",
        "PreampStage",
        "FxLoopStage",
        "PowerAmpStage",
        "Tweaker40Amp_OD",
        "Tweaker40Amp_48k_Clean",
        "Tweaker40Amp_48k_OD",
        "Tweaker40Amp_AutomationStress",
    }
    assert expected_stages.issubset(stages)

    for row in bench.rows:
        assert row.allocs == 0
        assert row.non_finite == 0
        assert row.converged
        assert row.woodbury

    rows_48k_amp = [r for r in bench.rows if r.fs == 48000 and r.stage.startswith("Tweaker40Amp")]
    assert len(rows_48k_amp) == 8
    without_misses = replace(bench, rows=tuple(replace(row, overruns=0) for row in bench.rows))
    assert realtime_deadline_failures(without_misses) == []

def test_gate6_spice_and_aidax_checks() -> None:
    parity = run_parity_checks()
    assert parity.v1a_ok
    assert parity.preamp_ok
    assert parity.power_max_dc_error_mv <= 0.5
    assert parity.power_max_transient_nrmse <= 0.015
    assert parity.fx_max_dc_error_mv <= 0.5
    assert parity.fx_max_transient_nrmse <= 0.015
    assert parity.aidax_all_passed
    assert parity.aidax_max_self_esr < 1e-8


def test_gate6_parse_benchmark_output() -> None:
    sample = (
        "[PASS] RealtimeSafetyMonitor unit checks (ftz=1)\n"
        "BENCH stage=Tweaker40Amp_48k_OD fs=48000 bs=128 samples=12032 audioMs=250.67 "
        "elapsedMs=175.00 rtFactor=1.43x meanCpu=69.81% maxCpu=75.10% overruns=0 "
        "allocs=0 nonFinite=0 woodbury=1 converged=1\n"
    )
    parsed = parse_benchmark_output(sample, compile_warnings="", wall_ms=10.0)
    assert parsed.monitor_unit_passed
    assert parsed.ftz_enabled
    assert len(parsed.rows) == 1
    row = parsed.rows[0]
    assert row.stage == "Tweaker40Amp_48k_OD"
    assert row.fs == 48000
    assert row.bs == 128
    assert row.rt_factor == pytest.approx(1.43)
    assert row.mean_cpu_percent == pytest.approx(69.81)
    assert row.overruns == 0
    assert row.allocs == 0
    assert row.non_finite == 0
    assert row.woodbury
    assert row.converged
    missed = replace(parsed, rows=(replace(row, overruns=1),))
    assert any("Tweaker40Amp_48k_OD fs=48000 bs=128: 1 overruns" in failure
               for failure in realtime_deadline_failures(missed))
    assert any("Missing Tweaker40Amp_OD fs=96000 bs=32" == failure
               for failure in realtime_deadline_failures(parsed))

    empty = parse_benchmark_output("unrelated line\n")
    assert not empty.monitor_unit_passed
    assert empty.rows == ()


def test_gate6_build_dirs_are_private_and_cleaned(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_compile(command, **_kwargs):
        Path(command[-1]).touch()
        return CompletedProcess(command, 0, "", "")

    monkeypatch.setattr("Tools.Validation.verify_gate6.subprocess.run", fake_compile)
    with compiled_realtime_benchmark() as (first, _):
        with compiled_realtime_benchmark() as (second, _):
            assert first != second
            assert first.is_file() and second.is_file()
        assert first.is_file() and not second.parent.exists()
    assert not first.parent.exists()
