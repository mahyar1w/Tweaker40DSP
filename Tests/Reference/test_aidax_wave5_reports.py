"""Gate 5 six-model AIDA-X & Tweaker40Amp behavioral evaluation and report tests."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from Tools.Validation.evaluate_aidax_models import (
    CANDIDATE_PRESETS,
    MODEL_CANDIDATE_MAP,
    MODELS_REPORT_DIR,
    REPORTS_DIR,
    evaluate_all_models,
)


@pytest.fixture(scope="module")
def gate5_eval() -> dict:
    try:
        return evaluate_all_models()
    except FileNotFoundError:
        pytest.skip("Optional References/AIDA-X captures not present")


def test_all_six_models_and_candidates_evaluated(gate5_eval: dict) -> None:
    bundles = gate5_eval["bundles"]
    cands = gate5_eval["candidates"]

    assert len(bundles) == 6
    assert {b.model.name for b in bundles} == set(MODEL_CANDIDATE_MAP)
    assert set(cands) == {label for label, _, _ in CANDIDATE_PRESETS}

    for b in bundles:
        assert b.batch_check.passed
        assert b.batch_check.esr < 1e-8
        assert np.all(np.isfinite(b.aidax_eval.di_waveform))
        assert np.all(np.isfinite(b.primary_eval.di_waveform))
        assert math.isfinite(b.di_envelope_corr_primary)
        assert math.isfinite(b.di_envelope_corr_secondary)

    for family in ("AC", "BRIT", "USA"):
        clean = cands[f"{family} Clean"]
        hot = cands[f"{family} Hot"]
        assert hot.sine_1k_clean.out_rms > clean.sine_1k_clean.out_rms
        assert hot.sine_1k_drive.thd_n_percent > clean.sine_1k_drive.thd_n_percent

    assert cands["BRIT Clean"].sine_1k_clean.out_rms > cands["USA Clean"].sine_1k_clean.out_rms
    assert cands["USA Clean"].sine_1k_clean.out_rms > cands["AC Clean"].sine_1k_clean.out_rms


def test_aidax_compression_harmonics_and_tilt(gate5_eval: dict) -> None:
    by_name = {b.model.name: b for b in gate5_eval["bundles"]}
    for name, b in by_name.items():
        ax = b.aidax_eval
        assert ax.compression_db < -5.0, name
        assert ax.sine_1k_drive.h3_dbc > ax.sine_1k_drive.h2_dbc, name
        assert math.isfinite(ax.tilt_100_vs_1k_db)
        assert math.isfinite(ax.tilt_5k_vs_1k_db)

    assert by_name["tw40_california_clean_deerinkstudios"].di_envelope_corr_primary > 0.85


def test_gate5_reports_exist_and_disclose_unknown_settings() -> None:
    summary_path = REPORTS_DIR / "WAVE5_AIDAX_SIX_MODEL_REPORT.md"
    fx_report_path = REPORTS_DIR / "WAVE5_FX_LOOP_SPICE_REPORT.md"
    if not summary_path.is_file() or not fx_report_path.is_file():
        pytest.skip("Generated offline Wave 5 reports not present")

    required_tokens = (
        "Unknown",
        "Gain",
        "Master",
        "Bass",
        "Mid",
        "Treble",
        "Clean/Hot",
        "Bright",
        "Deep",
        "Tight",
        "inputScaleVolts",
        "CC BY-NC-ND 4.0",
        "No calibrated match is claimed",
    )

    report_paths: list[Path] = [summary_path]
    for stem in sorted(MODEL_CANDIDATE_MAP):
        p = MODELS_REPORT_DIR / f"{stem}_REPORT.md"
        assert p.is_file(), f"Missing Gate 5 model report: {p}"
        report_paths.append(p)

    for path in report_paths:
        text = path.read_text(encoding="utf-8")
        for token in required_tokens:
            assert token in text, f"{path.name} missing mandatory disclosure token {token!r}"
