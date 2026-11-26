"""Reference ngspice vs C++ PowerAmpStage validation tests for Tweaker 40 Wave 4."""

from __future__ import annotations

import math

import numpy as np
import pytest

from Tools.Validation.spice_power import (
    DC_NODES,
    POWER_AC_FREQS_HZ,
    PowerAmpComparison,
    PowerAmpDcPoint,
    run_cir_baseline,
    run_ngspice_transient,
    run_validation_suite,
)


@pytest.fixture(scope="module")
def power_suite() -> dict:
    return run_validation_suite()


def test_power_amp_dc_operating_point_agreement(power_suite: dict) -> None:
    comps: dict[str, PowerAmpComparison] = power_suite["comparisons"]
    for mode in ("vintage", "modern"):
        comp = comps[mode]
        assert comp.max_dc_error_mv <= 25.0
        for node in DC_NODES:
            assert math.isfinite(comp.dc_cpp.nodes[node])
            assert comp.dc_error_mv[node] <= 25.0
        # Physical 3-node B+ sag drops, fixed bias, cathode sense, and zero DC on speaker out.
        nodes = comp.dc_cpp.nodes
        assert 435.0 < nodes["b_plus_ot_ct"] < 445.0
        assert nodes["b_plus_screen"] < nodes["b_plus_ot_ct"]
        assert nodes["b_plus_pi"] < nodes["b_plus_screen"]
        assert nodes["v1_g1"] == pytest.approx(-43.0, abs=1e-3)
        assert nodes["v2_g1"] == pytest.approx(-43.0, abs=1e-3)
        assert 0.060 < nodes["pa_k"] < 0.130
        assert abs(nodes["spk_out"]) < 1e-6


def test_vintage_vs_modern_gain_increase_across_band(power_suite: dict) -> None:
    comps: dict[str, PowerAmpComparison] = power_suite["comparisons"]
    vint = comps["vintage"]
    mod = comps["modern"]

    for f in POWER_AC_FREQS_HZ:
        sp_delta = mod.ac_ngspice.gain_db[f] - vint.ac_ngspice.gain_db[f]
        cpp_delta = mod.ac_cpp.gain_db[f] - vint.ac_cpp.gain_db[f]
        assert sp_delta > 1.5
        assert cpp_delta > 1.5
        assert abs(vint.ac_cpp.gain_db[f] - vint.ac_ngspice.gain_db[f]) < 0.2
        assert abs(mod.ac_cpp.gain_db[f] - mod.ac_ngspice.gain_db[f]) < 0.2

    assert abs(vint.ac_cpp.phase_1khz_rad - vint.ac_ngspice.phase_1khz_rad) < 0.01
    assert abs(mod.ac_cpp.phase_1khz_rad - mod.ac_ngspice.phase_1khz_rad) < 0.01


def test_class_ab_overdrive_bplus_sag_and_compression(power_suite: dict) -> None:
    comps: dict[str, PowerAmpComparison] = power_suite["comparisons"]
    mod = comps["modern"]
    vint = comps["vintage"]

    for comp in (vint, mod):
        for tr in (comp.tran_ngspice, comp.tran_cpp):
            assert np.all(np.isfinite(tr.spk_out_v))
            assert np.all(np.isfinite(tr.b_plus_ot_ct_v))
            # Large-signal Class AB current draws down all 3 B+ sag nodes.
            assert tr.b_plus_ot_ct_drop_v > 5.0
            assert tr.b_plus_screen_drop_v > 8.0
            assert tr.b_plus_pi_drop_v > 0.2
            assert abs(tr.out_dc_v) < 0.25
            assert tr.thd_n_percent > 10.0
            # Push-pull symmetry suppresses H2 relative to odd H3.
            assert tr.harmonics_dbc[3] > tr.harmonics_dbc[2] + 8.0

    # Heavy drive compresses effective gain relative to 0.25 Vpk small-signal drive.
    small_mod = power_suite["modern_small_cpp"]
    small_gain = small_mod.out_rms_v / (0.25 / math.sqrt(2.0))
    heavy_gain = mod.tran_cpp.out_rms_v / (5.0 / math.sqrt(2.0))
    assert heavy_gain < 0.65 * small_gain


def test_cpp_vs_ngspice_transient_waveform_nrmse(power_suite: dict) -> None:
    comps: dict[str, PowerAmpComparison] = power_suite["comparisons"]
    for mode in ("vintage", "modern"):
        comp = comps[mode]
        assert comp.waveform_nrmse <= 0.03
        assert comp.b_plus_ot_ct_nrmse <= 0.01
        assert abs(comp.tran_cpp.thd_n_percent - comp.tran_ngspice.thd_n_percent) < 0.2
        assert abs(comp.tran_cpp.b_plus_ot_ct_drop_v - comp.tran_ngspice.b_plus_ot_ct_drop_v) < 0.05


def test_spice_power_input_validation() -> None:
    dummy_dc = PowerAmpDcPoint(mode="vintage", nodes={"b_plus_ot_ct": 440.0, "b_plus_screen": 430.0, "b_plus_pi": 415.0})
    with pytest.raises(ValueError, match="mode"):
        run_cir_baseline("invalid")
    with pytest.raises(ValueError, match="drive_peak_v"):
        run_ngspice_transient("vintage", dummy_dc, drive_peak_v=0.0)
    with pytest.raises(FileNotFoundError, match="ngspice"):
        run_cir_baseline("vintage", ngspice_bin="/nonexistent/ngspice")
