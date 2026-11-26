"""Reference ngspice vs C++ FxLoopStage validation tests for Tweaker 40 Wave 5."""

from __future__ import annotations

import math

import numpy as np
import pytest

from Tools.Validation.spice_fx_loop import (
    CIR_FILES,
    DC_NODES,
    FX_AC_FREQS_HZ,
    FxLoopComparison,
    FxLoopMuteResult,
    measure_ngspice_muted_1khz,
    run_cir_baseline,
    run_ngspice_transient,
    run_validation_suite,
)


@pytest.fixture(scope="module")
def fx_suite() -> dict:
    return run_validation_suite()


def test_fx_loop_dc_operating_point_agreement(fx_suite: dict) -> None:
    comps: dict[str, FxLoopComparison] = fx_suite["comparisons"]
    for mode in CIR_FILES:
        comp = comps[mode]
        assert comp.max_dc_error_mv <= 5.0
        for node in DC_NODES:
            assert math.isfinite(comp.dc_cpp.nodes[node])
            assert comp.dc_error_mv[node] <= 5.0
        nodes = comp.dc_cpp.nodes
        assert 390.0 < nodes["v3_bplus"] < 400.0
        assert 90.0 < nodes["v3a_g"] < 105.0
        assert 90.0 < nodes["v3a_k"] < 105.0
        assert 230.0 < nodes["v3b_p"] < 245.0
        assert 1.2 < nodes["v3b_k"] < 2.0
        assert abs(nodes["fx_send_jack"]) < 1e-6
        assert abs(nodes["pi_in_from_fx"]) < 1e-6


def test_fx_loop_ac_gains_and_sw1_send_boost(fx_suite: dict) -> None:
    comps: dict[str, FxLoopComparison] = fx_suite["comparisons"]
    for mode, comp in comps.items():
        for f in FX_AC_FREQS_HZ:
            assert abs(comp.ac_cpp.gain_db[f] - comp.ac_ngspice.gain_db[f]) < 0.2, mode
        assert abs(comp.ac_cpp.send_1khz_db - comp.ac_ngspice.send_1khz_db) < 0.1
        assert abs(comp.ac_cpp.phase_1khz_rad - comp.ac_ngspice.phase_1khz_rad) < 0.01

    assert comps["bypass"].ac_cpp.send_1khz_db < -120.0
    inst_send = comps["active_inst"].ac_cpp.send_1khz_db
    line_send = comps["active_line"].ac_cpp.send_1khz_db
    assert inst_send == pytest.approx(-21.74, abs=0.1)
    assert line_send == pytest.approx(-5.94, abs=0.1)
    assert (line_send - inst_send) == pytest.approx(15.80, abs=0.1)


def test_u3_opto_mute_attenuation(fx_suite: dict) -> None:
    mute: FxLoopMuteResult = fx_suite["mute"]
    # With U3_R_MUTED = 100 Ohm behind R58 = 10 kOhm (fx_loop_v1.json), mute delta is ~40.08 dB.
    assert mute.mute_attenuation_db_cpp > 39.0
    assert mute.mute_attenuation_db_ngspice > 39.0
    assert abs(mute.mute_attenuation_db_cpp - mute.mute_attenuation_db_ngspice) < 0.1


def test_fx_loop_transient_waveform_nrmse(fx_suite: dict) -> None:
    comps: dict[str, FxLoopComparison] = fx_suite["comparisons"]
    for mode in CIR_FILES:
        comp = comps[mode]
        for tr in (comp.tran_ngspice, comp.tran_cpp):
            assert np.all(np.isfinite(tr.pi_in_v))
            assert np.all(np.isfinite(tr.send_jack_v))
            assert abs(tr.out_dc_v) < 0.01
        assert comp.waveform_nrmse <= 0.015
        assert abs(comp.tran_cpp.thd_n_percent - comp.tran_ngspice.thd_n_percent) < 0.1


def test_spice_fx_loop_input_validation() -> None:
    with pytest.raises(ValueError, match="mode"):
        run_cir_baseline("invalid")
    with pytest.raises(ValueError, match="drive_peak_v"):
        run_ngspice_transient("bypass", drive_peak_v=0.0)
    with pytest.raises(ValueError, match="r_u3_muted_ohms"):
        measure_ngspice_muted_1khz("bypass", r_u3_muted_ohms=0.0)
    with pytest.raises(FileNotFoundError, match="ngspice"):
        run_cir_baseline("bypass", ngspice_bin="/nonexistent/ngspice")
