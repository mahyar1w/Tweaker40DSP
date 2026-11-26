"""Reference ngspice validation tests for the full Tweaker 40 TWEAKER40-PRE preamp."""

from __future__ import annotations

import math

import numpy as np
import pytest

from Tools.Validation.spice_preamp import (
    MID_CUT_FREQS_HZ,
    PreampSwitchConfig,
    measure_mid_cut_notch,
    measure_pre2_isolated_ac,
    measure_preamp_ac,
    measure_preamp_dc,
    measure_preamp_transient,
)
from Tools.Validation.spice_v1a import AC_TEST_FREQS_HZ


def test_preamp_dc_operating_point() -> None:
    dc_hot = measure_preamp_dc(PreampSwitchConfig(hot=True, include_passive_input=False))
    dc_clean = measure_preamp_dc(PreampSwitchConfig(hot=False, include_passive_input=False))

    for dc in (dc_hot, dc_clean):
        assert dc.bplus_main_v == pytest.approx(325.0, abs=1e-6)
        assert dc.bplus_v1_v == pytest.approx(316.657, abs=0.05)
        assert dc.v1a_plate_v == pytest.approx(241.944, abs=0.05)
        assert dc.v1a_cathode_v == pytest.approx(2.017, abs=0.01)
        assert dc.v1b_plate_v == pytest.approx(213.858, abs=0.05)
        assert dc.v1b_cathode_v == pytest.approx(1.542, abs=0.01)
        assert abs(dc.v1a_grid_v) < 1e-4
        assert abs(dc.v1b_grid_v) < 1e-4
        assert dc.ic1a_out_v == pytest.approx(18.0, abs=0.01)
        assert dc.ic1b_out_v == pytest.approx(0.0, abs=0.01)
        assert abs(dc.preamp_out_v) < 1e-4
        # KCL across R43 (4.7 kOhm) feeds both V1A (R45=100k) and V1B (R40=100k).
        i_r43_ma = (dc.bplus_main_v - dc.bplus_v1_v) / 4.7
        assert i_r43_ma == pytest.approx(dc.v1a_ip_ma + dc.v1b_ip_ma, abs=1e-3)


def test_usa_ac_brit_voicing_differences() -> None:
    usa = measure_preamp_ac(
        PreampSwitchConfig(voicing="usa", hot=True, include_passive_input=False),
        freqs_hz=AC_TEST_FREQS_HZ,
    )
    ac = measure_preamp_ac(
        PreampSwitchConfig(voicing="ac", hot=True, include_passive_input=False),
        freqs_hz=AC_TEST_FREQS_HZ,
    )
    brit = measure_preamp_ac(
        PreampSwitchConfig(voicing="brit", hot=True, include_passive_input=False),
        freqs_hz=AC_TEST_FREQS_HZ,
    )

    # BRIT bypasses R10 (56k) & C5 (180p), giving stronger low-mid/mid girth than USA and AC.
    assert brit.gain_db[180.0] - usa.gain_db[180.0] > 3.0
    assert brit.gain_db[1000.0] - usa.gain_db[1000.0] > 2.5
    # USA shorts R9 (10M) to place C11 (560p) || C5 (180p), boosting 1-4 kHz over AC.
    assert usa.gain_db[1000.0] - ac.gain_db[1000.0] > 2.5
    assert usa.gain_db[4000.0] - ac.gain_db[4000.0] > 2.0


def test_rl3_rl2_hot_vs_clean_boost() -> None:
    hot = measure_preamp_ac(
        PreampSwitchConfig(voicing="usa", hot=True, include_passive_input=False),
        freqs_hz=AC_TEST_FREQS_HZ,
    )
    clean = measure_preamp_ac(
        PreampSwitchConfig(voicing="usa", hot=False, include_passive_input=False),
        freqs_hz=AC_TEST_FREQS_HZ,
    )
    # Combined RL3 (V1A cathode/grid) + RL2 (V1B grid R20=4.7M vs R27=220k) yields >12 dB midband boost.
    assert hot.gain_db[1000.0] - clean.gain_db[1000.0] > 12.0
    assert hot.gain_db[180.0] - clean.gain_db[180.0] > 10.0
    assert hot.gain_db[4000.0] - clean.gain_db[4000.0] > 10.0


def test_tight_and_bright_switches_in_full_preamp() -> None:
    deep = measure_preamp_ac(
        PreampSwitchConfig(voicing="usa", hot=True, tight=False, bright=False, gain_pot=1.0),
        freqs_hz=AC_TEST_FREQS_HZ,
    )
    tight = measure_preamp_ac(
        PreampSwitchConfig(voicing="usa", hot=True, tight=True, bright=False, gain_pot=1.0),
        freqs_hz=AC_TEST_FREQS_HZ,
    )
    assert -7.5 < (tight.gain_db[180.0] - deep.gain_db[180.0]) < -5.5
    assert (tight.gain_db[80.0] - deep.gain_db[80.0]) < -8.0
    assert abs(tight.gain_db[10000.0] - deep.gain_db[10000.0]) < 0.05

    norm_lowg = measure_preamp_ac(
        PreampSwitchConfig(voicing="usa", hot=True, tight=False, bright=False, gain_pot=0.15),
        freqs_hz=AC_TEST_FREQS_HZ,
    )
    bright_lowg = measure_preamp_ac(
        PreampSwitchConfig(voicing="usa", hot=True, tight=False, bright=True, gain_pot=0.15),
        freqs_hz=AC_TEST_FREQS_HZ,
    )
    assert (bright_lowg.gain_db[4000.0] - norm_lowg.gain_db[4000.0]) > 6.0
    assert (bright_lowg.gain_db[10000.0] - norm_lowg.gain_db[10000.0]) > 8.0


def test_tone_stack_bass_mid_treble_pot_sweeps() -> None:
    tr_min = measure_preamp_ac(
        PreampSwitchConfig(voicing="usa", treble_pot=0.0, include_passive_input=False),
        freqs_hz=AC_TEST_FREQS_HZ,
    )
    tr_max = measure_preamp_ac(
        PreampSwitchConfig(voicing="usa", treble_pot=1.0, include_passive_input=False),
        freqs_hz=AC_TEST_FREQS_HZ,
    )
    assert tr_max.gain_db[4000.0] - tr_min.gain_db[4000.0] > 12.0
    assert tr_max.gain_db[10000.0] - tr_min.gain_db[10000.0] > 13.0

    bs_min = measure_preamp_ac(
        PreampSwitchConfig(voicing="usa", bass_pot=0.0, include_passive_input=False),
        freqs_hz=AC_TEST_FREQS_HZ,
    )
    bs_max = measure_preamp_ac(
        PreampSwitchConfig(voicing="usa", bass_pot=1.0, include_passive_input=False),
        freqs_hz=AC_TEST_FREQS_HZ,
    )
    assert bs_max.gain_db[80.0] - bs_min.gain_db[80.0] > 12.0
    assert bs_max.gain_db[180.0] - bs_min.gain_db[180.0] > 8.0

    md_min = measure_preamp_ac(
        PreampSwitchConfig(voicing="usa", mid_pot=0.0, include_passive_input=False),
        freqs_hz=AC_TEST_FREQS_HZ,
    )
    md_max = measure_preamp_ac(
        PreampSwitchConfig(voicing="usa", mid_pot=1.0, include_passive_input=False),
        freqs_hz=AC_TEST_FREQS_HZ,
    )
    assert md_max.gain_db[1000.0] - md_min.gain_db[1000.0] > 6.0


def test_pre2_mid_cut_bridged_t_notch() -> None:
    mc = measure_mid_cut_notch(
        PreampSwitchConfig(voicing="usa", hot=True, include_passive_input=False),
        freqs_hz=MID_CUT_FREQS_HZ,
    )
    # R15=100k damping and R9||R16 loading shift the 667 Hz ideal bridged-T notch down to ~450-490 Hz.
    assert 400.0 <= mc.notch_freq_hz <= 750.0
    assert mc.notch_delta_vs_bypass_db < -4.0
    assert mc.notch_depth_vs_passband_db > 5.0
    # Combined with USA tone stack, Active Mid-Cut scoops 550-667 Hz by ~10 dB below 80 Hz.
    assert mc.active_db[80.0] - mc.active_db[550.0] > 9.5
    assert mc.active_db[2000.0] - mc.active_db[550.0] > 6.0

    # Verify standalone PRE2 bridged-T core (bt_out) and output stage (pre2_eq_out).
    bt_only = measure_pre2_isolated_ac(freqs_hz=MID_CUT_FREQS_HZ, output_node="bt_out")
    bt_min_f = min(MID_CUT_FREQS_HZ, key=lambda f: bt_only.gain_db[f])
    assert 400.0 <= bt_min_f <= 750.0
    assert bt_only.gain_db[40.0] - bt_only.gain_db[bt_min_f] > 6.0

    eq_out = measure_pre2_isolated_ac(freqs_hz=MID_CUT_FREQS_HZ, output_node="pre2_eq_out")
    assert eq_out.gain_db[40.0] - eq_out.gain_db[450.0] > 6.0
    # C7=0.027u || R14=10k introduces high-frequency roll-off above 2 kHz.
    assert eq_out.gain_db[2000.0] - eq_out.gain_db[10000.0] > 4.0


def test_cascaded_v1a_v1b_transient_clipping() -> None:
    ac_hot = measure_preamp_ac(
        PreampSwitchConfig(voicing="usa", hot=True, include_passive_input=False),
        freqs_hz=(1000.0,),
    )
    tr_small = measure_preamp_transient(
        0.02,
        config=PreampSwitchConfig(voicing="usa", hot=True, include_passive_input=False),
        freq_hz=1000.0,
    )
    gain_small_tran = tr_small.fundamental_dbv - 20.0 * math.log10(0.02)
    assert gain_small_tran == pytest.approx(ac_hot.gain_db[1000.0], abs=0.2)

    tr_hot = measure_preamp_transient(
        1.0,
        config=PreampSwitchConfig(voicing="usa", hot=True, include_passive_input=False),
        freq_hz=1000.0,
    )
    tr_clean = measure_preamp_transient(
        1.0,
        config=PreampSwitchConfig(voicing="usa", hot=False, include_passive_input=False),
        freq_hz=1000.0,
    )

    assert np.all(np.isfinite(tr_hot.output_v))
    assert tr_hot.time_s.shape == tr_hot.output_v.shape == (2400,)
    assert abs(tr_hot.out_dc_v) < 0.25
    assert tr_hot.thd_n_percent > 50.0
    assert tr_hot.thd_n_percent > tr_clean.thd_n_percent
    assert tr_hot.v1b_max_vgk_v > 0.0  # V1B driven into grid conduction by V1A output
    assert tr_hot.harmonics_dbc[2] > tr_hot.harmonics_dbc[3]


def test_spice_preamp_input_validation() -> None:
    with pytest.raises(ValueError, match="voicing"):
        PreampSwitchConfig(voicing="invalid")
    with pytest.raises(ValueError, match="treble_pot"):
        PreampSwitchConfig(treble_pot=1.5)
    with pytest.raises(ValueError, match="bplus_main_v"):
        PreampSwitchConfig(bplus_main_v=0.0)
    with pytest.raises(ValueError, match="freqs_hz"):
        measure_preamp_ac(freqs_hz=())
    with pytest.raises(ValueError, match="drive_peak_v"):
        measure_preamp_transient(drive_peak_v=0.0)
    with pytest.raises(FileNotFoundError, match="ngspice"):
        measure_preamp_dc(ngspice_bin="/nonexistent/ngspice")
