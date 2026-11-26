"""Reference ngspice validation tests for the Tweaker 40 V1A 12AX7 stage."""

from __future__ import annotations

import math

import numpy as np
import pytest

from Tools.Validation.spice_v1a import (
    AC_TEST_FREQS_HZ,
    V1ASwitchConfig,
    measure_ac_response,
    measure_c7_anomaly,
    measure_dc_operating_point,
    measure_transient_harmonics,
)


def test_v1a_dc_operating_point() -> None:
    dc_hot = measure_dc_operating_point(V1ASwitchConfig(hot=True, include_passive_network=False))
    dc_clean = measure_dc_operating_point(V1ASwitchConfig(hot=False, include_passive_network=False))

    for dc in (dc_hot, dc_clean):
        assert dc.bplus_main_v == pytest.approx(325.0, abs=1e-6)
        assert dc.bplus_v1_v == pytest.approx(321.4325, abs=0.02)
        assert dc.plate_v == pytest.approx(245.5286, abs=0.02)
        assert dc.cathode_v == pytest.approx(2.0494, abs=0.002)
        assert abs(dc.grid_v) < 1e-5
        assert abs(dc.out_v) < 1e-6
        assert dc.plate_current_ma == pytest.approx(0.7590, abs=0.001)
        # KCL check across R43 (4.7 kOhm) vs R45 (100 kOhm)
        i_r43_ma = (dc.bplus_main_v - dc.bplus_v1_v) / 4.7
        assert i_r43_ma == pytest.approx(dc.plate_current_ma, abs=1e-4)


def test_hot_vs_clean_midband_gain() -> None:
    freqs = (80.0, 180.0, 1000.0, 2000.0, 4000.0, 10000.0)
    ac_hot = measure_ac_response(
        V1ASwitchConfig(hot=True, include_passive_network=False), freqs_hz=freqs
    )
    ac_clean = measure_ac_response(
        V1ASwitchConfig(hot=False, include_passive_network=False), freqs_hz=freqs
    )

    diff_1k = ac_hot.gain_db[1000.0] - ac_clean.gain_db[1000.0]
    diff_2k = ac_hot.gain_db[2000.0] - ac_clean.gain_db[2000.0]
    diff_4k = ac_hot.gain_db[4000.0] - ac_clean.gain_db[4000.0]

    # Manual specifies "+9 dB Gain Boost" in HOT; Koren V1A stage delivers ~8.6-10.0 dB in 1-4 kHz.
    assert 8.0 < diff_1k < 10.5
    assert 8.5 < diff_2k < 10.0
    assert 9.0 < diff_4k < 11.0
    assert diff_1k > (ac_hot.gain_db[80.0] - ac_clean.gain_db[80.0])

    # With full CH1 passive network (R12=220k) at gain=1.0, R24=150k adds divider loading in CLEAN.
    full_hot = measure_ac_response(V1ASwitchConfig(hot=True, tight=False, bright=False, gain_pot=1.0))
    full_clean = measure_ac_response(
        V1ASwitchConfig(hot=False, tight=False, bright=False, gain_pot=1.0)
    )
    assert (full_hot.gain_db[1000.0] - full_clean.gain_db[1000.0]) > diff_1k + 4.0


def test_tight_vs_deep_low_frequency_cut() -> None:
    deep = measure_ac_response(
        V1ASwitchConfig(hot=True, tight=False, bright=False, gain_pot=1.0),
        freqs_hz=AC_TEST_FREQS_HZ,
    )
    tight = measure_ac_response(
        V1ASwitchConfig(hot=True, tight=True, bright=False, gain_pot=1.0),
        freqs_hz=AC_TEST_FREQS_HZ,
    )

    delta_80 = tight.gain_db[80.0] - deep.gain_db[80.0]
    delta_180 = tight.gain_db[180.0] - deep.gain_db[180.0]
    delta_10k = tight.gain_db[10000.0] - deep.gain_db[10000.0]

    # Manual specifies "-6 dB @ 180 Hz" in TIGHT (C9=470p in series with C2=1n).
    assert -7.5 < delta_180 < -5.5
    assert delta_80 < -8.0
    assert delta_80 < delta_180
    assert abs(delta_10k) < 0.05


def test_bright_vs_normal_high_frequency_boost() -> None:
    boosts_4k: list[float] = []
    for gain_pot in (0.05, 0.25, 0.50, 1.00):
        normal = measure_ac_response(
            V1ASwitchConfig(hot=True, tight=False, bright=False, gain_pot=gain_pot)
        )
        bright = measure_ac_response(
            V1ASwitchConfig(hot=True, tight=False, bright=True, gain_pot=gain_pot)
        )
        boosts_4k.append(bright.gain_db[4000.0] - normal.gain_db[4000.0])
        if gain_pot == 0.25:
            assert (bright.gain_db[10000.0] - normal.gain_db[10000.0]) > 6.5

    # Manual specifies "+8 dB @ 4 kHz MAX" at low gain settings, diminishing at high gain.
    assert 7.5 < boosts_4k[0] < 9.0
    assert boosts_4k[1] > 4.5
    assert boosts_4k[2] > 2.5
    assert abs(boosts_4k[3]) < 0.01
    assert boosts_4k[0] > boosts_4k[1] > boosts_4k[2] > boosts_4k[3]


def test_c7_schematic_anomaly_50k_source() -> None:
    c7 = measure_c7_anomaly(source_impedance_ohms=50_000.0, freqs_hz=AC_TEST_FREQS_HZ)
    # Populated C7=0.1uF causes >20 dB treble loss at 1 kHz (~-29.4 dB) with 50 kOhm pickup.
    assert c7.delta_db[1000.0] < -20.0
    assert c7.delta_db[4000.0] < -35.0
    assert c7.delta_db[10000.0] < -45.0
    assert abs(c7.omitted_db[1000.0] - c7.omitted_db[80.0]) < 0.05


def test_transient_thdn_harmonics_and_grid_conduction() -> None:
    ac_hot = measure_ac_response(
        V1ASwitchConfig(hot=True, include_passive_network=False), freqs_hz=(1000.0,)
    )
    ac_clean = measure_ac_response(
        V1ASwitchConfig(hot=False, include_passive_network=False), freqs_hz=(1000.0,)
    )

    tr_hot_small = measure_transient_harmonics(0.1, freq_hz=1000.0, hot=True)
    tr_clean_small = measure_transient_harmonics(0.1, freq_hz=1000.0, hot=False)

    # Small-signal transient fundamental gain matches small-signal .ac 1 kHz gain within 0.1 dB.
    gain_hot_tran = tr_hot_small.fundamental_dbv - 20.0 * math.log10(0.1)
    gain_clean_tran = tr_clean_small.fundamental_dbv - 20.0 * math.log10(0.1)
    assert gain_hot_tran == pytest.approx(ac_hot.gain_db[1000.0], abs=0.1)
    assert gain_clean_tran == pytest.approx(ac_clean.gain_db[1000.0], abs=0.1)

    tr_hot_drive = measure_transient_harmonics(2.5, freq_hz=1000.0, hot=True)
    tr_clean_drive = measure_transient_harmonics(2.5, freq_hz=1000.0, hot=False)

    assert np.all(np.isfinite(tr_hot_drive.output_v))
    assert tr_hot_drive.time_s.shape == tr_hot_drive.output_v.shape == (2400,)
    assert abs(tr_hot_drive.out_dc_v) < 0.25
    assert tr_hot_drive.thd_n_percent > 15.0
    assert tr_clean_drive.thd_n_percent < 5.0
    assert tr_hot_drive.thd_n_percent > tr_clean_drive.thd_n_percent
    # Triode asymmetric transfer yields strong 2nd harmonic dominance (H2 > H3 in dBc).
    assert tr_hot_drive.harmonics_dbc[2] > tr_hot_drive.harmonics_dbc[3]
    # 2.5 Vpk drive in HOT pushes grid positive relative to cathode.
    assert tr_hot_drive.max_vgk_v > 0.0
    assert tr_clean_drive.max_vgk_v < 0.0


def test_spice_v1a_input_validation() -> None:
    with pytest.raises(ValueError, match="gain_pot"):
        V1ASwitchConfig(gain_pot=1.2)
    with pytest.raises(ValueError, match="bplus_main_v"):
        V1ASwitchConfig(bplus_main_v=-10.0)
    with pytest.raises(ValueError, match="freqs_hz"):
        measure_ac_response(freqs_hz=())
    with pytest.raises(ValueError, match="source_impedance_ohms"):
        measure_c7_anomaly(source_impedance_ohms=0.0)
    with pytest.raises(ValueError, match="drive_peak_v"):
        measure_transient_harmonics(drive_peak_v=-1.0)
    with pytest.raises(FileNotFoundError, match="ngspice"):
        measure_dc_operating_point(ngspice_bin="/nonexistent/ngspice")
