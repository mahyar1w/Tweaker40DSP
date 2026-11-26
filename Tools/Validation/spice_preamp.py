"""Offline ngspice validation suite for the full Tweaker 40 TWEAKER40-PRE preamp."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tempfile
from typing import Any, Sequence

import numpy as np

from Tools.Validation.metrics import dc_offset, peak, rms, spectral_magnitude_db, thd_n
from Tools.Validation.spice_v1a import (
    AC_TEST_FREQS_HZ,
    B_PLUS_MAIN_VOLTS,
    DEFAULT_NGSPICE_BIN,
    TRIODE_12AX7_KOREN_SUBCKT,
    AcFrequencyResponse,
    _parse_scalar,
    _parse_series,
    run_ngspice,
)


PREAMP_SWEEP_FREQS_HZ: tuple[float, ...] = (
    80.0,
    180.0,
    400.0,
    667.0,
    1000.0,
    2000.0,
    4000.0,
    10000.0,
)

# Dense log-spaced grid around 400-1200 Hz for accurate bridged-T notch localization.
MID_CUT_FREQS_HZ: tuple[float, ...] = (
    40.0,
    80.0,
    120.0,
    180.0,
    250.0,
    350.0,
    450.0,
    550.0,
    600.0,
    640.0,
    667.0,
    700.0,
    750.0,
    800.0,
    900.0,
    1000.0,
    1500.0,
    2000.0,
    4000.0,
    10000.0,
)

# Exact behavioral NE5532 op-amp subcircuit frozen in INTERFACES.md.
OPAMP_NE5532_SUBCKT = """.subckt OPAMP_NE5532 INP INN OUT REF
B_OUT OUT REF I = (V(OUT,REF) - 16.0*tanh((1e5/16.0)*V(INP,INN))) / 50.0 + 1e-12*V(OUT,REF)
R_IN INP INN 1e12
.ends OPAMP_NE5532"""


@dataclass(frozen=True)
class PreampSwitchConfig:
    """Front-panel, tone-stack, and relay configuration for TWEAKER40-PRE."""

    voicing: str = "usa"  # SW6: "usa", "ac", or "brit"
    hot: bool = True  # RL3 + RL2: True = HOT, False = CLEAN
    tight: bool = False  # SW5: True = TIGHT, False = DEEP
    bright: bool = False  # SW4: True = BRIGHT, False = NORMAL
    mid_cut: bool = False  # PRE2 RL1: True = Active Mid-Cut EQ, False = Bypass
    gain_pot: float = 1.0  # VR2 (05A1M) resistance fraction in [0, 1]
    treble_pot: float = 0.5  # VR5 (B250K) in [0, 1]
    bass_pot: float = 0.5  # VR3 (05A1M) in [0, 1]
    mid_pot: float = 0.5  # VR4 (B25K) in [0, 1]
    master_pot: float = 1.0  # VR7 (05A1M) in [0, 1]
    include_passive_input: bool = True
    bplus_main_v: float = B_PLUS_MAIN_VOLTS

    def __post_init__(self) -> None:
        if self.voicing not in ("usa", "ac", "brit"):
            raise ValueError(f"voicing must be 'usa', 'ac', or 'brit', got {self.voicing!r}")
        for name in ("gain_pot", "treble_pot", "bass_pot", "mid_pot", "master_pot"):
            val = getattr(self, name)
            if not np.isfinite(val) or not (0.0 <= val <= 1.0):
                raise ValueError(f"{name} must be in [0.0, 1.0], got {val!r}")
        if not np.isfinite(self.bplus_main_v) or self.bplus_main_v <= 0.0:
            raise ValueError(f"bplus_main_v must be positive, got {self.bplus_main_v!r}")


@dataclass(frozen=True)
class PreampDcOperatingPoint:
    """Quiescent DC operating point across V1A, V1B, and PRE2 IC1A/IC1B."""

    bplus_main_v: float
    bplus_v1_v: float
    v1a_plate_v: float
    v1a_cathode_v: float
    v1a_grid_v: float
    v1a_ip_ma: float
    v1b_plate_v: float
    v1b_cathode_v: float
    v1b_grid_v: float
    v1b_ip_ma: float
    ic1a_out_v: float
    ic1b_out_v: float
    preamp_out_v: float


@dataclass(frozen=True)
class MidCutNotchMetrics:
    """PRE2 Active Mid-Cut EQ vs Bypass response and bridged-T notch measurements."""

    freqs_hz: tuple[float, ...]
    active_db: dict[float, float]
    bypass_db: dict[float, float]
    delta_db: dict[float, float]
    notch_freq_hz: float
    notch_delta_vs_bypass_db: float
    notch_depth_vs_passband_db: float


@dataclass(frozen=True)
class PreampTransientMetrics:
    """Uniformly resampled cascaded V1A -> V1B -> ToneStack -> PRE2 transient metrics."""

    drive_peak_v: float
    freq_hz: float
    sample_rate: int
    hot: bool
    voicing: str
    mid_cut: bool
    time_s: np.ndarray
    input_v: np.ndarray
    v1a_out_v: np.ndarray
    v1b_out_v: np.ndarray
    output_v: np.ndarray
    v1a_max_vgk_v: float
    v1b_max_vgk_v: float
    out_rms_v: float
    out_peak_v: float
    out_dc_v: float
    thd_n_ratio: float
    thd_n_percent: float
    fundamental_dbv: float
    harmonics_dbc: dict[int, float]


def _pre2_eq_netlist_lines(in_node: str, eq_out_node: str) -> str:
    """Shared PRE2 PCB IC1A/IC1B bridged-T Mid-Cut EQ netlist block."""
    return f"""R18_pre2 {in_node} pre2_c9_in 10k
C9_pre2 pre2_c9_in pre2_bias_in 10u
R21_pre2 pre2_bias_in vref_18v 470k
C12_pre2 vref_18v 0 10u
R20_pre2 pre2_bias_in ic1a_inp 10k
Xic1a ic1a_inp ic1a_out ic1a_out vref_18v OPAMP_NE5532
R19_pre2 ic1a_out pre2_c8_in 100
C8_pre2 pre2_c8_in bt_in 10u
R17_pre2 bt_in 0 220k
R12_pre2 bt_in bt_mid 220k
R10_pre2 bt_mid bt_out 220k
C6_pre2 bt_in bt_out 250p
C5_pre2 bt_mid bt_c5_bot 0.0047u
R15_pre2 bt_c5_bot 0 100k
R9_pre2 bt_out 0 1Meg
C4_pre2 bt_out ic1b_inp_node 10u
R16_pre2 ic1b_inp_node 0 470k
R13_pre2 ic1b_inp_node ic1b_inp 10k
Xic1b ic1b_inp ic1b_inn ic1b_out 0 OPAMP_NE5532
R11_pre2 ic1b_out ic1b_inn 47k
C3_pre2 ic1b_out ic1b_inn 22p
R7_pre2 ic1b_inn pre2_c1_top 10k
C1_pre2 pre2_c1_top 0 10u
R8_pre2 ic1b_out pre2_c2_in 4.7k
C2_pre2 pre2_c2_in {eq_out_node} 10u
C7_pre2 {eq_out_node} 0 0.027u
R14_pre2 {eq_out_node} 0 10k"""


def build_preamp_netlist(
    config: PreampSwitchConfig,
    source_line: str,
    control_block: str,
    title: str = "Tweaker40 Full Preamp (TWEAKER40-PRE)",
) -> str:
    """Build an ngspice netlist from immutable TWEAKER40-PRE values and switch states."""
    r_r24 = "1e12" if config.hot else "150k"
    r_r18_byp = "1m" if config.hot else "56k"
    r_rl2_grid = "4.7Meg" if config.hot else "220k"

    passive_lines = ""
    if config.include_passive_input:
        r_sw5 = "1e12" if config.tight else "1m"
        r_sw4 = "1m" if config.bright else "1e12"
        r_vr2_up = max(1e-3, (1.0 - config.gain_pot) * 1.0e6)
        r_vr2_dn = max(1e-3, config.gain_pot * 1.0e6)
        passive_lines = f"""R23 in_buf_out 0 4.7Meg
R1_pre1 in_buf_out 0 4.7Meg
R17_pre1 in_buf_out 0 4.7Meg
C2_pre1 in_buf_out tight_mid 1n
C9_pre1 tight_mid tight_out 470p
Rsw5 tight_mid tight_out {r_sw5}
R12_pre1 tight_out bright_in 220k
R11_pre1 bright_in bright_sw 10Meg
Rsw4 bright_in bright_sw {r_sw4}
C12_pre1 bright_sw gain_out 150p
Rvr2_up bright_in gain_out {r_vr2_up:.6g}
Rvr2_dn gain_out 0 {r_vr2_dn:.6g}
"""

    # SW6 (2P3T) USA / AC / BRIT tone stack configuration.
    r_sw6_slope = "1m" if config.voicing == "brit" else "1e12"
    r_sw6_treb = "1m" if config.voicing == "brit" else "1e12"
    r_sw6_usa = "1m" if config.voicing == "usa" else "1e12"

    r_vr5_up = max(1e-3, (1.0 - config.treble_pot) * 250.0e3)
    r_vr5_dn = max(1e-3, config.treble_pot * 250.0e3)
    r_vr3 = max(1e-3, config.bass_pot * 1.0e6)
    r_vr4 = max(1e-3, config.mid_pot * 25.0e3)
    r_vr7_up = max(1e-3, (1.0 - config.master_pot) * 1.0e6)
    r_vr7_dn = max(1e-3, config.master_pot * 1.0e6)

    # PRE2 RL1 active Mid-Cut EQ vs Bypass.
    r_pre2_in = "1m" if config.mid_cut else "1e12"
    r_pre2_in_gnd = "1e12" if config.mid_cut else "1m"
    r_rl1_eq = "1m" if config.mid_cut else "1e12"
    r_rl1_byp = "1e12" if config.mid_cut else "1m"

    return f"""{title}
{TRIODE_12AX7_KOREN_SUBCKT}
{OPAMP_NE5532_SUBCKT}
* Supplies (TWEAKER40-PRE + POWER CN1 -> PRE2 CN5.2)
Vbplus bplus_main 0 DC {config.bplus_main_v:.6g}
Vref18 vref_18v 0 DC 18.0
R43 bplus_main bplus_v1 4.7k
C44 bplus_v1 0 10u

* V1A (PRE1 V-1 pins 6,7,8) & RL3
R45 bplus_v1 v1a_plate 100k
C47 bplus_v1 v1a_plate 470p
Xv1a v1a_plate v1a_grid v1a_cathode TRIODE_12AX7_KOREN
R38 v1a_cathode 0 2.7k
C30 v1a_cathode v1a_cbyp 0.68u
R18_pre1 v1a_cbyp 0 {r_r18_byp}
R21_pre1 gain_out 0 4.7Meg
R25 gain_out v1a_grid_mid 10k
R24 v1a_grid_mid 0 {r_r24}
R31 v1a_grid_mid v1a_grid 10k

* Interstage V1A -> V1B & RL2 (C33 is NO PART on TWEAKER40-PRE)
C45 v1a_plate v1a_to_v1b 0.022u
R33 v1a_to_v1b v1b_grid 470k
R26 v1b_grid 0 470k
C23 v1b_grid 0 470p
R_rl2 v1b_grid 0 {r_rl2_grid}

* V1B (PRE1 V-1 pins 1,2,3)
R40 bplus_v1 v1b_plate 100k
C40 bplus_v1 v1b_plate 470p
Xv1b v1b_plate v1b_grid v1b_cathode TRIODE_12AX7_KOREN
R28 v1b_cathode 0 1.5k
C28 v1b_cathode 0 10u
C34 v1b_plate ts_in 0.1u
R29 ts_in 0 4.7Meg

* SW6 USA/AC/BRIT Tone Stack (VR5 Treble, VR3 Bass, VR4 Mid)
R10_pre1 ts_in ts_slope_mid 56k
R2_pre1 ts_slope_mid ts_low_node 33k
C10_pre1 ts_in ts_treble_mid 470p
C5_pre1 ts_treble_mid ts_treble_out 180p
C11_pre1 ts_treble_mid ts_c11_top 560p
R9_pre1 ts_c11_top ts_treble_out 10Meg
Rsw6_slope ts_in ts_slope_mid {r_sw6_slope}
Rsw6_treb ts_treble_mid ts_treble_out {r_sw6_treb}
Rsw6_usa ts_c11_top ts_treble_out {r_sw6_usa}
Rvr5_up ts_treble_out ts_out {r_vr5_up:.6g}
Rvr5_dn ts_out ts_bass_top {r_vr5_dn:.6g}
C3_pre1 ts_low_node ts_bass_top 0.022u
Rvr3 ts_bass_top ts_mid_top {r_vr3:.6g}
C4_pre1 ts_low_node ts_mid_top 0.018u
Rvr4 ts_mid_top 0 {r_vr4:.6g}

* Master Volume (VR7 CH1 MASTER) & PRE1 CN2 -> PRE2 CN4
Rvr7_up ts_out master_out {r_vr7_up:.6g}
Rvr7_dn master_out 0 {r_vr7_dn:.6g}
R3_pre1 master_out 0 1Meg

* PRE2 PCB RL1 & IC1A/IC1B Active Bridged-T Mid-Cut EQ
R_pre2_in master_out pre2_in {r_pre2_in}
R_pre2_in_gnd pre2_in 0 {r_pre2_in_gnd}
{_pre2_eq_netlist_lines("pre2_in", "pre2_eq_out")}
R_rl1_eq pre2_eq_out preamp_out {r_rl1_eq}
R_rl1_byp master_out preamp_out {r_rl1_byp}
R_out_load preamp_out 0 10Meg

{passive_lines}{source_line}
.control
{control_block}
.endc
.end
"""


def measure_preamp_dc(
    config: PreampSwitchConfig | None = None,
    *,
    ngspice_bin: str = DEFAULT_NGSPICE_BIN,
) -> PreampDcOperatingPoint:
    """Compute quiescent DC operating points for V1A, V1B, and PRE2 IC1A/IC1B."""
    cfg = config or PreampSwitchConfig(hot=True, include_passive_input=False)
    drive_node = "in_buf_out" if cfg.include_passive_input else "gain_out"
    src = f"Vin {drive_node} 0 DC 0"
    ctrl = (
        "op\n"
        "print v(bplus_main) v(bplus_v1) v(v1a_plate) v(v1a_cathode) v(v1a_grid) "
        "v(v1b_plate) v(v1b_cathode) v(v1b_grid) v(ic1a_out) v(ic1b_out) v(preamp_out)"
    )
    stdout = run_ngspice(
        build_preamp_netlist(cfg, src, ctrl, "Tweaker40 Full Preamp DC OP"),
        ngspice_bin=ngspice_bin,
    )
    bplus_main_v = _parse_scalar(stdout, "v(bplus_main)")
    bplus_v1_v = _parse_scalar(stdout, "v(bplus_v1)")
    v1a_plate_v = _parse_scalar(stdout, "v(v1a_plate)")
    v1b_plate_v = _parse_scalar(stdout, "v(v1b_plate)")
    return PreampDcOperatingPoint(
        bplus_main_v=bplus_main_v,
        bplus_v1_v=bplus_v1_v,
        v1a_plate_v=v1a_plate_v,
        v1a_cathode_v=_parse_scalar(stdout, "v(v1a_cathode)"),
        v1a_grid_v=_parse_scalar(stdout, "v(v1a_grid)"),
        v1a_ip_ma=(bplus_v1_v - v1a_plate_v) / 100.0,
        v1b_plate_v=v1b_plate_v,
        v1b_cathode_v=_parse_scalar(stdout, "v(v1b_cathode)"),
        v1b_grid_v=_parse_scalar(stdout, "v(v1b_grid)"),
        v1b_ip_ma=(bplus_v1_v - v1b_plate_v) / 100.0,
        ic1a_out_v=_parse_scalar(stdout, "v(ic1a_out)"),
        ic1b_out_v=_parse_scalar(stdout, "v(ic1b_out)"),
        preamp_out_v=_parse_scalar(stdout, "v(preamp_out)"),
    )


def measure_preamp_ac(
    config: PreampSwitchConfig | None = None,
    freqs_hz: Sequence[float] = PREAMP_SWEEP_FREQS_HZ,
    output_node: str = "preamp_out",
    *,
    ngspice_bin: str = DEFAULT_NGSPICE_BIN,
) -> AcFrequencyResponse:
    """Compute small-signal AC gain (dB) and phase (rad) at exact target frequencies."""
    cfg = config or PreampSwitchConfig()
    freq_tuple = tuple(float(f) for f in freqs_hz)
    if not freq_tuple or any(not np.isfinite(f) or f <= 0.0 for f in freq_tuple):
        raise ValueError(f"freqs_hz must contain positive finite frequencies, got {freqs_hz!r}")
    if not output_node or not output_node.replace("_", "").isalnum():
        raise ValueError(f"Invalid output_node {output_node!r}")

    drive_node = "in_buf_out" if cfg.include_passive_input else "gain_out"
    src = f"Vin {drive_node} 0 DC 0 AC 1"
    freq_list = " ".join(f"{f:.12g}" for f in freq_tuple)
    ctrl = f"""foreach freq {freq_list}
  ac lin 1 $freq $freq
  print vdb({output_node}) vp({output_node})
end"""
    stdout = run_ngspice(
        build_preamp_netlist(cfg, src, ctrl, "Tweaker40 Full Preamp AC Sweep"),
        ngspice_bin=ngspice_bin,
    )
    gains = _parse_series(stdout, f"vdb({output_node})", len(freq_tuple))
    phases = _parse_series(stdout, f"vp({output_node})", len(freq_tuple))
    return AcFrequencyResponse(
        freqs_hz=freq_tuple,
        gain_db=dict(zip(freq_tuple, gains)),
        phase_rad=dict(zip(freq_tuple, phases)),
    )


def measure_mid_cut_notch(
    config: PreampSwitchConfig | None = None,
    freqs_hz: Sequence[float] = MID_CUT_FREQS_HZ,
    *,
    ngspice_bin: str = DEFAULT_NGSPICE_BIN,
) -> MidCutNotchMetrics:
    """Compare PRE2 Active Mid-Cut EQ vs Bypass and measure bridged-T notch frequency and depth."""
    base = config or PreampSwitchConfig(include_passive_input=False)
    freq_tuple = tuple(float(f) for f in freqs_hz)
    active_cfg = PreampSwitchConfig(
        voicing=base.voicing,
        hot=base.hot,
        tight=base.tight,
        bright=base.bright,
        mid_cut=True,
        gain_pot=base.gain_pot,
        treble_pot=base.treble_pot,
        bass_pot=base.bass_pot,
        mid_pot=base.mid_pot,
        master_pot=base.master_pot,
        include_passive_input=base.include_passive_input,
        bplus_main_v=base.bplus_main_v,
    )
    bypass_cfg = PreampSwitchConfig(
        voicing=base.voicing,
        hot=base.hot,
        tight=base.tight,
        bright=base.bright,
        mid_cut=False,
        gain_pot=base.gain_pot,
        treble_pot=base.treble_pot,
        bass_pot=base.bass_pot,
        mid_pot=base.mid_pot,
        master_pot=base.master_pot,
        include_passive_input=base.include_passive_input,
        bplus_main_v=base.bplus_main_v,
    )
    ac_active = measure_preamp_ac(active_cfg, freqs_hz=freq_tuple, ngspice_bin=ngspice_bin)
    ac_bypass = measure_preamp_ac(bypass_cfg, freqs_hz=freq_tuple, ngspice_bin=ngspice_bin)
    delta = {f: ac_active.gain_db[f] - ac_bypass.gain_db[f] for f in freq_tuple}
    # Search midrange band (100..2000 Hz) so C7 (27 nF) ultrasonic roll-off at 10 kHz is not misread as the notch.
    mid_band = [f for f in freq_tuple if 100.0 <= f <= 2000.0] or list(freq_tuple)
    notch_f = min(mid_band, key=lambda f: delta[f])
    low_band = [delta[f] for f in freq_tuple if f < notch_f]
    passband_ref = max(low_band) if low_band else delta[freq_tuple[0]]
    return MidCutNotchMetrics(
        freqs_hz=freq_tuple,
        active_db=ac_active.gain_db,
        bypass_db=ac_bypass.gain_db,
        delta_db=delta,
        notch_freq_hz=notch_f,
        notch_delta_vs_bypass_db=delta[notch_f],
        notch_depth_vs_passband_db=passband_ref - delta[notch_f],
    )


def measure_pre2_isolated_ac(
    freqs_hz: Sequence[float] = MID_CUT_FREQS_HZ,
    output_node: str = "pre2_eq_out",
    *,
    ngspice_bin: str = DEFAULT_NGSPICE_BIN,
) -> AcFrequencyResponse:
    """Measure standalone PRE2 IC1A/IC1B bridged-T Mid-Cut EQ transfer function (pre2_in -> output_node)."""
    freq_tuple = tuple(float(f) for f in freqs_hz)
    if not freq_tuple or any(not np.isfinite(f) or f <= 0.0 for f in freq_tuple):
        raise ValueError(f"freqs_hz must contain positive finite frequencies, got {freqs_hz!r}")
    if output_node not in ("bt_out", "pre2_eq_out"):
        raise ValueError(f"Unsupported output_node {output_node!r}")

    freq_list = " ".join(f"{f:.12g}" for f in freq_tuple)
    netlist = f"""Tweaker40 Isolated PRE2 Mid-Cut EQ AC Sweep
{OPAMP_NE5532_SUBCKT}
Vref18 vref_18v 0 DC 18.0
Vin pre2_in 0 DC 0 AC 1
{_pre2_eq_netlist_lines("pre2_in", "pre2_eq_out")}
.control
foreach freq {freq_list}
  ac lin 1 $freq $freq
  print vdb({output_node}) vp({output_node})
end
.endc
.end
"""
    stdout = run_ngspice(netlist, ngspice_bin=ngspice_bin)
    gains = _parse_series(stdout, f"vdb({output_node})", len(freq_tuple))
    phases = _parse_series(stdout, f"vp({output_node})", len(freq_tuple))
    return AcFrequencyResponse(
        freqs_hz=freq_tuple,
        gain_db=dict(zip(freq_tuple, gains)),
        phase_rad=dict(zip(freq_tuple, phases)),
    )


def measure_preamp_transient(
    drive_peak_v: float = 1.0,
    *,
    config: PreampSwitchConfig | None = None,
    freq_hz: float = 1000.0,
    sample_rate: int = 48000,
    settle_s: float = 0.05,
    measure_s: float = 0.05,
    max_step_s: float = 5e-6,
    ngspice_bin: str = DEFAULT_NGSPICE_BIN,
) -> PreampTransientMetrics:
    """Run ngspice transient sine excitation on the full preamp and extract THD+N and harmonics."""
    if not np.isfinite(drive_peak_v) or drive_peak_v <= 0.0:
        raise ValueError(f"drive_peak_v must be positive, got {drive_peak_v!r}")
    if not np.isfinite(freq_hz) or freq_hz <= 0.0:
        raise ValueError(f"freq_hz must be positive, got {freq_hz!r}")
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")
    if settle_s < 0.0 or measure_s <= 0.0 or max_step_s <= 0.0:
        raise ValueError("Transient durations and max_step_s must be valid positive durations")

    cfg = config or PreampSwitchConfig(include_passive_input=False)
    drive_node = "in_buf_out" if cfg.include_passive_input else "gain_out"
    total_s = settle_s + measure_s
    src = f"Vin {drive_node} 0 SIN(0 {drive_peak_v:.6g} {freq_hz:.6g})"

    with tempfile.TemporaryDirectory(prefix="tweaker40_preamp_tran_") as tmp:
        tmp_dir = Path(tmp)
        dat_path = tmp_dir / "tran.dat"
        ctrl = f"""set wr_singlescale
tran {max_step_s:.6g} {total_s:.6g} 0 {max_step_s:.6g}
wrdata {dat_path} v({drive_node}) v(v1a_to_v1b) v(ts_in) v(preamp_out) v(v1a_grid) v(v1a_cathode) v(v1b_grid) v(v1b_cathode)"""
        run_ngspice(
            build_preamp_netlist(cfg, src, ctrl, "Tweaker40 Full Preamp Transient"),
            ngspice_bin=ngspice_bin,
            work_dir=tmp_dir,
        )
        raw = np.loadtxt(dat_path, dtype=np.float64)

    if raw.ndim != 2 or raw.shape[1] != 9 or raw.shape[0] < 16:
        raise RuntimeError(f"Unexpected ngspice wrdata shape {raw.shape}")

    t_sp = raw[:, 0]
    n_start = int(round(settle_s * sample_rate))
    n_meas = int(round(measure_s * sample_rate))
    t_u = (np.arange(n_start, n_start + n_meas, dtype=np.float64)) / float(sample_rate)

    v_in = np.interp(t_u, t_sp, raw[:, 1])
    v_v1a_out = np.interp(t_u, t_sp, raw[:, 2])
    v_v1b_out = np.interp(t_u, t_sp, raw[:, 3])
    v_out = np.interp(t_u, t_sp, raw[:, 4])
    v1a_vgk = np.interp(t_u, t_sp, raw[:, 5]) - np.interp(t_u, t_sp, raw[:, 6])
    v1b_vgk = np.interp(t_u, t_sp, raw[:, 7]) - np.interp(t_u, t_sp, raw[:, 8])

    thdn = thd_n(v_out, sample_rate=sample_rate, fundamental_hz=freq_hz)
    fft_freqs, mag_db = spectral_magnitude_db(v_out, sample_rate=sample_rate, window="blackmanharris")

    harm_db: dict[int, float] = {}
    for order in range(1, 6):
        target_f = freq_hz * float(order)
        if target_f >= 0.49 * float(sample_rate):
            break
        k_center = int(round(target_f * float(v_out.size) / float(sample_rate)))
        lo = max(1, k_center - 1)
        hi = min(fft_freqs.size, k_center + 2)
        harm_db[order] = float(np.max(mag_db[lo:hi]))

    h1_dbv = harm_db[1]
    harmonics_dbc = {order: val - h1_dbv for order, val in harm_db.items() if order >= 2}

    return PreampTransientMetrics(
        drive_peak_v=float(drive_peak_v),
        freq_hz=float(freq_hz),
        sample_rate=sample_rate,
        hot=cfg.hot,
        voicing=cfg.voicing,
        mid_cut=cfg.mid_cut,
        time_s=t_u - settle_s,
        input_v=v_in,
        v1a_out_v=v_v1a_out,
        v1b_out_v=v_v1b_out,
        output_v=v_out,
        v1a_max_vgk_v=float(np.max(v1a_vgk)),
        v1b_max_vgk_v=float(np.max(v1b_vgk)),
        out_rms_v=rms(v_out),
        out_peak_v=peak(v_out),
        out_dc_v=dc_offset(v_out),
        thd_n_ratio=thdn,
        thd_n_percent=thdn * 100.0,
        fundamental_dbv=h1_dbv,
        harmonics_dbc=harmonics_dbc,
    )


def run_validation_suite(*, ngspice_bin: str = DEFAULT_NGSPICE_BIN) -> dict[str, Any]:
    """Run all Wave 3 full-preamp SPICE checks (DC, AC voicings/pots/switches, Mid-Cut, transient)."""
    dc_hot = measure_preamp_dc(
        PreampSwitchConfig(hot=True, include_passive_input=False), ngspice_bin=ngspice_bin
    )
    dc_clean = measure_preamp_dc(
        PreampSwitchConfig(hot=False, include_passive_input=False), ngspice_bin=ngspice_bin
    )

    voicing_ac = {
        mode: measure_preamp_ac(
            PreampSwitchConfig(voicing=mode, hot=True, include_passive_input=False),
            freqs_hz=AC_TEST_FREQS_HZ,
            ngspice_bin=ngspice_bin,
        )
        for mode in ("usa", "ac", "brit")
    }

    clean_ac = measure_preamp_ac(
        PreampSwitchConfig(voicing="usa", hot=False, include_passive_input=False),
        freqs_hz=AC_TEST_FREQS_HZ,
        ngspice_bin=ngspice_bin,
    )

    full_deep = measure_preamp_ac(
        PreampSwitchConfig(voicing="usa", hot=True, tight=False, bright=False, gain_pot=1.0),
        freqs_hz=AC_TEST_FREQS_HZ,
        ngspice_bin=ngspice_bin,
    )
    full_tight = measure_preamp_ac(
        PreampSwitchConfig(voicing="usa", hot=True, tight=True, bright=False, gain_pot=1.0),
        freqs_hz=AC_TEST_FREQS_HZ,
        ngspice_bin=ngspice_bin,
    )
    full_norm_lowg = measure_preamp_ac(
        PreampSwitchConfig(voicing="usa", hot=True, tight=False, bright=False, gain_pot=0.15),
        freqs_hz=AC_TEST_FREQS_HZ,
        ngspice_bin=ngspice_bin,
    )
    full_bright_lowg = measure_preamp_ac(
        PreampSwitchConfig(voicing="usa", hot=True, tight=False, bright=True, gain_pot=0.15),
        freqs_hz=AC_TEST_FREQS_HZ,
        ngspice_bin=ngspice_bin,
    )

    pot_sweeps = {
        "treble_min": measure_preamp_ac(
            PreampSwitchConfig(voicing="usa", treble_pot=0.0, include_passive_input=False),
            freqs_hz=AC_TEST_FREQS_HZ,
            ngspice_bin=ngspice_bin,
        ),
        "treble_max": measure_preamp_ac(
            PreampSwitchConfig(voicing="usa", treble_pot=1.0, include_passive_input=False),
            freqs_hz=AC_TEST_FREQS_HZ,
            ngspice_bin=ngspice_bin,
        ),
        "bass_min": measure_preamp_ac(
            PreampSwitchConfig(voicing="usa", bass_pot=0.0, include_passive_input=False),
            freqs_hz=AC_TEST_FREQS_HZ,
            ngspice_bin=ngspice_bin,
        ),
        "bass_max": measure_preamp_ac(
            PreampSwitchConfig(voicing="usa", bass_pot=1.0, include_passive_input=False),
            freqs_hz=AC_TEST_FREQS_HZ,
            ngspice_bin=ngspice_bin,
        ),
        "mid_min": measure_preamp_ac(
            PreampSwitchConfig(voicing="usa", mid_pot=0.0, include_passive_input=False),
            freqs_hz=AC_TEST_FREQS_HZ,
            ngspice_bin=ngspice_bin,
        ),
        "mid_max": measure_preamp_ac(
            PreampSwitchConfig(voicing="usa", mid_pot=1.0, include_passive_input=False),
            freqs_hz=AC_TEST_FREQS_HZ,
            ngspice_bin=ngspice_bin,
        ),
    }

    mid_cut = measure_mid_cut_notch(
        PreampSwitchConfig(voicing="usa", hot=True, include_passive_input=False),
        ngspice_bin=ngspice_bin,
    )

    transient = {
        (hot, amp): measure_preamp_transient(
            amp,
            config=PreampSwitchConfig(voicing="usa", hot=hot, include_passive_input=False),
            freq_hz=1000.0,
            ngspice_bin=ngspice_bin,
        )
        for hot in (True, False)
        for amp in (0.02, 0.2, 1.0)
    }

    return {
        "dc_hot": dc_hot,
        "dc_clean": dc_clean,
        "voicing_ac": voicing_ac,
        "clean_ac": clean_ac,
        "full_deep": full_deep,
        "full_tight": full_tight,
        "full_norm_lowg": full_norm_lowg,
        "full_bright_lowg": full_bright_lowg,
        "pot_sweeps": pot_sweeps,
        "mid_cut": mid_cut,
        "transient": transient,
    }


def _fmt_ac_row(label: str, gains: dict[float, float], freqs: Sequence[float] = AC_TEST_FREQS_HZ) -> str:
    cols = " | ".join(f"{gains[f]:+7.3f}" for f in freqs)
    return f"{label:<32s} | {cols}"


def main() -> int:
    res = run_validation_suite()
    for name in ("dc_hot", "dc_clean"):
        dc: PreampDcOperatingPoint = res[name]
        tag = "HOT  " if name == "dc_hot" else "CLEAN"
        print(
            f"[DC {tag}] B+_V1={dc.bplus_v1_v:.4f}V | "
            f"V1A: Vp={dc.v1a_plate_v:.4f}V Vk={dc.v1a_cathode_v:.4f}V Ip={dc.v1a_ip_ma:.4f}mA | "
            f"V1B: Vp={dc.v1b_plate_v:.4f}V Vk={dc.v1b_cathode_v:.4f}V Ip={dc.v1b_ip_ma:.4f}mA | "
            f"IC1A={dc.ic1a_out_v:.4f}V IC1B={dc.ic1b_out_v:.4f}V"
        )

    print("\n[AC Gain dB @ 80, 180, 1k, 4k, 10k Hz]")
    for mode in ("usa", "ac", "brit"):
        print(_fmt_ac_row(f"Core Preamp {mode.upper()} HOT", res["voicing_ac"][mode].gain_db))
    print(_fmt_ac_row("Core Preamp USA CLEAN", res["clean_ac"].gain_db))
    hot_clean_delta = {
        f: res["voicing_ac"]["usa"].gain_db[f] - res["clean_ac"].gain_db[f]
        for f in AC_TEST_FREQS_HZ
    }
    print(_fmt_ac_row("USA HOT - CLEAN delta", hot_clean_delta))
    tight_delta = {
        f: res["full_tight"].gain_db[f] - res["full_deep"].gain_db[f] for f in AC_TEST_FREQS_HZ
    }
    print(_fmt_ac_row("TIGHT - DEEP delta (g=1)", tight_delta))
    bright_delta = {
        f: res["full_bright_lowg"].gain_db[f] - res["full_norm_lowg"].gain_db[f]
        for f in AC_TEST_FREQS_HZ
    }
    print(_fmt_ac_row("BRIGHT - NORM delta (g=0.15)", bright_delta))
    for pot in ("treble", "bass", "mid"):
        delta = {
            f: res["pot_sweeps"][f"{pot}_max"].gain_db[f]
            - res["pot_sweeps"][f"{pot}_min"].gain_db[f]
            for f in AC_TEST_FREQS_HZ
        }
        print(_fmt_ac_row(f"{pot.upper()} max - min delta", delta))

    mc: MidCutNotchMetrics = res["mid_cut"]
    print(
        f"\n[PRE2 Mid-Cut EQ] Notch @ {mc.notch_freq_hz:.1f} Hz | "
        f"Active-Bypass={mc.notch_delta_vs_bypass_db:+.3f} dB | "
        f"Depth vs low passband={mc.notch_depth_vs_passband_db:.3f} dB"
    )
    sample_freqs = (80.0, 180.0, 667.0, 1000.0, 4000.0, 10000.0)
    print(_fmt_ac_row("Mid-Cut Active - Bypass", mc.delta_db, sample_freqs))

    print("\n[Cascaded Transient 1 kHz @ 48 kHz steady-state]")
    for (hot, amp), tr in res["transient"].items():
        mode = "HOT  " if hot else "CLEAN"
        h_str = ", ".join(f"H{k}={v:+.2f}dBc" for k, v in tr.harmonics_dbc.items())
        print(
            f"{mode} Vin={amp:5.2f}Vpk | Vout_rms={tr.out_rms_v:6.3f}V Vout_pk={tr.out_peak_v:7.3f}V "
            f"THD+N={tr.thd_n_percent:6.3f}% V1A_vgk_max={tr.v1a_max_vgk_v:+.3f}V "
            f"V1B_vgk_max={tr.v1b_max_vgk_v:+.3f}V | {h_str}"
        )

    dc_hot: PreampDcOperatingPoint = res["dc_hot"]
    brit_180 = res["voicing_ac"]["brit"].gain_db[180.0]
    usa_180 = res["voicing_ac"]["usa"].gain_db[180.0]
    ac_1k = res["voicing_ac"]["ac"].gain_db[1000.0]
    usa_1k = res["voicing_ac"]["usa"].gain_db[1000.0]
    ok = (
        abs(dc_hot.ic1a_out_v - 18.0) < 0.01
        and abs(dc_hot.ic1b_out_v) < 0.01
        and dc_hot.v1b_plate_v > 150.0
        and dc_hot.v1b_cathode_v > 0.5
        and brit_180 > usa_180 + 2.0
        and usa_1k > ac_1k + 0.5
        and hot_clean_delta[1000.0] > 12.0
        and tight_delta[180.0] < -5.5
        and bright_delta[4000.0] > 5.0
        and 400.0 <= mc.notch_freq_hz <= 750.0
        and mc.notch_delta_vs_bypass_db < -4.0
        and mc.notch_depth_vs_passband_db > 5.0
        and res["transient"][(True, 1.0)].thd_n_percent > res["transient"][(False, 1.0)].thd_n_percent
    )
    print(f"\n[{'PASS' if ok else 'FAIL'}] Wave 3 Full Preamp SPICE validation suite")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
