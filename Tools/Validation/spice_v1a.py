"""Offline ngspice validation suite for the Tweaker 40 V1A 12AX7 input stage."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import Any, Sequence

import numpy as np

from Tools.Validation.metrics import dc_offset, peak, rms, spectral_magnitude_db, thd_n


DEFAULT_NGSPICE_BIN = "ngspice"
B_PLUS_MAIN_VOLTS = 325.0
AC_TEST_FREQS_HZ: tuple[float, ...] = (80.0, 180.0, 1000.0, 4000.0, 10000.0)

# Smooth Koren 12AX7 behavioral subcircuit matching Source/Circuit/Devices/Triode12AX7.h.
TRIODE_12AX7_KOREN_SUBCKT = """.subckt TRIODE_12AX7_KOREN P G K params: MU=100 EX=1.4 KG1=1060 KP=600 KVB=300 RGI=2000 VGK0=0.2 GMIN=1e-12
Bp P K I = (2.0/KG1) * pow(0.5 * ((V(P,K)/KP)*((KP*(1.0/MU + V(G,K)/sqrt(KVB + V(P,K)*V(P,K)))) > 40 ? (KP*(1.0/MU + V(G,K)/sqrt(KVB + V(P,K)*V(P,K)))) : log(1.0 + exp(max(-60.0, min(40.0, KP*(1.0/MU + V(G,K)/sqrt(KVB + V(P,K)*V(P,K)))))))) + sqrt(pow((V(P,K)/KP)*((KP*(1.0/MU + V(G,K)/sqrt(KVB + V(P,K)*V(P,K)))) > 40 ? (KP*(1.0/MU + V(G,K)/sqrt(KVB + V(P,K)*V(P,K)))) : log(1.0 + exp(max(-60.0, min(40.0, KP*(1.0/MU + V(G,K)/sqrt(KVB + V(P,K)*V(P,K)))))))), 2) + 1e-14)), EX) + GMIN * V(P,K)
Bg G K I = (1.0/RGI) * pow(0.5 * ((V(G,K)-VGK0) + sqrt((V(G,K)-VGK0)*(V(G,K)-VGK0) + 1e-12)), 1.5) + GMIN * V(G,K)
.ends TRIODE_12AX7_KOREN"""


@dataclass(frozen=True)
class V1ASwitchConfig:
    """Front-panel / relay configuration for the V1A stage simulation."""

    hot: bool = True
    tight: bool = False
    bright: bool = False
    gain_pot: float = 1.0
    include_passive_network: bool = True
    bplus_main_v: float = B_PLUS_MAIN_VOLTS

    def __post_init__(self) -> None:
        if not np.isfinite(self.gain_pot) or not (0.0 <= self.gain_pot <= 1.0):
            raise ValueError(f"gain_pot must be in [0.0, 1.0], got {self.gain_pot!r}")
        if not np.isfinite(self.bplus_main_v) or self.bplus_main_v <= 0.0:
            raise ValueError(f"bplus_main_v must be positive, got {self.bplus_main_v!r}")


@dataclass(frozen=True)
class DcOperatingPoint:
    """Quiescent DC node voltages and plate current for V1A."""

    bplus_main_v: float
    bplus_v1_v: float
    plate_v: float
    cathode_v: float
    grid_v: float
    out_v: float
    plate_current_ma: float


@dataclass(frozen=True)
class AcFrequencyResponse:
    """Small-signal AC gain (dB) and phase (rad) at requested frequencies."""

    freqs_hz: tuple[float, ...]
    gain_db: dict[float, float]
    phase_rad: dict[float, float]


@dataclass(frozen=True)
class C7AnomalyResult:
    """Comparison of J1 input response with C7=0.1uF populated vs omitted."""

    source_impedance_ohms: float
    freqs_hz: tuple[float, ...]
    populated_db: dict[float, float]
    omitted_db: dict[float, float]
    delta_db: dict[float, float]


@dataclass(frozen=True)
class TransientMetrics:
    """Uniformly resampled transient waveforms, THD+N, and harmonic spectrum."""

    drive_peak_v: float
    freq_hz: float
    sample_rate: int
    hot: bool
    time_s: np.ndarray
    input_v: np.ndarray
    output_v: np.ndarray
    grid_v: np.ndarray
    cathode_v: np.ndarray
    plate_v: np.ndarray
    out_rms_v: float
    out_peak_v: float
    out_dc_v: float
    thd_n_ratio: float
    thd_n_percent: float
    fundamental_dbv: float
    harmonics_dbc: dict[int, float]
    max_vgk_v: float
    min_vgk_v: float


def build_v1a_netlist(
    config: V1ASwitchConfig,
    source_line: str,
    control_block: str,
    title: str = "Tweaker40 V1A Stage",
) -> str:
    """Build an ngspice netlist from immutable TWEAKER40-PRE values and switch states."""
    r_r24 = "1e12" if config.hot else "150k"
    r_rl3_k = "1m" if config.hot else "56k"

    passive_lines = ""
    if config.include_passive_network:
        # RL5 functional_bridged routes IN_BUF_OUT -> CH1_IN (R23/R1/R17 = 4.7M each).
        r_sw5 = "1e12" if config.tight else "1m"
        r_sw4 = "1m" if config.bright else "1e12"
        r_vr2_up = max(1e-3, (1.0 - config.gain_pot) * 1.0e6)
        r_vr2_dn = max(1e-3, config.gain_pot * 1.0e6)
        passive_lines = f"""R23 in_buf_out 0 4.7Meg
R1 in_buf_out 0 4.7Meg
R17 in_buf_out 0 4.7Meg
C2 in_buf_out tight_mid 1n
C9 tight_mid tight_out 470p
Rsw5 tight_mid tight_out {r_sw5}
R12 tight_out bright_in 220k
R11 bright_in bright_sw 10Meg
Rsw4 bright_in bright_sw {r_sw4}
C12 bright_sw gain_out 150p
Rvr2_up bright_in gain_out {r_vr2_up:.6g}
Rvr2_dn gain_out 0 {r_vr2_dn:.6g}
"""

    return f"""{title}
{TRIODE_12AX7_KOREN_SUBCKT}
Vbplus bplus_main 0 DC {config.bplus_main_v:.6g}
R43 bplus_main bplus_v1 4.7k
C44 bplus_v1 0 10u
R45 bplus_v1 plate 100k
C47 bplus_v1 plate 470p
X1 plate grid cathode TRIODE_12AX7_KOREN
R38 cathode 0 2.7k
C30 cathode cbyp 0.68u
R18 cbyp 0 {r_rl3_k}
R21 gain_out 0 4.7Meg
R25 gain_out grid_mid 10k
R24 grid_mid 0 {r_r24}
R31 grid_mid grid 10k
C45 plate out 0.022u
R33 out 0 470k
{passive_lines}{source_line}
.control
{control_block}
.endc
.end
"""


def resolve_ngspice(ngspice_bin: str = DEFAULT_NGSPICE_BIN) -> str:
    """Resolve an ngspice executable path or PATH command name."""
    if "/" not in ngspice_bin and "\\" not in ngspice_bin:
        found = shutil.which(ngspice_bin)
        if found:
            return found
    elif Path(ngspice_bin).is_file():
        return str(Path(ngspice_bin))
    raise FileNotFoundError(f"ngspice executable not found at {ngspice_bin}")


def run_ngspice(
    netlist: str,
    *,
    ngspice_bin: str = DEFAULT_NGSPICE_BIN,
    work_dir: Path | None = None,
) -> str:
    """Execute ngspice -b on netlist in a directory, returning stdout."""
    exe = resolve_ngspice(ngspice_bin)

    def _exec(d: Path) -> str:
        cir_path = d / "circuit.cir"
        cir_path.write_text(netlist, encoding="utf-8")
        proc = subprocess.run(
            [exe, "-b", str(cir_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"ngspice exited with {proc.returncode}:\n{proc.stderr}\n{proc.stdout}"
            )
        return proc.stdout

    if work_dir is not None:
        return _exec(work_dir)
    with tempfile.TemporaryDirectory(prefix="tweaker40_v1a_") as tmp:
        return _exec(Path(tmp))


def _parse_scalar(stdout: str, name: str) -> float:
    pattern = rf"^\s*{re.escape(name)}\s*=\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)"
    matches = re.findall(pattern, stdout, flags=re.MULTILINE)
    if not matches:
        raise RuntimeError(f"Failed to parse {name!r} from ngspice output:\n{stdout}")
    return float(matches[-1])


def _parse_series(stdout: str, name: str, expected_len: int) -> list[float]:
    pattern = rf"^\s*{re.escape(name)}\s*=\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)"
    matches = re.findall(pattern, stdout, flags=re.MULTILINE)
    if len(matches) != expected_len:
        raise RuntimeError(
            f"Expected {expected_len} entries for {name!r}, got {len(matches)}:\n{stdout}"
        )
    return [float(m) for m in matches]


def measure_dc_operating_point(
    config: V1ASwitchConfig | None = None,
    *,
    ngspice_bin: str = DEFAULT_NGSPICE_BIN,
) -> DcOperatingPoint:
    """Compute V1A quiescent DC operating point using ngspice .op."""
    cfg = config or V1ASwitchConfig(hot=True, include_passive_network=False)
    drive_node = "in_buf_out" if cfg.include_passive_network else "gain_out"
    src = f"Vin {drive_node} 0 DC 0"
    ctrl = "op\nprint v(bplus_main) v(bplus_v1) v(plate) v(cathode) v(grid) v(out)"
    stdout = run_ngspice(
        build_v1a_netlist(cfg, src, ctrl, "Tweaker40 V1A DC Operating Point"),
        ngspice_bin=ngspice_bin,
    )
    bplus_main_v = _parse_scalar(stdout, "v(bplus_main)")
    bplus_v1_v = _parse_scalar(stdout, "v(bplus_v1)")
    plate_v = _parse_scalar(stdout, "v(plate)")
    cathode_v = _parse_scalar(stdout, "v(cathode)")
    grid_v = _parse_scalar(stdout, "v(grid)")
    out_v = _parse_scalar(stdout, "v(out)")
    ip_ma = (bplus_v1_v - plate_v) / 100.0  # R45 = 100 kOhm
    return DcOperatingPoint(
        bplus_main_v=bplus_main_v,
        bplus_v1_v=bplus_v1_v,
        plate_v=plate_v,
        cathode_v=cathode_v,
        grid_v=grid_v,
        out_v=out_v,
        plate_current_ma=ip_ma,
    )


def measure_ac_response(
    config: V1ASwitchConfig | None = None,
    freqs_hz: Sequence[float] = AC_TEST_FREQS_HZ,
    *,
    ngspice_bin: str = DEFAULT_NGSPICE_BIN,
) -> AcFrequencyResponse:
    """Compute small-signal AC gain (dB) and phase (rad) at exact target frequencies."""
    cfg = config or V1ASwitchConfig()
    freq_tuple = tuple(float(f) for f in freqs_hz)
    if not freq_tuple or any(not np.isfinite(f) or f <= 0.0 for f in freq_tuple):
        raise ValueError(f"freqs_hz must contain positive finite frequencies, got {freqs_hz!r}")

    drive_node = "in_buf_out" if cfg.include_passive_network else "gain_out"
    src = f"Vin {drive_node} 0 DC 0 AC 1"
    freq_list = " ".join(f"{f:.12g}" for f in freq_tuple)
    ctrl = f"""foreach freq {freq_list}
  ac lin 1 $freq $freq
  print vdb(out) vp(out)
end"""
    stdout = run_ngspice(
        build_v1a_netlist(cfg, src, ctrl, "Tweaker40 V1A AC Sweep"),
        ngspice_bin=ngspice_bin,
    )
    gains = _parse_series(stdout, "vdb(out)", len(freq_tuple))
    phases = _parse_series(stdout, "vp(out)", len(freq_tuple))
    return AcFrequencyResponse(
        freqs_hz=freq_tuple,
        gain_db=dict(zip(freq_tuple, gains)),
        phase_rad=dict(zip(freq_tuple, phases)),
    )


def measure_c7_anomaly(
    source_impedance_ohms: float = 50_000.0,
    freqs_hz: Sequence[float] = AC_TEST_FREQS_HZ,
    *,
    ngspice_bin: str = DEFAULT_NGSPICE_BIN,
) -> C7AnomalyResult:
    """Evaluate J1 input transfer to Q2_GATE_IN with C7=0.1uF populated vs omitted."""
    if not np.isfinite(source_impedance_ohms) or source_impedance_ohms <= 0.0:
        raise ValueError(f"source_impedance_ohms must be positive, got {source_impedance_ohms!r}")
    freq_tuple = tuple(float(f) for f in freqs_hz)
    if not freq_tuple or any(not np.isfinite(f) or f <= 0.0 for f in freq_tuple):
        raise ValueError(f"freqs_hz must contain positive finite frequencies, got {freqs_hz!r}")

    freq_list = " ".join(f"{f:.12g}" for f in freq_tuple)
    results: dict[bool, dict[float, float]] = {}
    for populated in (True, False):
        c7_line = "C7 in_jack_tip 0 0.1u" if populated else "* C7 omitted (NP)"
        netlist = f"""Tweaker40 J1 C7 Schematic Anomaly Check
Vin pickup 0 DC 0 AC 1
Rsrc pickup in_jack_tip {source_impedance_ohms:.6g}
R4 in_jack_tip 0 4.7Meg
{c7_line}
C15 in_jack_tip q2_gate_in 0.1u
R19 q2_gate_in 0 1Meg
R22 q2_gate_in q2_gate 10k
.control
foreach freq {freq_list}
  ac lin 1 $freq $freq
  print vdb(q2_gate_in)
end
.endc
.end
"""
        stdout = run_ngspice(netlist, ngspice_bin=ngspice_bin)
        vals = _parse_series(stdout, "vdb(q2_gate_in)", len(freq_tuple))
        results[populated] = dict(zip(freq_tuple, vals))

    delta = {f: results[True][f] - results[False][f] for f in freq_tuple}
    return C7AnomalyResult(
        source_impedance_ohms=float(source_impedance_ohms),
        freqs_hz=freq_tuple,
        populated_db=results[True],
        omitted_db=results[False],
        delta_db=delta,
    )


def measure_transient_harmonics(
    drive_peak_v: float = 2.5,
    *,
    freq_hz: float = 1000.0,
    hot: bool = True,
    include_passive_network: bool = False,
    sample_rate: int = 48000,
    settle_s: float = 0.05,
    measure_s: float = 0.05,
    max_step_s: float = 5e-6,
    ngspice_bin: str = DEFAULT_NGSPICE_BIN,
) -> TransientMetrics:
    """Run ngspice transient sine excitation on V1A and extract THD+N and harmonics."""
    if not np.isfinite(drive_peak_v) or drive_peak_v <= 0.0:
        raise ValueError(f"drive_peak_v must be positive, got {drive_peak_v!r}")
    if not np.isfinite(freq_hz) or freq_hz <= 0.0:
        raise ValueError(f"freq_hz must be positive, got {freq_hz!r}")
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")
    if settle_s < 0.0 or measure_s <= 0.0 or max_step_s <= 0.0:
        raise ValueError("Transient durations and max_step_s must be valid positive durations")

    cfg = V1ASwitchConfig(hot=hot, include_passive_network=include_passive_network)
    drive_node = "in_buf_out" if cfg.include_passive_network else "gain_out"
    total_s = settle_s + measure_s
    src = f"Vin {drive_node} 0 SIN(0 {drive_peak_v:.6g} {freq_hz:.6g})"

    with tempfile.TemporaryDirectory(prefix="tweaker40_v1a_tran_") as tmp:
        tmp_dir = Path(tmp)
        dat_path = tmp_dir / "tran.dat"
        ctrl = f"""set wr_singlescale
tran {max_step_s:.6g} {total_s:.6g} 0 {max_step_s:.6g}
wrdata {dat_path} v({drive_node}) v(out) v(plate) v(grid) v(cathode)"""
        run_ngspice(
            build_v1a_netlist(cfg, src, ctrl, "Tweaker40 V1A Transient"),
            ngspice_bin=ngspice_bin,
            work_dir=tmp_dir,
        )
        raw = np.loadtxt(dat_path, dtype=np.float64)

    if raw.ndim != 2 or raw.shape[1] != 6 or raw.shape[0] < 16:
        raise RuntimeError(f"Unexpected ngspice wrdata shape {raw.shape}")

    t_sp = raw[:, 0]
    n_start = int(round(settle_s * sample_rate))
    n_meas = int(round(measure_s * sample_rate))
    t_u = (np.arange(n_start, n_start + n_meas, dtype=np.float64)) / float(sample_rate)

    v_in = np.interp(t_u, t_sp, raw[:, 1])
    v_out = np.interp(t_u, t_sp, raw[:, 2])
    v_plate = np.interp(t_u, t_sp, raw[:, 3])
    v_grid = np.interp(t_u, t_sp, raw[:, 4])
    v_cathode = np.interp(t_u, t_sp, raw[:, 5])
    vgk = v_grid - v_cathode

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

    return TransientMetrics(
        drive_peak_v=float(drive_peak_v),
        freq_hz=float(freq_hz),
        sample_rate=sample_rate,
        hot=hot,
        time_s=t_u - settle_s,
        input_v=v_in,
        output_v=v_out,
        grid_v=v_grid,
        cathode_v=v_cathode,
        plate_v=v_plate,
        out_rms_v=rms(v_out),
        out_peak_v=peak(v_out),
        out_dc_v=dc_offset(v_out),
        thd_n_ratio=thdn,
        thd_n_percent=thdn * 100.0,
        fundamental_dbv=h1_dbv,
        harmonics_dbc=harmonics_dbc,
        max_vgk_v=float(np.max(vgk)),
        min_vgk_v=float(np.min(vgk)),
    )


def run_validation_suite(*, ngspice_bin: str = DEFAULT_NGSPICE_BIN) -> dict[str, Any]:
    """Run all Wave 2 V1A SPICE checks (DC, AC switch matrix, C7 anomaly, transient)."""
    dc_hot = measure_dc_operating_point(
        V1ASwitchConfig(hot=True, include_passive_network=False), ngspice_bin=ngspice_bin
    )
    dc_clean = measure_dc_operating_point(
        V1ASwitchConfig(hot=False, include_passive_network=False), ngspice_bin=ngspice_bin
    )

    core_hot = measure_ac_response(
        V1ASwitchConfig(hot=True, include_passive_network=False), ngspice_bin=ngspice_bin
    )
    core_clean = measure_ac_response(
        V1ASwitchConfig(hot=False, include_passive_network=False), ngspice_bin=ngspice_bin
    )

    full_hot_deep_norm = measure_ac_response(
        V1ASwitchConfig(hot=True, tight=False, bright=False, gain_pot=1.0), ngspice_bin=ngspice_bin
    )
    full_clean_deep_norm = measure_ac_response(
        V1ASwitchConfig(hot=False, tight=False, bright=False, gain_pot=1.0), ngspice_bin=ngspice_bin
    )
    full_hot_tight_norm = measure_ac_response(
        V1ASwitchConfig(hot=True, tight=True, bright=False, gain_pot=1.0), ngspice_bin=ngspice_bin
    )
    bright_curves = {
        gf: {
            "normal": measure_ac_response(
                V1ASwitchConfig(hot=True, tight=False, bright=False, gain_pot=gf),
                ngspice_bin=ngspice_bin,
            ),
            "bright": measure_ac_response(
                V1ASwitchConfig(hot=True, tight=False, bright=True, gain_pot=gf),
                ngspice_bin=ngspice_bin,
            ),
        }
        for gf in (0.05, 0.15, 0.25, 0.5, 1.0)
    }

    c7 = measure_c7_anomaly(source_impedance_ohms=50_000.0, ngspice_bin=ngspice_bin)

    transient = {
        (hot, amp): measure_transient_harmonics(
            amp, freq_hz=1000.0, hot=hot, include_passive_network=False, ngspice_bin=ngspice_bin
        )
        for hot in (True, False)
        for amp in (0.1, 1.0, 2.5)
    }

    return {
        "dc_hot": dc_hot,
        "dc_clean": dc_clean,
        "core_hot": core_hot,
        "core_clean": core_clean,
        "full_hot_deep_norm": full_hot_deep_norm,
        "full_clean_deep_norm": full_clean_deep_norm,
        "full_hot_tight_norm": full_hot_tight_norm,
        "bright_curves": bright_curves,
        "c7_anomaly": c7,
        "transient": transient,
    }


def _fmt_ac_row(label: str, gains: dict[float, float]) -> str:
    cols = " | ".join(f"{gains[f]:+7.3f}" for f in AC_TEST_FREQS_HZ)
    return f"{label:<32s} | {cols}"


def main() -> int:
    res = run_validation_suite()
    dc_hot: DcOperatingPoint = res["dc_hot"]
    dc_clean: DcOperatingPoint = res["dc_clean"]
    print(
        f"[DC] HOT  : B+_V1={dc_hot.bplus_v1_v:.4f} V, Vp={dc_hot.plate_v:.4f} V, "
        f"Vk={dc_hot.cathode_v:.4f} V, Vg={dc_hot.grid_v:.3e} V, Ip={dc_hot.plate_current_ma:.4f} mA"
    )
    print(
        f"[DC] CLEAN: B+_V1={dc_clean.bplus_v1_v:.4f} V, Vp={dc_clean.plate_v:.4f} V, "
        f"Vk={dc_clean.cathode_v:.4f} V, Vg={dc_clean.grid_v:.3e} V, Ip={dc_clean.plate_current_ma:.4f} mA"
    )

    print("\n[AC Gain dB @ 80, 180, 1k, 4k, 10k Hz]")
    print(_fmt_ac_row("Core V1A HOT", res["core_hot"].gain_db))
    print(_fmt_ac_row("Core V1A CLEAN", res["core_clean"].gain_db))
    core_diff = {f: res["core_hot"].gain_db[f] - res["core_clean"].gain_db[f] for f in AC_TEST_FREQS_HZ}
    print(_fmt_ac_row("Core HOT - CLEAN delta", core_diff))

    print(_fmt_ac_row("CH1+V1A HOT+DEEP+NORM (g=1)", res["full_hot_deep_norm"].gain_db))
    print(_fmt_ac_row("CH1+V1A HOT+TIGHT+NORM (g=1)", res["full_hot_tight_norm"].gain_db))
    tight_diff = {
        f: res["full_hot_tight_norm"].gain_db[f] - res["full_hot_deep_norm"].gain_db[f]
        for f in AC_TEST_FREQS_HZ
    }
    print(_fmt_ac_row("TIGHT - DEEP delta (g=1)", tight_diff))
    print(_fmt_ac_row("CH1+V1A CLEAN+DEEP+NORM (g=1)", res["full_clean_deep_norm"].gain_db))

    for gf, pair in res["bright_curves"].items():
        b_diff = {
            f: pair["bright"].gain_db[f] - pair["normal"].gain_db[f] for f in AC_TEST_FREQS_HZ
        }
        print(_fmt_ac_row(f"BRIGHT - NORM (gain={gf:.2f})", b_diff))

    c7: C7AnomalyResult = res["c7_anomaly"]
    print("\n[C7 = 0.1uF Anomaly @ 50 kOhm pickup source]")
    print(_fmt_ac_row("J1->Q2_GATE_IN C7=0.1uF", c7.populated_db))
    print(_fmt_ac_row("J1->Q2_GATE_IN C7 omitted", c7.omitted_db))
    print(_fmt_ac_row("C7 loss (pop - omitted)", c7.delta_db))

    print("\n[Transient 1 kHz @ 48 kHz steady-state]")
    for (hot, amp), tr in res["transient"].items():
        mode = "HOT  " if hot else "CLEAN"
        h_str = ", ".join(f"H{k}={v:+.2f}dBc" for k, v in tr.harmonics_dbc.items())
        print(
            f"{mode} Vin={amp:4.1f}Vpk | Vout_rms={tr.out_rms_v:6.3f}V Vout_pk={tr.out_peak_v:7.3f}V "
            f"THD+N={tr.thd_n_percent:6.3f}% Vgk_max={tr.max_vgk_v:+.3f}V | {h_str}"
        )
    bright_4k_025 = (
        res["bright_curves"][0.25]["bright"].gain_db[4000.0]
        - res["bright_curves"][0.25]["normal"].gain_db[4000.0]
    )
    ok = (
        abs(dc_hot.plate_v - 245.5286) < 0.05
        and abs(dc_hot.cathode_v - 2.0494) < 0.005
        and abs(dc_hot.bplus_v1_v - 321.4325) < 0.05
        and 8.0 < core_diff[1000.0] < 10.5
        and -7.5 < tight_diff[180.0] < -5.5
        and bright_4k_025 > 4.5
        and c7.delta_db[1000.0] < -20.0
        and res["transient"][(True, 2.5)].thd_n_percent > res["transient"][(False, 2.5)].thd_n_percent
    )
    print(f"\n[{'PASS' if ok else 'FAIL'}] Wave 2 V1A SPICE validation suite")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
