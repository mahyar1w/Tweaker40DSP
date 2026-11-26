"""Waveform, alignment, and spectral analysis metrics for offline DSP validation."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.signal import correlate, correlation_lags, windows


def _as_1d(x: Any, name: str = "x") -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{name} must be a non-empty 1D array, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")
    return arr


def _as_pair(pred: Any, target: Any) -> tuple[np.ndarray, np.ndarray]:
    p = _as_1d(pred, "pred")
    t = _as_1d(target, "target")
    if p.shape != t.shape:
        raise ValueError(f"Shape mismatch: pred={p.shape}, target={t.shape}")
    return p, t


def rms(x: Any) -> float:
    arr = _as_1d(x, "x")
    return float(np.sqrt(np.mean(arr * arr)))


def peak(x: Any) -> float:
    arr = _as_1d(x, "x")
    return float(np.max(np.abs(arr)))


def dc_offset(x: Any) -> float:
    arr = _as_1d(x, "x")
    return float(np.mean(arr))


def rmse(pred: Any, target: Any) -> float:
    p, t = _as_pair(pred, target)
    diff = p - t
    return float(np.sqrt(np.mean(diff * diff)))


def max_abs_err(pred: Any, target: Any) -> float:
    p, t = _as_pair(pred, target)
    return float(np.max(np.abs(p - t)))


def esr(pred: Any, target: Any, eps: float = 1e-24) -> float:
    """Error-to-Signal Ratio: mean((pred - target)^2) / (mean(target^2) + eps)."""
    p, t = _as_pair(pred, target)
    diff = p - t
    return float(np.mean(diff * diff) / (np.mean(t * t) + eps))


def match_gain(
    pred: Any,
    target: Any,
    *,
    method: str = "lstsq",
    remove_dc: bool = False,
) -> tuple[np.ndarray, float]:
    """Scale pred to match target amplitude via least-squares ('lstsq') or RMS ratio ('rms')."""
    p, t = _as_pair(pred, target)
    p_work = p - np.mean(p) if remove_dc else p
    t_work = t - np.mean(t) if remove_dc else t

    if method == "lstsq":
        denom = float(np.dot(p_work, p_work))
        if denom <= 1e-30:
            return p.copy(), 1.0
        gain = float(np.dot(p_work, t_work) / denom)
    elif method == "rms":
        p_rms = float(np.sqrt(np.mean(p_work * p_work)))
        t_rms = float(np.sqrt(np.mean(t_work * t_work)))
        if p_rms <= 1e-15:
            return p.copy(), 1.0
        gain = t_rms / p_rms
    else:
        raise ValueError(f"Unsupported gain matching method {method!r}; expected 'lstsq' or 'rms'")
    return p * gain, float(gain)


def estimate_lag_samples(
    pred: Any,
    target: Any,
    max_lag: int | None = None,
) -> int:
    """Estimate integer lag k such that pred[n + k] aligns with target[n]."""
    p = _as_1d(pred, "pred")
    t = _as_1d(target, "target")
    if max_lag is not None and max_lag < 0:
        raise ValueError(f"max_lag must be >= 0, got {max_lag}")

    # Subtract DC so quiescent bias in neural references does not pull correlation peak to lag 0.
    p_ac = p - np.mean(p)
    t_ac = t - np.mean(t)
    if float(np.dot(p_ac, p_ac)) <= 1e-30 or float(np.dot(t_ac, t_ac)) <= 1e-30:
        return 0

    corr = correlate(p_ac, t_ac, mode="full", method="fft")
    lags = correlation_lags(p_ac.size, t_ac.size, mode="full")
    if max_lag is not None:
        mask = np.abs(lags) <= max_lag
        if not np.any(mask):
            return 0
        corr = corr[mask]
        lags = lags[mask]
    return int(lags[int(np.argmax(corr))])


def align_signals(
    pred: Any,
    target: Any,
    max_lag: int | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Cross-correlate and crop pred and target to their overlapping aligned slices."""
    p = _as_1d(pred, "pred")
    t = _as_1d(target, "target")
    lag = estimate_lag_samples(p, t, max_lag=max_lag)

    t_start = max(0, -lag)
    t_end = min(t.size, p.size - lag)
    if t_end <= t_start:
        raise ValueError(f"No overlapping samples for lag={lag} (len(pred)={p.size}, len(target)={t.size})")

    p_aligned = p[t_start + lag : t_end + lag].copy()
    t_aligned = t[t_start:t_end].copy()
    return p_aligned, t_aligned, lag


def spectral_magnitude_db(
    x: Any,
    sample_rate: int = 48000,
    *,
    window: str = "hann",
    n_fft: int | None = None,
    floor_db: float = -160.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute single-sided coherent-gain-normalized FFT magnitude spectrum in dBFS."""
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")
    arr = _as_1d(x, "x")
    fft_len = arr.size if n_fft is None else int(n_fft)
    if fft_len <= 0:
        raise ValueError(f"n_fft must be positive, got {fft_len}")

    seg = arr[:fft_len] if arr.size >= fft_len else arr
    if window == "hann":
        win = windows.hann(seg.size, sym=False)
    elif window == "blackmanharris":
        win = windows.blackmanharris(seg.size, sym=False)
    elif window == "rect":
        win = np.ones(seg.size, dtype=np.float64)
    else:
        raise ValueError(f"Unsupported window {window!r}")

    win_sum = float(np.sum(win))
    spec = np.fft.rfft(seg * win, n=fft_len)
    mag = np.abs(spec) / win_sum
    if fft_len > 2:
        end_idx = -1 if fft_len % 2 == 0 else None
        mag[1:end_idx] *= 2.0

    floor_lin = 10.0 ** (floor_db / 20.0)
    mag_db = 20.0 * np.log10(np.maximum(mag, floor_lin))
    freqs = np.fft.rfftfreq(fft_len, d=1.0 / float(sample_rate))
    return freqs, mag_db


def thd_n(
    x: Any,
    sample_rate: int = 48000,
    fundamental_hz: float | None = None,
    bandwidth_bins: int = 4,
) -> float:
    """Compute dimensionless THD+N ratio using an AC-coupled Blackman-Harris spectrum."""
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")
    if bandwidth_bins < 1:
        raise ValueError(f"bandwidth_bins must be >= 1, got {bandwidth_bins}")
    arr = _as_1d(x, "x")
    win = windows.blackmanharris(arr.size, sym=False)
    # Window-weighted mean suppresses edge-induced DC bias on non-integer cycles.
    x_ac = arr - float(np.sum(arr * win) / np.sum(win))
    power = np.abs(np.fft.rfft(x_ac * win)) ** 2
    power[0] = 0.0
    total_ac = float(np.sum(power))
    if total_ac <= 1e-30:
        raise ValueError("Signal has zero AC energy for THD+N measurement")

    if fundamental_hz is None:
        k0 = int(np.argmax(power[1:])) + 1
    else:
        if not np.isfinite(fundamental_hz) or fundamental_hz <= 0.0:
            raise ValueError(f"fundamental_hz must be positive, got {fundamental_hz}")
        k0 = int(round(fundamental_hz * float(x_ac.size) / float(sample_rate)))
        if k0 < 1 or k0 >= power.size:
            raise ValueError(f"fundamental_hz={fundamental_hz} out of FFT bin range")

    lo = max(1, k0 - bandwidth_bins)
    hi = min(power.size, k0 + bandwidth_bins + 1)
    fund_power = float(np.sum(power[lo:hi]))
    dist_noise_power = max(0.0, total_ac - fund_power)
    return float(np.sqrt(dist_noise_power / total_ac))


def compare_waveforms(
    pred: Any,
    target: Any,
    *,
    align: bool = True,
    gain_match: bool = True,
    max_lag: int | None = None,
    remove_dc: bool = False,
) -> dict[str, float]:
    """Compare pred against target with optional lag alignment, DC removal, and gain matching."""
    if align:
        p, t, lag = align_signals(pred, target, max_lag=max_lag)
    else:
        p, t = _as_pair(pred, target)
        lag = 0

    pred_dc = dc_offset(p)
    target_dc = dc_offset(t)
    if remove_dc:
        p = p - pred_dc
        t = t - target_dc

    raw_esr = esr(p, t)
    raw_rmse = rmse(p, t)
    raw_max = max_abs_err(p, t)

    if gain_match:
        p_matched, gain = match_gain(p, t, method="lstsq", remove_dc=False)
    else:
        p_matched, gain = p, 1.0

    return {
        "num_samples": float(t.size),
        "lag_samples": float(lag),
        "gain": float(gain),
        "esr": esr(p_matched, t),
        "rmse": rmse(p_matched, t),
        "max_abs_err": max_abs_err(p_matched, t),
        "raw_esr": raw_esr,
        "raw_rmse": raw_rmse,
        "raw_max_abs_err": raw_max,
        "pred_rms": rms(p),
        "target_rms": rms(t),
        "pred_peak": peak(p),
        "target_peak": peak(t),
        "pred_dc": pred_dc,
        "target_dc": target_dc,
    }
