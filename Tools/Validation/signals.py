"""Deterministic audio test signal generators and WAV I/O helpers."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly


def _validate_signal_params(duration_s: float, sample_rate: int, amplitude: float) -> int:
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")
    if not np.isfinite(duration_s) or duration_s < 0.0:
        raise ValueError(f"duration_s must be finite and >= 0, got {duration_s}")
    if not np.isfinite(amplitude):
        raise ValueError(f"amplitude must be finite, got {amplitude}")
    return int(round(duration_s * sample_rate))


def sine(
    freq_hz: float,
    duration_s: float,
    sample_rate: int = 48000,
    amplitude: float = 1.0,
    phase_rad: float = 0.0,
) -> np.ndarray:
    """Generate a deterministic float64 sine wave."""
    if not np.isfinite(freq_hz) or freq_hz < 0.0:
        raise ValueError(f"freq_hz must be finite and >= 0, got {freq_hz}")
    if not np.isfinite(phase_rad):
        raise ValueError(f"phase_rad must be finite, got {phase_rad}")
    n = _validate_signal_params(duration_s, sample_rate, amplitude)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    return amplitude * np.sin(2.0 * np.pi * freq_hz * t + phase_rad)


def log_sweep(
    f_start_hz: float,
    f_end_hz: float,
    duration_s: float,
    sample_rate: int = 48000,
    amplitude: float = 1.0,
) -> np.ndarray:
    """Generate a deterministic exponential (logarithmic) sine sweep."""
    if not np.isfinite(f_start_hz) or f_start_hz <= 0.0:
        raise ValueError(f"f_start_hz must be positive, got {f_start_hz}")
    if not np.isfinite(f_end_hz) or f_end_hz <= 0.0:
        raise ValueError(f"f_end_hz must be positive, got {f_end_hz}")
    n = _validate_signal_params(duration_s, sample_rate, amplitude)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    if math.isclose(f_start_hz, f_end_hz, rel_tol=1e-12, abs_tol=1e-12):
        return sine(f_start_hz, duration_s, sample_rate=sample_rate, amplitude=amplitude)
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    total_t = float(n) / float(sample_rate)
    ratio_ln = math.log(f_end_hz / f_start_hz)
    phase = 2.0 * np.pi * f_start_hz * (total_t / ratio_ln) * np.expm1((t / total_t) * ratio_ln)
    return amplitude * np.sin(phase)


def multitone(
    freqs_hz: Sequence[float],
    duration_s: float,
    sample_rate: int = 48000,
    amplitude: float = 1.0,
    phases_rad: Sequence[float] | None = None,
) -> np.ndarray:
    """Generate an equal-weighted sum of sinusoids bounded by |y| <= |amplitude|."""
    freqs = [float(f) for f in freqs_hz]
    if not freqs:
        raise ValueError("freqs_hz must not be empty")
    if any(not np.isfinite(f) or f < 0.0 for f in freqs):
        raise ValueError("All frequencies must be finite and >= 0")
    if phases_rad is None:
        phases = [0.0] * len(freqs)
    else:
        phases = [float(p) for p in phases_rad]
        if len(phases) != len(freqs):
            raise ValueError("phases_rad must match length of freqs_hz")
        if any(not np.isfinite(p) for p in phases):
            raise ValueError("All phases must be finite")

    n = _validate_signal_params(duration_s, sample_rate, amplitude)
    if n == 0:
        return np.empty(0, dtype=np.float64)

    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    acc = np.zeros(n, dtype=np.float64)
    for freq, phase in zip(freqs, phases):
        acc += np.sin(2.0 * np.pi * freq * t + phase)
    return (amplitude / float(len(freqs))) * acc


def impulse(
    duration_s: float = 0.1,
    sample_rate: int = 48000,
    amplitude: float = 1.0,
    offset_samples: int = 0,
) -> np.ndarray:
    """Generate a single-sample unit/scaled Kronecker impulse."""
    n = _validate_signal_params(duration_s, sample_rate, amplitude)
    if offset_samples < 0 or offset_samples >= n:
        raise ValueError(f"offset_samples={offset_samples} out of range [0, {n})")
    out = np.zeros(n, dtype=np.float64)
    out[offset_samples] = amplitude
    return out


def synthetic_guitar_di(
    duration_s: float = 2.0,
    sample_rate: int = 48000,
    f0_hz: float = 110.0,
    amplitude: float = 0.5,
    seed: int = 0,
) -> np.ndarray:
    """Generate a deterministic plucked-string-like guitar DI test signal."""
    if not np.isfinite(f0_hz) or f0_hz <= 0.0:
        raise ValueError(f"f0_hz must be positive, got {f0_hz}")
    n = _validate_signal_params(duration_s, sample_rate, amplitude)
    if n == 0:
        return np.empty(0, dtype=np.float64)

    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    nyquist = 0.45 * float(sample_rate)
    sig = np.zeros(n, dtype=np.float64)

    # Harmonics decay faster with order to approximate string damping.
    max_harmonics = 12
    for k in range(1, max_harmonics + 1):
        fk = f0_hz * k
        if fk >= nyquist:
            break
        decay_rate = 1.4 + 0.65 * (k - 1)
        sig += (1.0 / float(k)) * np.exp(-decay_rate * t) * np.sin(2.0 * np.pi * fk * t)

    # Short deterministic pick transient burst.
    rng = np.random.default_rng(seed)
    pick_len = min(n, max(1, int(round(0.008 * sample_rate))))
    pick_env = np.exp(-np.arange(pick_len, dtype=np.float64) / max(1.0, 0.002 * sample_rate))
    sig[:pick_len] += 0.2 * rng.standard_normal(pick_len) * pick_env

    # Smooth 2 ms onset to avoid artificial step discontinuity at sample 0.
    attack_len = min(n, max(1, int(round(0.002 * sample_rate))))
    sig[:attack_len] *= np.linspace(0.0, 1.0, attack_len, dtype=np.float64)

    max_abs = float(np.max(np.abs(sig)))
    if max_abs > 0.0:
        sig *= abs(amplitude) / max_abs
    if amplitude < 0.0:
        sig = -sig
    return sig


def save_wav(
    path: str | Path,
    audio: np.ndarray,
    sample_rate: int = 48000,
    subtype: str = "float32",
) -> Path:
    """Save a 1D mono waveform to WAV (float32, pcm16, or pcm32)."""
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")
    arr = np.asarray(audio, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"audio must be 1D mono, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("audio contains non-finite values")

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if subtype == "float32":
        data = arr.astype(np.float32)
    elif subtype == "pcm16":
        clipped = np.clip(arr, -1.0, 1.0)
        data = np.round(clipped * 32767.0).astype(np.int16)
    elif subtype == "pcm32":
        clipped = np.clip(arr, -1.0, 1.0)
        data = np.round(clipped * 2147483647.0).astype(np.int32)
    else:
        raise ValueError(f"Unsupported WAV subtype {subtype!r}; expected 'float32', 'pcm16', or 'pcm32'")

    wavfile.write(str(out_path), int(sample_rate), data)
    return out_path


def load_di_wav(
    path: str | Path,
    target_sample_rate: int | None = None,
) -> tuple[np.ndarray, int]:
    """Load a WAV file as normalized mono float64 in [-1, 1] (for PCM) plus sample rate."""
    if target_sample_rate is not None and target_sample_rate <= 0:
        raise ValueError(f"target_sample_rate must be positive, got {target_sample_rate}")
    sr, data = wavfile.read(str(path))
    if data.dtype == np.int16:
        arr = data.astype(np.float64) / 32768.0
    elif data.dtype == np.int32:
        # SciPy left-aligns 24-bit PCM into int32, so 2**31 handles both 24-bit and 32-bit PCM.
        arr = data.astype(np.float64) / 2147483648.0
    elif data.dtype == np.uint8:
        arr = (data.astype(np.float64) - 128.0) / 128.0
    elif np.issubdtype(data.dtype, np.floating):
        arr = data.astype(np.float64)
    else:
        raise ValueError(f"Unsupported WAV sample dtype: {data.dtype}")

    if arr.ndim > 1:
        arr = np.mean(arr, axis=1)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{path}: WAV audio contains non-finite values")

    sr_int = int(sr)
    if target_sample_rate is not None and target_sample_rate != sr_int:
        g = math.gcd(target_sample_rate, sr_int)
        arr = resample_poly(arr, target_sample_rate // g, sr_int // g).astype(np.float64)
        sr_int = int(target_sample_rate)
    return arr, sr_int
