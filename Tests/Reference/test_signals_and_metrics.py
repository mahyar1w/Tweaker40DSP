"""Tests for deterministic signal generators, WAV I/O, and analysis metrics."""

from __future__ import annotations

import math
from pathlib import Path
import struct
import wave

import numpy as np
import pytest

from Tools.Validation.metrics import (
    align_signals,
    compare_waveforms,
    dc_offset,
    esr,
    estimate_lag_samples,
    match_gain,
    max_abs_err,
    peak,
    rms,
    rmse,
    spectral_magnitude_db,
    thd_n,
)
from Tools.Validation.signals import (
    impulse,
    load_di_wav,
    log_sweep,
    multitone,
    save_wav,
    sine,
    synthetic_guitar_di,
)


def test_sine_properties_and_determinism() -> None:
    sr = 48000
    s1 = sine(1000.0, 0.5, sample_rate=sr, amplitude=0.8)
    s2 = sine(1000.0, 0.5, sample_rate=sr, amplitude=0.8)
    assert s1.shape == (24000,)
    assert np.array_equal(s1, s2)
    assert peak(s1) == pytest.approx(0.8, abs=1e-12)
    assert rms(s1) == pytest.approx(0.8 / math.sqrt(2.0), abs=1e-4)
    assert dc_offset(s1) == pytest.approx(0.0, abs=1e-12)
    assert sine(100.0, 0.0).size == 0

    with pytest.raises(ValueError):
        sine(-10.0, 0.1)


def test_log_sweep_bounds_and_spectral_span() -> None:
    sr = 48000
    sw = log_sweep(100.0, 8000.0, 1.0, sample_rate=sr, amplitude=0.75)
    assert sw.shape == (sr,)
    assert peak(sw) <= 0.75 + 1e-12
    assert peak(sw) > 0.74
    freqs, mag_db = spectral_magnitude_db(sw, sample_rate=sr, window="rect")
    in_band = mag_db[(freqs >= 200.0) & (freqs <= 4000.0)]
    out_band = mag_db[freqs >= 14000.0]
    assert np.median(in_band) > np.median(out_band) + 25.0

    # Degenerate equal-endpoint sweep reduces cleanly to sine.
    flat = log_sweep(500.0, 500.0, 0.05, sample_rate=sr, amplitude=0.5)
    assert np.allclose(flat, sine(500.0, 0.05, sample_rate=sr, amplitude=0.5))


def test_multitone_and_impulse() -> None:
    sr = 48000
    single = multitone([1000.0], 0.1, sample_rate=sr, amplitude=0.6)
    assert np.allclose(single, sine(1000.0, 0.1, sample_rate=sr, amplitude=0.6))

    mt = multitone([250.0, 1000.0, 3500.0], 0.5, sample_rate=sr, amplitude=0.9)
    assert peak(mt) <= 0.9 + 1e-12
    freqs, mag_db = spectral_magnitude_db(mt, sample_rate=sr, window="hann")
    for target_f in (250.0, 1000.0, 3500.0):
        idx = int(np.argmin(np.abs(freqs - target_f)))
        assert mag_db[idx] > -22.0

    imp = impulse(duration_s=0.05, sample_rate=sr, amplitude=0.5, offset_samples=12)
    assert imp.shape == (2400,)
    assert imp[12] == 0.5
    assert np.sum(np.abs(imp)) == 0.5

    with pytest.raises(ValueError):
        impulse(duration_s=0.01, sample_rate=sr, offset_samples=1000)


def test_synthetic_guitar_di_envelope_and_determinism() -> None:
    di1 = synthetic_guitar_di(duration_s=1.5, sample_rate=48000, f0_hz=110.0, amplitude=0.4, seed=7)
    di2 = synthetic_guitar_di(duration_s=1.5, sample_rate=48000, f0_hz=110.0, amplitude=0.4, seed=7)
    assert np.array_equal(di1, di2)
    assert peak(di1) == pytest.approx(0.4, abs=1e-12)
    # Plucked string must decay from attack window to tail window.
    assert rms(di1[:12000]) > rms(di1[-12000:]) * 3.0


def test_wav_roundtrip_pcm24_stereo_and_resample(tmp_path: Path) -> None:
    sr = 48000
    sig = sine(440.0, 0.1, sample_rate=sr, amplitude=0.5)

    for subtype, tol in (("float32", 1e-6), ("pcm32", 1e-8), ("pcm16", 1e-4)):
        wav_path = save_wav(tmp_path / f"test_{subtype}.wav", sig, sample_rate=sr, subtype=subtype)
        loaded, loaded_sr = load_di_wav(wav_path)
        assert loaded_sr == sr
        assert loaded.dtype == np.float64
        assert max_abs_err(loaded, sig) < tol

    # 24-bit stereo WAV written via stdlib wave must downmix to mono and normalize accurately.
    pcm24_path = tmp_path / "stereo_24bit.wav"
    left_val = 0x400000  # +0.5 full scale
    right_val = 0x200000  # +0.25 full scale -> mono mean +0.375
    frame = struct.pack("<i", left_val)[:3] + struct.pack("<i", right_val)[:3]
    with wave.open(str(pcm24_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(3)
        wf.setframerate(44100)
        wf.writeframes(frame * 200)

    loaded_24, sr_24 = load_di_wav(pcm24_path)
    assert sr_24 == 44100
    assert loaded_24.shape == (200,)
    assert np.allclose(loaded_24, 0.375, atol=1e-7)

    # Resampling 44100 -> 48000 updates sample rate and preserves DC value in interior.
    resampled, sr_rs = load_di_wav(pcm24_path, target_sample_rate=48000)
    assert sr_rs == 48000
    assert np.allclose(resampled[20:-20], 0.375, atol=1e-3)


def test_metrics_gain_lag_alignment_spectrum_and_thdn() -> None:
    sr = 48000
    target = sine(1000.0, 0.5, sample_rate=sr, amplitude=1.0)
    assert rms(target) == pytest.approx(1.0 / math.sqrt(2.0), abs=1e-4)

    # Spectral calibration: unit-amplitude sine at bin frequency reads ~0.0 dBFS.
    freqs, mag_db = spectral_magnitude_db(target, sample_rate=sr, window="hann")
    k_1k = int(np.argmin(np.abs(freqs - 1000.0)))
    assert mag_db[k_1k] == pytest.approx(0.0, abs=1e-4)

    # Zero signal hits floor without NaN/Inf.
    _, zero_db = spectral_magnitude_db(np.zeros(256), sample_rate=sr, floor_db=-140.0)
    assert np.all(np.isfinite(zero_db))
    assert np.allclose(zero_db, -140.0)

    # THD+N on pure off-bin sine + DC offset vs known 10% 2nd harmonic.
    off_bin = sine(1000.37, 1.0, sample_rate=sr, amplitude=1.0) + 0.25
    assert thd_n(off_bin, sample_rate=sr) < 1e-4
    distorted = off_bin + 0.1 * sine(2000.74, 1.0, sample_rate=sr, amplitude=1.0)
    expected_thdn = 0.1 / math.sqrt(1.0 + 0.1**2)
    assert thd_n(distorted, sample_rate=sr, fundamental_hz=1000.37) == pytest.approx(
        expected_thdn, abs=1e-4
    )

    # ESR, RMSE, match_gain, lag estimation, and alignment on delayed + scaled + DC-biased DI.
    di = synthetic_guitar_di(duration_s=0.5, sample_rate=sr, amplitude=0.5)
    delayed_scaled = np.concatenate([np.zeros(37), di[:-37]]) * 2.5 + 0.15
    assert estimate_lag_samples(delayed_scaled, di) == 37
    p_al, t_al, lag = align_signals(delayed_scaled, di)
    assert lag == 37
    assert p_al.shape == t_al.shape == (di.size - 37,)

    # Negative lag case (pred leads target).
    leading = np.concatenate([di[19:], np.zeros(19)])
    assert estimate_lag_samples(leading, di) == -19

    scaled, gain = match_gain(di * 2.5, di, method="lstsq")
    assert gain == pytest.approx(0.4, abs=1e-12)
    assert esr(scaled, di) < 1e-20
    assert rmse(scaled, di) < 1e-12
    assert max_abs_err(scaled, di) < 1e-12

    summary = compare_waveforms(delayed_scaled, di, align=True, gain_match=True, remove_dc=True)
    assert summary["lag_samples"] == 37.0
    assert summary["gain"] == pytest.approx(0.4, abs=1e-6)
    assert summary["pred_dc"] == pytest.approx(0.15, abs=1e-3)
    assert summary["esr"] < 1e-12
    assert summary["rmse"] < 1e-6
