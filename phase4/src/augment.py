"""Waveform augmentation that imitates a different microphone / placement (proposal O4).

Per-recording standardisation of the log-mel already cancels a fixed gain or a fixed EQ, so the
augmentations here target what survives it: frequency-dependent tilt within a recording's dynamic
range, a different noise floor (SNR) and a different usable bandwidth.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfilt


def _coloured_noise(n, rng, alpha):
    f = np.fft.rfftfreq(n); f[0] = f[1]
    x = np.fft.irfft((rng.standard_normal(len(f)) + 1j * rng.standard_normal(len(f))) / f ** (alpha / 2), n)
    return x / (np.std(x) + 1e-9)


def device_augment(y: np.ndarray, sr: int, rng: np.random.Generator) -> np.ndarray:
    y = y.astype(np.float64)
    # 1) random spectral tilt: mix of the signal with a low-passed / high-passed copy
    fc = rng.uniform(200, 1200)
    lo = sosfilt(butter(2, fc, "lowpass", fs=sr, output="sos"), y)
    tilt = rng.uniform(-0.6, 0.6)
    y = y + tilt * (lo if tilt > 0 else (y - lo))
    # 2) random bandwidth limit (cheap stethoscope / contact mic roll-off)
    if rng.random() < 0.5:
        cut = rng.uniform(800, 0.45 * sr)
        y = sosfilt(butter(4, cut, "lowpass", fs=sr, output="sos"), y)
    # 3) additive coloured noise at random SNR (white -> brown)
    snr_db = rng.uniform(5, 30)
    noise = _coloured_noise(len(y), rng, rng.uniform(0, 2))
    y = y + noise * np.std(y) / (10 ** (snr_db / 20))
    return (y / (np.max(np.abs(y)) + 1e-9)).astype(np.float32)
