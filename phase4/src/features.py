"""Acoustic features: log-mel spectrogram for the neural net, hand-crafted frame features for the baseline."""
from __future__ import annotations

import librosa
import numpy as np
from scipy.ndimage import median_filter

from .config import CFG


def logmel(y: np.ndarray, sr: int = CFG.sr) -> np.ndarray:
    """Return (frames, n_mels) log-mel, per-recording standardised."""
    m = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=max(256, 1 << (CFG.win - 1).bit_length()), win_length=CFG.win,
        hop_length=CFG.hop, n_mels=CFG.n_mels, fmin=CFG.fmin, fmax=min(CFG.fmax, sr / 2), power=2.0,
    )
    lm = librosa.power_to_db(m + 1e-10).T.astype(np.float32)
    return (lm - lm.mean(axis=0)) / (lm.std(axis=0) + 1e-5)


def frame_features(y: np.ndarray, sr: int = CFG.sr, context: int = 3) -> np.ndarray:
    """Per-frame hand-crafted features (+ temporal context) for classical ML baselines."""
    lm = logmel(y, sr)
    kw = dict(n_fft=max(256, 1 << (CFG.win - 1).bit_length()), hop_length=CFG.hop, win_length=CFG.win)
    S = np.abs(librosa.stft(y, **kw))
    rms = librosa.feature.rms(S=S, frame_length=kw["n_fft"])[0]
    cent = librosa.feature.spectral_centroid(S=S, sr=sr)[0]
    bw = librosa.feature.spectral_bandwidth(S=S, sr=sr)[0]
    flat = librosa.feature.spectral_flatness(S=S)[0]
    zcr = librosa.feature.zero_crossing_rate(y, frame_length=kw["n_fft"], hop_length=CFG.hop)[0]
    n = min(len(lm), len(rms), len(zcr))
    scalars = np.stack([np.log(rms[:n] + 1e-6), cent[:n] / sr, bw[:n] / sr, flat[:n], zcr[:n]], axis=1)
    base = np.concatenate([lm[:n], scalars], axis=1)
    # local energy contrast: frame energy vs. 0.5 s rolling median (bursts stand out)
    e = scalars[:, 0]
    k = max(3, int(0.5 * 1000 / CFG.hop_ms) | 1)
    med = median_filter(e, size=k, mode="nearest")
    feats = [base, (e - med)[:, None]]
    for d in range(1, context + 1):  # neighbouring frames' mean mel energy
        feats.append(np.roll(lm[:n].mean(axis=1), d)[:, None])
        feats.append(np.roll(lm[:n].mean(axis=1), -d)[:, None])
    return np.concatenate(feats, axis=1).astype(np.float32)
