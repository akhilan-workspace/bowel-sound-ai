"""Shared inference: run the CRNN over a recording of any length with overlapping windows."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .config import CFG
from .features import logmel
from .model import CRNN


def load_model(path: str | Path, device: str = "cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = CRNN(n_mels=ckpt.get("n_mels", CFG.n_mels))
    model.load_state_dict(ckpt["state_dict"])
    model.eval().to(device)
    return model, float(ckpt.get("threshold", CFG.threshold))


@torch.no_grad()
def predict_probs(model, feats: np.ndarray, device: str = "cpu", win: int | None = None) -> np.ndarray:
    """feats: (T, n_mels). Returns per-frame probability (T,). 50 % overlap-add of window outputs."""
    win = win or CFG.chunk_frames
    T = len(feats)
    if T <= win:
        x = torch.from_numpy(feats[None]).to(device)
        return torch.sigmoid(model(x))[0].cpu().numpy()
    step = win // 2
    acc, cnt = np.zeros(T, np.float32), np.zeros(T, np.float32)
    starts = list(range(0, T - win + 1, step))
    if starts[-1] != T - win:
        starts.append(T - win)
    for i in range(0, len(starts), 64):
        batch = np.stack([feats[s:s + win] for s in starts[i:i + 64]])
        out = torch.sigmoid(model(torch.from_numpy(batch).to(device))).cpu().numpy()
        for s, o in zip(starts[i:i + 64], out):
            acc[s:s + win] += o
            cnt[s:s + win] += 1
    return acc / np.maximum(cnt, 1)


def predict_audio(model, y: np.ndarray, device: str = "cpu") -> np.ndarray:
    return predict_probs(model, logmel(y), device)
