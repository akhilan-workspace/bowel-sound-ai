"""Pretrained self-supervised encoder (HuBERT) with a frame-level bowel-sound head (proposal model (c)).

To reuse the whole pipeline unchanged, the "features" for this model are just the 16 kHz waveform cut
into 10 ms frames: X has shape (T, 160), so masks, chunking and sliding-window inference line up with
the CRNN's 10 ms frames. The model flattens X back to a waveform, runs HuBERT (20 ms frames), upsamples
x2 and predicts one logit per 10 ms frame. Needs a GPU in practice: run it on Colab.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SSL_SR = 16000
SAMPLES_PER_FRAME = 160  # 10 ms at 16 kHz
SSL_NAME = "facebook/hubert-base-ls960"


def wave_frames(y: np.ndarray) -> np.ndarray:
    n = len(y) // SAMPLES_PER_FRAME
    return y[: n * SAMPLES_PER_FRAME].reshape(n, SAMPLES_PER_FRAME).astype(np.float32)


class SSLFrameModel(nn.Module):
    """Input (B, T, 160) waveform frames -> frame logits (B, T)."""

    def __init__(self, name: str = SSL_NAME, hidden: int = 128):
        super().__init__()
        from transformers import AutoModel  # optional dependency, only needed for this model
        # a config object (used by the CPU smoke test) builds a randomly initialised encoder
        self.encoder = AutoModel.from_pretrained(name) if isinstance(name, str) else AutoModel.from_config(name)
        if hasattr(self.encoder, "feature_extractor"):
            self.encoder.feature_extractor._freeze_parameters()  # keep the conv front-end fixed
        d = self.encoder.config.hidden_size
        self.head = nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Dropout(0.1))
        self.rnn = nn.GRU(hidden, hidden // 2, batch_first=True, bidirectional=True)
        self.out = nn.Linear(hidden, 1)
        self.head.append(_RNNOut(self.rnn, self.out))

    def forward(self, x):
        b, t, _ = x.shape
        wav = x.reshape(b, -1)
        wav = (wav - wav.mean(dim=1, keepdim=True)) / (wav.std(dim=1, keepdim=True) + 1e-5)
        h = self.encoder(wav).last_hidden_state                      # (B, ~T/2, d)
        h = F.interpolate(h.transpose(1, 2), size=t, mode="linear", align_corners=False).transpose(1, 2)
        return self.head(h).squeeze(-1)


class _RNNOut(nn.Module):
    def __init__(self, rnn, out):
        super().__init__()
        self.rnn, self.out = rnn, out

    def forward(self, h):
        return self.out(self.rnn(h)[0])
