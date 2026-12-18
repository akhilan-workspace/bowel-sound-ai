"""CRNN for frame-level bowel-sound detection (sound event detection style)."""
import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    def __init__(self, cin, cout, fpool):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(),
            nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(),
            nn.MaxPool2d((1, fpool)),  # pool frequency only -> keep 10 ms time resolution
            nn.Dropout(0.1),
        )

    def forward(self, x):
        return self.net(x)


class CRNN(nn.Module):
    """Input (B, T, n_mels) -> frame logits (B, T)."""

    def __init__(self, n_mels=64, ch=(16, 32, 64), rnn_hidden=64):
        super().__init__()
        pools = (4, 4, 2)
        blocks, cin, f = [], 1, n_mels
        for c, p in zip(ch, pools):
            blocks.append(ConvBlock(cin, c, p))
            cin, f = c, f // p
        self.cnn = nn.Sequential(*blocks)
        self.rnn = nn.GRU(cin * max(f, 1), rnn_hidden, batch_first=True, bidirectional=True)
        self.head = nn.Linear(2 * rnn_hidden, 1)

    def forward(self, x):
        x = self.cnn(x.unsqueeze(1))            # (B, C, T, F')
        b, c, t, f = x.shape
        x = x.permute(0, 2, 1, 3).reshape(b, t, c * f)
        x, _ = self.rnn(x)
        return self.head(x).squeeze(-1)
