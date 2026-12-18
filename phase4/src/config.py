"""Central settings for the bowel-sound project. Edit here, not scattered in scripts."""
from dataclasses import dataclass


@dataclass
class Config:
    # Audio
    sr: int = 8000             # bowel sounds live mostly in 100-1500 Hz; 8 kHz is plenty and fast
    win_ms: float = 25.0       # STFT window
    hop_ms: float = 10.0       # one label frame = 10 ms
    n_mels: int = 64
    fmin: float = 50.0
    fmax: float = 3000.0
    highpass_hz: float = 60.0  # removes body-motion rumble / heart-sound fundamentals

    # Training chunks
    chunk_s: float = 2.0       # Kaggle clips are 2 s; long recordings are split into 2 s chunks
    batch_size: int = 32
    epochs: int = 30
    lr: float = 1e-3
    val_fraction: float = 0.2  # fraction of SUBJECTS held out (never split one subject across sets)
    seed: int = 42

    # Post-processing (frame probabilities -> events)
    threshold: float = 0.5     # overwritten by the value tuned on validation data
    median_frames: int = 5     # median smoothing of probabilities (50 ms)
    min_event_ms: float = 20.0
    merge_gap_ms: float = 50.0

    @property
    def hop(self) -> int:
        return int(round(self.sr * self.hop_ms / 1000))

    @property
    def win(self) -> int:
        return int(round(self.sr * self.win_ms / 1000))

    @property
    def chunk_frames(self) -> int:
        return int(round(self.chunk_s * 1000 / self.hop_ms))


CFG = Config()
