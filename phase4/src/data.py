"""Loading recordings and annotations.

Annotation formats accepted (auto-detected):
  1. A CSV next to each WAV with the same stem   (rec01.wav + rec01.csv)
  2. One master CSV passed with --labels, with a filename column
Columns are matched case-insensitively: start / onset / begin, end / offset / stop,
and optionally category / label / class, file / filename / wav, subject / patient.
Times are in seconds. Rows whose category is 'n', 'none', 'noise' etc. are treated as NON-bowel events and ignored for the
positive mask. An empty category means an untyped bowel sound and counts as positive.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from math import gcd
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfiltfilt

from .config import CFG

# NB: a missing category ("nan") is NOT negative. In the Kaggle set 7 of the 19 recordings were annotated
# with times only (category empty); those 2,714 events are real bowel sounds.
NEGATIVE_LABELS = {"n", "none", "noise", "non-bowel", "0", "silence", "none_"}
ALIASES = {
    "start": ["start", "onset", "begin", "t_start", "start_s", "start_time"],
    "end": ["end", "offset", "stop", "t_end", "end_s", "end_time"],
    "category": ["category", "label", "class", "type", "cat"],
    "file": ["file", "filename", "wav", "path", "recording", "fname"],
    "subject": ["subject", "patient", "participant", "subject_id", "patient_id", "volunteer"],
}


@dataclass
class Recording:
    path: Path
    subject: str
    events: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=["start", "end", "category"]))
    labelled: bool = False


def _normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    lower = {c: c.strip().lower() for c in df.columns}
    df = df.rename(columns=lower)
    rename = {}
    for canon, names in ALIASES.items():
        for n in names:
            if n in df.columns and canon not in rename.values():
                rename[n] = canon
                break
    return df.rename(columns=rename)


def load_audio(path: Path | str, sr: int = CFG.sr) -> np.ndarray:
    y, file_sr = sf.read(str(path), dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    if file_sr != sr:
        g = gcd(int(file_sr), int(sr))
        y = resample_poly(y, sr // g, int(file_sr) // g).astype(np.float32)
    if CFG.highpass_hz and len(y) > 64:
        sos = butter(4, CFG.highpass_hz, btype="highpass", fs=sr, output="sos")
        y = sosfiltfilt(sos, y).astype(np.float32)
    peak = np.max(np.abs(y)) + 1e-9
    return y / peak


def _subject_from_name(path: Path, regex: str | None) -> str:
    if regex:
        m = re.search(regex, path.stem)
        if m:
            return m.group(1) if m.groups() else m.group(0)
    # default: text before the first '_' or '-' in the file name, else the parent folder
    parts = re.split(r"[_\-]", path.stem)
    return parts[0] if len(parts) > 1 else path.parent.name


def find_recordings(root: Path | str, labels_csv: str | None = None,
                    subject_regex: str | None = None) -> list[Recording]:
    root = Path(root)
    wavs = sorted(p for p in root.rglob("*") if p.suffix.lower() in {".wav", ".flac"})
    master = None
    if labels_csv:
        master = _normalise_columns(pd.read_csv(labels_csv))
        if "file" not in master.columns:
            raise ValueError(f"{labels_csv} needs a filename column (one of {ALIASES['file']})")
        master["_stem"] = master["file"].astype(str).map(lambda s: Path(s).stem)

    recs = []
    for w in wavs:
        subject = _subject_from_name(w, subject_regex)
        ev, labelled = None, False
        sidecar = w.with_suffix(".csv")
        if master is not None:
            ev = master[master["_stem"] == w.stem]
            labelled = True  # listed in master => absence of rows means "no events"
            if "subject" in ev.columns and len(ev):
                subject = str(ev["subject"].iloc[0])
        elif sidecar.exists():
            ev = _normalise_columns(pd.read_csv(sidecar))
            labelled = True
        if ev is not None and {"start", "end"} <= set(ev.columns):
            ev = ev.copy()
            if "category" not in ev.columns:
                ev["category"] = "bs"
            ev["category"] = ev["category"].astype(str).str.strip().str.lower()
            ev = ev[["start", "end", "category"]].astype({"start": float, "end": float})
        else:
            ev = pd.DataFrame(columns=["start", "end", "category"])
        recs.append(Recording(w, subject, ev.reset_index(drop=True), labelled))
    return recs


def positive_events(events: pd.DataFrame) -> pd.DataFrame:
    if events.empty:
        return events
    return events[~events["category"].isin(NEGATIVE_LABELS)]


def frame_mask(events: pd.DataFrame, n_frames: int, hop_s: float = CFG.hop_ms / 1000) -> np.ndarray:
    """Binary vector: 1 where any bowel-sound event overlaps the frame centre."""
    mask = np.zeros(n_frames, dtype=np.float32)
    for s, e in positive_events(events)[["start", "end"]].itertuples(index=False):
        a = max(0, int(np.floor(s / hop_s)))
        b = min(n_frames, int(np.ceil(e / hop_s)))
        mask[a:b] = 1.0
    return mask
