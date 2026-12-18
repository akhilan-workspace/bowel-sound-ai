"""Named datasets, so experiments can say --data kaggle / figshare / synthetic.

kaggle (D1): data/raw/kaggle/data/<idx>_<letter>.wav + .csv. The letter (a-s, 19 values) marks the
    source recording: each letter's indices run 0..n-1 without gaps and its annotation style is uniform.
    We use it as the recording/subject ID (19 recordings <-> 19 volunteers).
figshare (D2): data/raw/figshare/record_<session>_<k>.wav + Audacity label .txt (start, end, SB/MB/CRS/HS/NONE).
    Session ID (e.g. 300424001) is the group.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .data import Recording, find_recordings

ROOT = Path(__file__).resolve().parents[1]
PATHS = {"kaggle": ROOT / "data/raw/kaggle/data", "figshare": ROOT / "data/raw/figshare",
         "synthetic": ROOT / "data/synthetic"}
FIGSHARE_POS = {"sb", "mb", "crs", "hs"}


def _figshare() -> list[Recording]:
    recs = []
    for w in sorted(PATHS["figshare"].glob("record_*.wav")):
        lab = w.with_suffix(".txt")
        if not lab.exists():
            continue
        ev = pd.read_csv(lab, sep="\t", header=None, names=["start", "end", "category"])
        ev["category"] = ev["category"].astype(str).str.strip().str.lower()
        ev.loc[~ev["category"].isin(FIGSHARE_POS), "category"] = "none"
        session = w.stem.split("_")[1]
        recs.append(Recording(w, session, ev[["start", "end", "category"]].astype({"start": float, "end": float}), True))
    return recs


def load_dataset(name: str) -> list[Recording]:
    if name == "kaggle":
        return find_recordings(PATHS["kaggle"], subject_regex=r"_([a-z])$")
    if name == "figshare":
        return _figshare()
    if name in PATHS:
        return find_recordings(PATHS[name])
    return find_recordings(name)


def pseudo_groups(name: str) -> dict[str, str]:
    """stem -> pseudo-subject cluster, written by src.pseudo_subjects."""
    f = ROOT / "outputs" / f"pseudo_groups_{name}.csv"
    if not f.exists():
        raise FileNotFoundError(f"{f} missing - run python -m src.pseudo_subjects --data {name}")
    d = pd.read_csv(f, dtype=str)
    return dict(zip(d["stem"], d["group"]))
