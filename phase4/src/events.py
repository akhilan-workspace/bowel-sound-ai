"""Frame probabilities -> discrete events, and event-level scoring."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter
from scipy.signal import find_peaks

from .config import CFG


def probs_to_events(probs: np.ndarray, threshold: float = CFG.threshold,
                    hop_s: float = CFG.hop_ms / 1000, median: int | None = None,
                    merge_gap_ms: float | None = None, min_event_ms: float | None = None,
                    valley: float = 0.0) -> pd.DataFrame:
    """valley > 0 splits an above-threshold run wherever the probability dips by at least `valley`
    between two peaks (back-to-back bowel sounds; 41% of Kaggle inter-event gaps are < 50 ms)."""
    median = CFG.median_frames if median is None else median
    merge_gap_ms = CFG.merge_gap_ms if merge_gap_ms is None else merge_gap_ms
    min_event_ms = CFG.min_event_ms if min_event_ms is None else min_event_ms
    p = median_filter(probs, size=median) if median > 1 else probs
    on = np.concatenate([[0], (p >= threshold).astype(int), [0]])
    d = np.diff(on)
    starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
    ev = []
    for s, e in zip(starts, ends):
        if ev and (s - ev[-1][1]) * hop_s * 1000 <= merge_gap_ms:
            ev[-1][1] = e
        else:
            ev.append([s, e])
    if valley > 0:
        split = []
        for s, e in ev:
            if e - s >= 3:
                cuts = find_peaks(-p[s:e], prominence=valley)[0]
                bounds = [s] + [s + c for c in cuts] + [e]
                split += [[a, b] for a, b in zip(bounds[:-1], bounds[1:])]
            else:
                split.append([s, e])
        ev = split
    rows = []
    for s, e in ev:
        if (e - s) * hop_s * 1000 >= min_event_ms:
            rows.append({"start": s * hop_s, "end": e * hop_s, "duration_ms": (e - s) * hop_s * 1000,
                         "peak_prob": float(p[s:e].max()), "mean_prob": float(p[s:e].mean())})
    return pd.DataFrame(rows, columns=["start", "end", "duration_ms", "peak_prob", "mean_prob"])


def event_scores(pred: pd.DataFrame, ref: pd.DataFrame, collar_s: float = 0.1) -> dict:
    """Onset-based matching (DCASE-style): a prediction is a hit if its onset is within collar of an
    unmatched reference onset."""
    # Greedy in time order: each prediction takes the earliest unmatched reference within the collar.
    # Two pointers keep this linear, which matters for long recordings.
    ps_all = np.sort(pred["start"].to_numpy()) if len(pred) else np.array([])
    rs_all = np.sort(ref["start"].to_numpy()) if len(ref) else np.array([])
    used = np.zeros(len(rs_all), bool)
    tp, lo = 0, 0
    for ps in ps_all:
        while lo < len(rs_all) and rs_all[lo] < ps - collar_s:
            lo += 1
        j = lo
        while j < len(rs_all) and rs_all[j] <= ps + collar_s:
            if not used[j]:
                used[j] = True
                tp += 1
                break
            j += 1
    fp, fn = len(pred) - tp, len(ref) - tp
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": prec, "recall": rec, "f1": f1}


def motility_summary(events: pd.DataFrame, duration_s: float) -> dict:
    """Simple bowel-activity indices commonly reported in auscultation studies."""
    minutes = max(duration_s / 60, 1e-9)
    total_sound_s = events["duration_ms"].sum() / 1000 if len(events) else 0.0
    return {
        "duration_min": round(minutes, 2),
        "n_events": int(len(events)),
        "events_per_min": round(len(events) / minutes, 2),
        "sound_occupancy_pct": round(100 * total_sound_s / max(duration_s, 1e-9), 2),
        "median_event_ms": round(float(events["duration_ms"].median()), 1) if len(events) else 0.0,
        # clinical rule of thumb: <1/min hypoactive, >~30/min hyperactive (use with caution)
        "activity_flag": ("hypoactive" if len(events) / minutes < 1
                          else "hyperactive" if len(events) / minutes > 30 else "normal-range"),
    }
