"""Per-recording score normalisation (improvement for O4), applied to saved out-of-fold predictions.

Finding behind it: holding a recording out costs little AP *within* that recording, but scores from
different recordings stop being comparable, so one global threshold fails. Fix (label-free, test-time):
express each frame's logit relative to its own recording's background,
    z = (logit - median_rec) / IQR_rec
(~90% of frames are background, so median/IQR describe the recording's noise floor), then pick a single
z-threshold. To keep it honest the threshold for recording g is tuned on all OTHER recordings
(leave-one-recording-out). The raw-probability baseline gets exactly the same LORO treatment.

    python -m src.recalibrate                      # all experiments in outputs/experiments
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score

from .data import frame_mask, positive_events
from .datasets import load_dataset
from .events import event_scores, probs_to_events

EXP = Path("outputs/experiments")


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def load_oof(tag):
    z = np.load(EXP / tag / "oof.npz")
    meta = json.load(open(EXP / tag / "metrics.json"))
    name = meta["test_data"] or meta["data"]
    recs = {r.path.stem: r for r in load_dataset(name) if r.labelled}
    clips = []
    for i, stem in enumerate(z["stems"]):
        r = recs[str(stem)]
        p = z[f"p_{i}"]
        # recording unit: Kaggle letter (all 2-s clips of one recording); Figshare: the file itself
        rec_id = r.subject if name == "kaggle" else r.path.stem
        clips.append({"p": p, "m": frame_mask(r.events, len(p)), "ev": positive_events(r.events), "rec": rec_id})
    return clips, meta


def normalise(clips):
    out = []
    by_rec = {}
    for c in clips:
        by_rec.setdefault(c["rec"], []).append(_logit(c["p"]))
    stats = {k: (np.median(np.concatenate(v)), np.subtract(*np.percentile(np.concatenate(v), [75, 25])) + 1e-3)
             for k, v in by_rec.items()}
    for c in clips:
        med, iqr = stats[c["rec"]]
        out.append({**c, "s": (_logit(c["p"]) - med) / iqr})
    return out


def loro_eval(clips, key):
    """Leave-one-recording-out threshold, then pooled frame + event metrics."""
    s_all = np.concatenate([c[key] for c in clips]); t_all = np.concatenate([c["m"] for c in clips]).astype(int)
    rec_all = np.concatenate([np.full(len(c[key]), c["rec"]) for c in clips])
    grid = np.quantile(s_all, np.linspace(0.5, 0.995, 60))

    def counts(s, t):  # TP and predicted-positive counts at every grid threshold
        sp, sa = np.sort(s[t == 1]), np.sort(s)
        return len(sp) - np.searchsorted(sp, grid), len(sa) - np.searchsorted(sa, grid), len(sp)

    TP, PP, NP = counts(s_all, t_all)
    thr = {}
    for g in np.unique(rec_all):
        tp_g, pp_g, np_g = counts(s_all[rec_all == g], t_all[rec_all == g])
        tp, pp, npos = TP - tp_g, PP - pp_g, NP - np_g
        thr[g] = grid[np.argmax(2 * tp / np.maximum(1, pp + npos))]
    yhat = np.concatenate([c[key] >= thr[c["rec"]] for c in clips])
    tp = fp = fn = 0
    for c in clips:
        sc = event_scores(probs_to_events(c[key], thr[c["rec"]]), c["ev"])
        tp += sc["tp"]; fp += sc["fp"]; fn += sc["fn"]
    P, R = tp / max(1, tp + fp), tp / max(1, tp + fn)
    return {"frame_AP": average_precision_score(t_all, s_all), "frame_F1": f1_score(t_all, yhat),
            "event_F1": 2 * P * R / (P + R) if P + R else 0.0}


def main():
    rows = []
    for d in sorted(EXP.iterdir()):
        if not (d / "oof.npz").exists():
            continue
        clips, meta = load_oof(d.name)
        if len({c["rec"] for c in clips}) < 3:
            continue
        clips = normalise(clips)
        raw, nrm = loro_eval(clips, "p"), loro_eval(clips, "s")
        rows.append({"tag": d.name, **{f"raw_{k}": v for k, v in raw.items()}, **{f"norm_{k}": v for k, v in nrm.items()}})
        print(f"{d.name:32s} AP {raw['frame_AP']:.3f} -> {nrm['frame_AP']:.3f} | F1 {raw['frame_F1']:.3f} -> "
              f"{nrm['frame_F1']:.3f} | event F1 {raw['event_F1']:.3f} -> {nrm['event_F1']:.3f}")
    pd.DataFrame(rows).round(4).to_csv("outputs/recalibration.csv", index=False)


if __name__ == "__main__":
    main()
