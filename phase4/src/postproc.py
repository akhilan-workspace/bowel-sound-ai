"""Tune the probabilities -> events post-processing, honestly, on saved out-of-fold predictions.

The defaults (50 ms merge gap, 20 ms minimum length) fuse back-to-back bowel sounds and drop short ones:
in the Kaggle set 41% of inter-event gaps are < 50 ms and 25% of events are < 20 ms. Here every
(threshold, median, merge gap, min length, valley split) setting is scored per recording, and the setting
used for recording g is the one that maximises event F1 on all OTHER recordings (leave-one-recording-out).

Also reports the clinically relevant counting error: events/min per whole recording, not per 2-s clip.

    python -m src.postproc [tag ...]   # default: all experiments in outputs/experiments
"""
from __future__ import annotations

import itertools
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .events import event_scores, probs_to_events
from .recalibrate import EXP, load_oof

GRID = {"threshold": [0.3, 0.5, 0.7, 0.85, 0.95], "median": [1, 3, 5], "merge_gap_ms": [0, 50],
        "min_event_ms": [0, 20], "valley": [0.0, 0.1, 0.25]}
DEFAULT = {"median": 5, "merge_gap_ms": 50, "min_event_ms": 20, "valley": 0.0}


def per_recording(clips, cfg):
    """{rec: [tp, fp, fn, n_pred, n_true, seconds]}"""
    out = {}
    for c in clips:
        pred = probs_to_events(c["p"], **cfg)
        s = event_scores(pred, c["ev"])
        a = out.setdefault(c["rec"], np.zeros(6))
        a += [s["tp"], s["fp"], s["fn"], len(pred), len(c["ev"]), len(c["p"]) / 100]
    return out


def f1(a):
    tp, fp, fn = a[0], a[1], a[2]
    return 2 * tp / max(1, 2 * tp + fp + fn)


def summarise(chosen: dict, recs: list) -> dict:
    tot = sum(chosen.values())
    rate_p = np.array([chosen[r][3] / chosen[r][5] * 60 for r in recs])
    rate_t = np.array([chosen[r][4] / chosen[r][5] * 60 for r in recs])
    return {"event_F1": f1(tot), "event_P": tot[0] / max(1, tot[0] + tot[1]), "event_R": tot[0] / max(1, tot[0] + tot[2]),
            "rec_rate_MAE": float(np.abs(rate_p - rate_t).mean()),
            "rec_rate_rel_err_median": float(np.median(np.abs(rate_p - rate_t) / np.maximum(rate_t, 1))),
            "rec_rate_spearman": float(spearmanr(rate_p, rate_t)[0]) if len(recs) > 2 else np.nan}


def main():
    import sys
    only = set(sys.argv[1:])
    rows, best_cfgs = [], {}
    for d in sorted(EXP.iterdir()):
        if not (d / "oof.npz").exists() or (only and d.name not in only):
            continue
        clips, meta = load_oof(d.name)
        recs = sorted({c["rec"] for c in clips})
        if len(recs) < 3:
            continue
        thr0 = float(np.median([f["thr"] for f in meta["folds"]]))
        base = per_recording(clips, {"threshold": thr0, **DEFAULT})
        cfgs = [dict(zip(GRID, v)) for v in itertools.product(*GRID.values())]
        table = [per_recording(clips, c) for c in cfgs]
        chosen, picks = {}, {}
        for r in recs:  # leave-one-recording-out selection
            scores = [f1(sum(t[q] for q in recs if q != r)) for t in table]
            k = int(np.argmax(scores)); chosen[r] = table[k][r]; picks[r] = k
        overall = cfgs[int(np.argmax([f1(sum(t.values())) for t in table]))]
        b, t = summarise(base, recs), summarise(chosen, recs)
        best_cfgs[d.name] = overall
        rows.append({"tag": d.name, **{f"default_{k}": v for k, v in b.items()}, **{f"tuned_{k}": v for k, v in t.items()}})
        print(f"{d.name:30s} event F1 {b['event_F1']:.3f} -> {t['event_F1']:.3f} | "
              f"rate MAE/rec {b['rec_rate_MAE']:.1f} -> {t['rec_rate_MAE']:.1f} /min | "
              f"spearman {b['rec_rate_spearman']:.2f} -> {t['rec_rate_spearman']:.2f} | typical cfg {overall}")
    pd.DataFrame(rows).round(4).to_csv("outputs/postproc.csv", index=False)
    json.dump(best_cfgs, open("outputs/postproc_best.json", "w"), indent=2)


if __name__ == "__main__":
    main()
