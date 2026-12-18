"""Classical baseline: hand-crafted frame features + gradient-boosted trees, subject-wise cross-validation.
Run this first - if the CRNN can't beat it, something is wrong with the data or labels.

    python -m src.baseline --data data/raw [--labels labels.csv] [--subject-regex "(S\\d+)"]
"""
from __future__ import annotations

import argparse

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, f1_score
from sklearn.model_selection import GroupKFold

from .config import CFG
from .data import find_recordings, frame_mask, load_audio
from .features import frame_features


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--labels", default=None)
    ap.add_argument("--subject-regex", default=None)
    ap.add_argument("--max-frames", type=int, default=400_000, help="subsample for speed")
    a = ap.parse_args()

    recs = [r for r in find_recordings(a.data, a.labels, a.subject_regex) if r.labelled]
    X, Y, G = [], [], []
    for r in recs:
        f = frame_features(load_audio(r.path))
        X.append(f); Y.append(frame_mask(r.events, len(f))); G += [r.subject] * len(f)
    X, Y, G = np.concatenate(X), np.concatenate(Y).astype(int), np.array(G)
    if len(X) > a.max_frames:
        idx = np.random.default_rng(CFG.seed).choice(len(X), a.max_frames, replace=False)
        X, Y, G = X[idx], Y[idx], G[idx]
    n_groups = len(set(G))
    print(f"{len(X)} frames, {Y.mean():.1%} positive, {n_groups} subjects")
    k = min(5, n_groups) if n_groups >= 2 else 0
    folds = GroupKFold(k).split(X, Y, G) if k else [(np.arange(len(X))[::2], np.arange(len(X))[1::2])]
    aps, f1s = [], []
    for i, (tr, te) in enumerate(folds):
        clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, class_weight="balanced",
                                             random_state=CFG.seed).fit(X[tr], Y[tr])
        p = clf.predict_proba(X[te])[:, 1]
        aps.append(average_precision_score(Y[te], p)); f1s.append(f1_score(Y[te], p >= 0.5))
        print(f"fold {i}: frame AP {aps[-1]:.3f}  F1 {f1s[-1]:.3f}")
    print(f"GradientBoosting subject-wise CV: AP {np.mean(aps):.3f}±{np.std(aps):.3f}  F1 {np.mean(f1s):.3f}")


if __name__ == "__main__":
    main()
