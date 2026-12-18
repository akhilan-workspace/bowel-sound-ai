"""Metrics over out-of-fold predictions, subject-level bootstrap CIs, paired tests."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from .config import CFG
from .data import positive_events
from .events import event_scores, probs_to_events


def tune_threshold(p: np.ndarray, t: np.ndarray) -> float:
    grid = np.r_[np.linspace(0.05, 0.95, 19), 0.97, 0.99]
    return float(grid[np.argmax([f1_score(t, p >= g, zero_division=0) for g in grid])])


def clip_stats(prob: np.ndarray, mask: np.ndarray, ref_events: pd.DataFrame, thr: float) -> dict:
    """Everything needed later for pooled metrics, computed once per clip."""
    pred = probs_to_events(prob, thr)
    s = event_scores(pred, positive_events(ref_events))
    minutes = len(prob) * CFG.hop_ms / 1000 / 60
    return {"tp": s["tp"], "fp": s["fp"], "fn": s["fn"],
            "rate_pred": len(pred) / minutes, "rate_true": len(positive_events(ref_events)) / minutes}


def pooled(rows: list[dict], probs: list[np.ndarray], masks: list[np.ndarray], yhats: list[np.ndarray]) -> dict:
    """yhats: per-clip binary decisions, each made with its own fold's validation-tuned threshold."""
    p, t = np.concatenate(probs), np.concatenate(masks).astype(int)
    yhat = np.concatenate(yhats).astype(bool)
    tp, fp, fn = (sum(r[k] for r in rows) for k in ("tp", "fp", "fn"))
    P, R = tp / max(1, tp + fp), tp / max(1, tp + fn)
    rp, rt = np.array([r["rate_pred"] for r in rows]), np.array([r["rate_true"] for r in rows])
    ss_res, ss_tot = ((rp - rt) ** 2).sum(), ((rt - rt.mean()) ** 2).sum()
    return {
        "frame_AP": average_precision_score(t, p) if t.any() else np.nan,
        "frame_ROC_AUC": roc_auc_score(t, p) if 0 < t.mean() < 1 else np.nan,
        "frame_F1": f1_score(t, yhat, zero_division=0),
        "frame_precision": (yhat & (t == 1)).sum() / max(1, yhat.sum()),
        "frame_recall": (yhat & (t == 1)).sum() / max(1, t.sum()),
        "frame_accuracy": (yhat == t).mean(),
        "event_F1": 2 * P * R / (P + R) if P + R else 0.0,
        "event_precision": P, "event_recall": R,
        "rate_MAE_per_min": float(np.abs(rp - rt).mean()),
        "rate_R2": float(1 - ss_res / ss_tot) if ss_tot > 0 else np.nan,
        "n_clips": len(rows), "pos_frac": float(t.mean()),
    }


def bootstrap(oof: dict, groups: np.ndarray, metrics=("frame_AP", "frame_F1", "event_F1", "rate_MAE_per_min"),
              n: int = 300, seed: int = CFG.seed) -> dict:
    """Resample whole groups (subjects / pseudo-subjects) with replacement; 95% percentile CI."""
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    idx_by_g = {g: np.where(groups == g)[0] for g in ug}
    draws = {m: [] for m in metrics}
    for _ in range(n):
        idx = np.concatenate([idx_by_g[g] for g in rng.choice(ug, len(ug), replace=True)])
        r = pooled([oof["rows"][i] for i in idx], [oof["probs"][i] for i in idx],
                   [oof["masks"][i] for i in idx], [oof["yhats"][i] for i in idx])
        for m in metrics:
            draws[m].append(r[m])
    return {m: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for m, v in draws.items()}


def per_group_ap(oof: dict, groups: np.ndarray) -> pd.Series:
    out = {}
    for g in np.unique(groups):
        idx = np.where(groups == g)[0]
        t = np.concatenate([oof["masks"][i] for i in idx]).astype(int)
        p = np.concatenate([oof["probs"][i] for i in idx])
        out[g] = average_precision_score(t, p) if 0 < t.mean() < 1 else np.nan
    return pd.Series(out)


def paired_wilcoxon(a: pd.Series, b: pd.Series) -> dict:
    d = pd.concat([a, b], axis=1).dropna()
    if len(d) < 5:
        return {"n": len(d), "p": np.nan}
    st = wilcoxon(d.iloc[:, 0], d.iloc[:, 1])
    return {"n": len(d), "median_diff": float((d.iloc[:, 0] - d.iloc[:, 1]).median()),
            "W": float(st.statistic), "p": float(st.pvalue)}
