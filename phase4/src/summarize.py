"""Collect outputs/experiments/*/metrics.json into one table, test the leakage gap, draw figures.

    python -m src.summarize
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import average_precision_score  # noqa: E402

from .config import CFG  # noqa: E402
from .data import frame_mask  # noqa: E402
from .datasets import load_dataset  # noqa: E402
from .stats import paired_wilcoxon  # noqa: E402

EXP, FIG = Path("outputs/experiments"), Path("outputs/figures")
COLS = ["frame_AP", "frame_ROC_AUC", "frame_F1", "frame_accuracy", "event_F1", "rate_MAE_per_min"]


def load_all() -> pd.DataFrame:
    rows = []
    for f in sorted(EXP.glob("*/metrics.json")):
        m = json.load(open(f))
        r = {k: m.get(k) for k in ["tag", "data", "test_data", "protocol", "model", "aug"] + COLS}
        r["AP_CI"] = "[{:.3f}, {:.3f}]".format(*m["ci95"]["frame_AP"])
        r["eventF1_CI"] = "[{:.3f}, {:.3f}]".format(*m["ci95"]["event_F1"])
        rows.append(r)
    return pd.DataFrame(rows)


_masks: dict = {}


def per_group_ap(tag: str) -> pd.Series:
    z = np.load(EXP / tag / "oof.npz")
    data = json.load(open(EXP / tag / "metrics.json"))
    name = data["test_data"] or data["data"]
    if name not in _masks:
        _masks[name] = {r.path.stem: (r.events, r.subject) for r in load_dataset(name) if r.labelled}
    ps, ts, gs = [], [], []
    for i, stem in enumerate(z["stems"]):
        p = z[f"p_{i}"]; ev, subj = _masks[name][str(stem)]
        ps.append(p); ts.append(frame_mask(ev, len(p))); gs.append(np.full(len(p), subj))
    p, t, g = np.concatenate(ps), np.concatenate(ts).astype(int), np.concatenate(gs)
    return pd.Series({k: average_precision_score(t[g == k], p[g == k]) for k in np.unique(g)
                      if 0 < t[g == k].mean() < 1})


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    df = load_all()
    df.to_csv("outputs/results_table.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(df.drop(columns=["data"]).round(3).to_string(index=False))

    tests = {}
    for model in ["gbdt", "crnn"]:
        for aug in ["", "_aug"]:
            a, b = f"kaggle_random_{model}{aug}", f"kaggle_subject_{model}{aug}"
            if (EXP / a).exists() and (EXP / b).exists():
                ga, gb = per_group_ap(a), per_group_ap(b)
                tests[f"{model}{aug}: random vs subject (per-recording AP)"] = paired_wilcoxon(ga, gb)
                fig, ax = plt.subplots(figsize=(4.2, 4.2))
                common = ga.index.intersection(gb.index)
                ax.scatter(gb[common], ga[common], s=18, color="black")
                for k in common:
                    ax.annotate(k, (gb[k], ga[k]), fontsize=7, xytext=(3, 2), textcoords="offset points")
                ax.plot([0, 1], [0, 1], color="grey", lw=0.8, ls="--")
                ax.set_xlabel("AP, recording held out (P2)"); ax.set_ylabel("AP, random clip split (P1)")
                ax.set_title(f"{model.upper()}{aug}: per-recording frame AP", fontsize=10)
                ax.set_xlim(0, 1); ax.set_ylim(0, 1)
                fig.tight_layout(); fig.savefig(FIG / f"per_recording_{model}{aug}.png", dpi=200); plt.close(fig)
    json.dump(tests, open("outputs/leakage_tests.json", "w"), indent=2)
    print(json.dumps(tests, indent=2))

    # grouped bar chart: protocol x model, frame AP with recording-level bootstrap 95% CI
    def ap_ci(tag):
        f = EXP / tag / "metrics.json"
        if not f.exists():
            return np.nan, (np.nan, np.nan)
        m = json.load(open(f)); return m["frame_AP"], m["ci95"]["frame_AP"]

    panels = [("Leakage and transfer", [("P1 random\nclip split", "kaggle_random_{}"),
                                        ("P2 blind\npseudo-groups", "kaggle_pseudo_{}"),
                                        ("P2 recording\nheld out", "kaggle_subject_{}"),
                                        ("P3 D1 -> D2", "kaggle_to-figshare_{}"),
                                        ("P3 D2 -> D1", "figshare_to-kaggle_{}")]),
              ("Device augmentation (O4)", [("P2 recording\nheld out", "kaggle_subject_{}"),
                                            ("P2 + aug", "kaggle_subject_{}_aug"),
                                            ("P3 D1 -> D2", "kaggle_to-figshare_{}"), ("P3 + aug", "kaggle_to-figshare_{}_aug")])]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), gridspec_kw={"width_ratios": [5, 4]}, sharey=True)
    for ax, (title, items) in zip(axes, panels):
        for j, (model, colour) in enumerate([("gbdt", "0.75"), ("crnn", "0.35")]):
            vals = [ap_ci(t.format(model)) for _, t in items]
            x = np.arange(len(items)) + (j - 0.5) * 0.38
            y = np.array([v[0] for v in vals])
            err = np.array([[v[0] - v[1][0], v[1][1] - v[0]] for v in vals]).T
            ax.bar(x, y, width=0.38, color=colour, yerr=err, capsize=2, label=model.upper(), edgecolor="black", lw=0.5)
        ax.set_xticks(range(len(items)), [n for n, _ in items], fontsize=8)
        ax.set_title(title, fontsize=10); ax.set_ylim(0, 1)
    axes[0].set_ylabel("frame AP (95% CI)"); axes[0].legend(fontsize=8, frameon=False)
    fig.tight_layout(); fig.savefig(FIG / "ap_by_experiment.png", dpi=200); plt.close(fig)

if __name__ == "__main__":
    main()
