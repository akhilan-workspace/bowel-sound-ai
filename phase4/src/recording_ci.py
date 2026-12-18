"""Recompute frame-AP CIs of saved within-D1 runs by resampling real recordings (letters).
Runs made before this fix bootstrapped pseudo-clusters; metrics.json["ci95_unit"] records what was used.

    python -m src.recording_ci
"""
from __future__ import annotations

import json

import numpy as np
from sklearn.metrics import average_precision_score

from .config import CFG
from .recalibrate import EXP, load_oof


def main():
    for d in sorted(EXP.glob("kaggle_*")):
        if "to-figshare" in d.name or not (d / "oof.npz").exists():
            continue
        clips, _ = load_oof(d.name)
        by_rec = {}
        for c in clips:
            by_rec.setdefault(c["rec"], []).append(c)
        R = {k: (np.concatenate([c["p"] for c in v]), np.concatenate([c["m"] for c in v]).astype(int))
             for k, v in by_rec.items()}
        keys, rng, draws = sorted(R), np.random.default_rng(CFG.seed), []
        for _ in range(300):
            s = rng.choice(keys, len(keys))
            draws.append(average_precision_score(np.concatenate([R[k][1] for k in s]), np.concatenate([R[k][0] for k in s])))
        f = d / "metrics.json"
        m = json.load(open(f))
        m["ci95"]["frame_AP"] = [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]
        m["ci95_unit"] = "frame_AP: recording (letter); other metrics: pseudo-cluster"
        json.dump(m, open(f, "w"), indent=2, default=float)
        print(f"{d.name:26s} AP {m['frame_AP']:.3f} [{m['ci95']['frame_AP'][0]:.3f}, {m['ci95']['frame_AP'][1]:.3f}]")


if __name__ == "__main__":
    main()
