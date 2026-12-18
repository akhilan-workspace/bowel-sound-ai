"""Pseudo-subject grouping (proposal O2): cluster clips by a recording "fingerprint" that does not depend
on the bowel sounds themselves - the background noise spectrum (frames outside annotated events, before
any normalisation) and the absolute signal level, which reflect the microphone, its placement and gain.

    python -m src.pseudo_subjects --data kaggle [--k 19]

Writes outputs/pseudo_groups_<data>.csv (stem, group). If the dataset has known recording IDs, also
reports how well the clusters recover them (adjusted Rand index), i.e. how feasible re-identification is.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from .config import CFG
from .data import frame_mask
from .datasets import load_dataset


def fingerprint(path, events) -> np.ndarray:
    y, sr = sf.read(str(path), dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    y = resample_poly(y, CFG.sr, sr).astype(np.float32) if sr != CFG.sr else y
    S = librosa.feature.melspectrogram(y=y, sr=CFG.sr, n_fft=256, hop_length=CFG.hop, n_mels=40, fmin=20, fmax=4000)
    L = librosa.power_to_db(S + 1e-12).T
    bg = frame_mask(events, len(L)) == 0
    B = L[bg] if bg.sum() > 10 else L
    return np.concatenate([np.median(B, axis=0), np.percentile(B, 10, axis=0),
                           [20 * np.log10(np.sqrt(np.mean(y ** 2)) + 1e-12)]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--k", type=int, default=None, help="number of groups (default: best silhouette in 5..30)")
    a = ap.parse_args()
    recs = load_dataset(a.data)
    F = np.stack([fingerprint(r.path, r.events) for r in recs])
    Z = PCA(n_components=10, random_state=CFG.seed).fit_transform(StandardScaler().fit_transform(F))
    sil = {k: silhouette_score(Z, AgglomerativeClustering(k, linkage="ward").fit_predict(Z)) for k in range(5, 31)}
    k = a.k or max(sil, key=sil.get)
    lab = AgglomerativeClustering(k, linkage="ward").fit_predict(Z)
    known = np.array([r.subject for r in recs])
    report = {"k": int(k), "silhouette_by_k": {int(i): round(float(v), 3) for i, v in sil.items()},
              "ARI_vs_known_ids": round(float(adjusted_rand_score(known, lab)), 3),
              "n_known_ids": int(len(set(known)))}
    # purity: share of clips whose cluster's majority known-ID matches their own
    ct = pd.crosstab(lab, known)
    report["purity"] = round(float(ct.max(axis=1).sum() / len(lab)), 3)
    out = Path("outputs"); out.mkdir(exist_ok=True)
    pd.DataFrame({"stem": [r.path.stem for r in recs], "group": [f"g{x:02d}" for x in lab], "known": known}) \
        .to_csv(out / f"pseudo_groups_{a.data}.csv", index=False)
    ct.to_csv(out / f"pseudo_vs_known_{a.data}.csv")
    json.dump(report, open(out / f"pseudo_groups_{a.data}.json", "w"), indent=2)
    print(json.dumps({k_: v for k_, v in report.items() if k_ != "silhouette_by_k"}, indent=2))


if __name__ == "__main__":
    main()
