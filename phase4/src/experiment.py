"""Cross-validated experiments for the leakage study (proposal O1-O4).

    python -m src.experiment --data kaggle --protocol random  --model crnn     # P1: literature-style split
    python -m src.experiment --data kaggle --protocol pseudo  --model crnn     # P2: grouped by pseudo-subject
    python -m src.experiment --data kaggle --test-data figshare --model crnn   # P3: train D1, test D2
    add --aug to train with device/noise augmentation (O4)
    --model hubert fine-tunes a pretrained HuBERT encoder (needs a GPU: see colab/finetune_hubert.ipynb)

Every clip gets exactly one out-of-fold prediction. Thresholds are tuned on an inner validation split
of the TRAINING fold only, never on the clips being scored. Results go to outputs/experiments/<tag>/.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, KFold, ShuffleSplit

from .augment import device_augment
from .config import CFG
from .data import frame_mask, load_audio
from .datasets import load_dataset, pseudo_groups
from .features import frame_features, logmel
from .infer import predict_probs
from .model import CRNN
from .ssl_model import SSL_SR, SSLFrameModel, wave_frames
from .stats import bootstrap, clip_stats, pooled, tune_threshold

OUT = Path("outputs/experiments")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


# ---------------------------------------------------------------- data
def build_items(name: str, model: str, n_aug: int) -> list[dict]:
    recs = [r for r in load_dataset(name) if r.labelled]
    items = []
    rng = np.random.default_rng(CFG.seed)
    sr = SSL_SR if model == "hubert" else CFG.sr
    feat = {"crnn": logmel, "gbdt": frame_features, "hubert": wave_frames}[model]
    for r in recs:
        y = load_audio(r.path, sr=sr)
        X = feat(y)
        it = {"rec": r, "X": X, "m": frame_mask(r.events, len(X)), "aug": []}
        for _ in range(n_aug):
            Xa = feat(device_augment(y, sr, rng))
            it["aug"].append(Xa[:len(X)] if len(Xa) >= len(X) else np.pad(Xa, ((0, len(X) - len(Xa)), (0, 0))))
        items.append(it)
    print(f"[{name}] {len(items)} labelled recordings, {sum(len(i['X']) for i in items)} frames, "
          f"{np.mean(np.concatenate([i['m'] for i in items])):.1%} positive")
    return items


def to_chunks(items, use_aug: bool):
    L = CFG.chunk_frames
    xs, ys = [], []
    for it in items:
        for X in [it["X"]] + (it["aug"] if use_aug else []):
            m = it["m"]
            for s in range(0, max(1, len(X) - L // 4), L):
                x, t = X[s:s + L], m[s:s + L]
                if len(x) < L:
                    x = np.pad(x, ((0, L - len(x)), (0, 0))); t = np.pad(t, (0, L - len(t)))
                xs.append(x); ys.append(t)
    return torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys))


# ---------------------------------------------------------------- models
def fit_net(fit_items, val_items, use_aug, epochs, kind="crnn", patience=5, device=DEVICE):
    Xtr, Ytr = to_chunks(fit_items, use_aug)
    pos = float(Ytr.mean())
    if kind == "hubert":
        model = SSLFrameModel().to(device)
        opt = torch.optim.AdamW([{"params": model.encoder.parameters(), "lr": 3e-5},
                                 {"params": model.head.parameters(), "lr": 1e-3}], weight_decay=1e-4)
    else:
        model = CRNN(n_mels=CFG.n_mels).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=CFG.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - pos) / max(pos, 1e-3)).clamp(max=20).to(device))
    best, best_state, bad = -1.0, None, 0
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(perm), CFG.batch_size):
            b = perm[i:i + CFG.batch_size]
            x = Xtr[b]
            if kind == "crnn":
                x = x + 0.05 * torch.randn(len(b), *Xtr.shape[1:])
                if random.random() < 0.5:
                    f0 = random.randint(0, CFG.n_mels - 8); x[:, :, f0:f0 + random.randint(1, 8)] = 0
                if use_aug and random.random() < 0.5:  # SpecAugment time mask
                    t0 = random.randint(0, x.shape[1] - 20); x[:, t0:t0 + random.randint(1, 20), :] = 0
            loss = lossf(model(x.to(device)), Ytr[b].to(device))
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        model.eval()
        p = np.concatenate([predict_probs(model, it["X"], device) for it in val_items])
        t = np.concatenate([it["m"] for it in val_items])
        ap = average_precision_score(t, p) if t.any() else 0.0
        if ap > best:
            best, bad = ap, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state); model.eval()
    return lambda X: predict_probs(model, X, device), model


def fit_gbdt(fit_items, val_items, use_aug, max_frames=300_000):
    X = np.concatenate([x for it in fit_items for x in [it["X"]] + (it["aug"] if use_aug else [])])
    Y = np.concatenate([it["m"] for it in fit_items for _ in range(1 + (len(it["aug"]) if use_aug else 0))])
    if len(X) > max_frames:
        idx = np.random.default_rng(CFG.seed).choice(len(X), max_frames, replace=False)
        X, Y = X[idx], Y[idx]
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, class_weight="balanced",
                                         random_state=CFG.seed).fit(X, Y.astype(int))
    return lambda X: clf.predict_proba(X)[:, 1], clf


# ---------------------------------------------------------------- protocol
def splits(items, protocol, k, groups):
    n = np.zeros(len(items))
    if protocol == "random":
        return list(KFold(k, shuffle=True, random_state=CFG.seed).split(n))
    k = min(k, len(np.unique(groups)))
    return list(GroupKFold(k).split(n, groups=groups))


def inner_split(idx, protocol, groups):
    if protocol == "random" or len(np.unique(groups[idx])) < 3:
        a, b = next(ShuffleSplit(1, test_size=0.15, random_state=CFG.seed).split(idx))
    else:
        a, b = next(GroupShuffleSplit(1, test_size=0.15, random_state=CFG.seed).split(idx, groups=groups[idx]))
    return idx[a], idx[b]


def score_into(oof, items, idx, predict, thr):
    for i in idx:
        it = items[i]
        p = predict(it["X"]).astype(np.float32)
        oof["probs"][i], oof["masks"][i], oof["yhats"][i] = p, it["m"], p >= thr
        oof["rows"][i] = clip_stats(p, it["m"], it["rec"].events, thr)


def group_labels(items, name, protocol):
    if protocol == "pseudo":
        g = pseudo_groups(name)
        return np.array([g[it["rec"].path.stem] for it in items])
    return np.array([it["rec"].subject for it in items])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="kaggle | figshare | synthetic | folder")
    ap.add_argument("--test-data", default=None, help="external test set (P3); trains on all of --data")
    ap.add_argument("--protocol", default="pseudo", choices=["random", "pseudo", "subject"])
    ap.add_argument("--model", default="crnn", choices=["crnn", "gbdt", "hubert"])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--aug", action="store_true", help="device/noise augmentation (O4)")
    ap.add_argument("--n-aug", type=int, default=2)
    ap.add_argument("--boot", type=int, default=300)
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()
    seed_all(CFG.seed); torch.set_num_threads(max(1, torch.get_num_threads()))
    t0 = time.time()
    n_aug = a.n_aug if a.aug else 0
    tag = a.tag or "_".join([a.data, f"to-{a.test_data}" if a.test_data else a.protocol, a.model] + (["aug"] if a.aug else []))
    out = OUT / tag; out.mkdir(parents=True, exist_ok=True)
    fit = (lambda f, v: fit_gbdt(f, v, a.aug)) if a.model == "gbdt" else (lambda f, v: fit_net(f, v, a.aug, a.epochs, a.model))

    items = build_items(a.data, a.model, n_aug)
    groups = group_labels(items, a.data, a.protocol)
    fold_log = []
    if a.test_data:  # P3: train on everything in --data (inner split for early stopping / threshold)
        test = build_items(a.test_data, a.model, 0)
        fi, vi = inner_split(np.arange(len(items)), a.protocol, groups)
        predict, _ = fit([items[i] for i in fi], [items[i] for i in vi])
        pv = np.concatenate([predict(items[i]["X"]) for i in vi]); tv = np.concatenate([items[i]["m"] for i in vi])
        thr = tune_threshold(pv, tv)
        eval_items, eval_groups = test, np.array([it["rec"].subject for it in test])
        oof = {k: [None] * len(test) for k in ("probs", "masks", "yhats", "rows")}
        score_into(oof, test, range(len(test)), predict, thr)
        fold_log.append({"fold": "external", "thr": thr})
    else:
        oof = {k: [None] * len(items) for k in ("probs", "masks", "yhats", "rows")}
        for k, (tr, te) in enumerate(splits(items, a.protocol, a.folds, groups)):
            fi, vi = inner_split(tr, a.protocol, groups)
            predict, _ = fit([items[i] for i in fi], [items[i] for i in vi])
            pv = np.concatenate([predict(items[i]["X"]) for i in vi]); tv = np.concatenate([items[i]["m"] for i in vi])
            thr = tune_threshold(pv, tv)
            score_into(oof, items, te, predict, thr)
            fm = pooled(*[[oof[key][i] for i in te] for key in ("rows", "probs", "masks", "yhats")])
            fold_log.append({"fold": k, "thr": thr, "n_test": len(te), **fm})
            print(f"  fold {k}: AP {fm['frame_AP']:.3f} F1 {fm['frame_F1']:.3f} evF1 {fm['event_F1']:.3f} thr {thr:.2f}")
        eval_items = items
        eval_groups = np.array([it["rec"].subject for it in items])  # bootstrap unit: real recordings

    res = pooled(oof["rows"], oof["probs"], oof["masks"], oof["yhats"])
    res["ci95"] = bootstrap(oof, eval_groups, n=a.boot)
    res.update({"tag": tag, "data": a.data, "test_data": a.test_data, "protocol": a.protocol, "model": a.model,
                "aug": a.aug, "folds": fold_log, "minutes": round((time.time() - t0) / 60, 1)})
    json.dump(res, open(out / "metrics.json", "w"), indent=2, default=float)
    np.savez_compressed(out / "oof.npz", stems=np.array([it["rec"].path.stem for it in eval_items]),
                        groups=eval_groups.astype(str), **{f"p_{i}": p for i, p in enumerate(oof["probs"])})
    ci = res["ci95"]
    print(f"[{tag}] frame AP {res['frame_AP']:.3f} [{ci['frame_AP'][0]:.3f}, {ci['frame_AP'][1]:.3f}] | "
          f"F1 {res['frame_F1']:.3f} | acc {res['frame_accuracy']:.3f} | event F1 {res['event_F1']:.3f} | "
          f"rate MAE {res['rate_MAE_per_min']:.1f}/min | {res['minutes']} min")


if __name__ == "__main__":
    main()
