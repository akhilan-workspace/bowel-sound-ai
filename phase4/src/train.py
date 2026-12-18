"""Train the CRNN bowel-sound detector with a subject-wise split.

    python -m src.train --data data/raw [--labels labels.csv] [--subject-regex "(S\\d+)"] [--epochs 30]
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, f1_score
from sklearn.model_selection import GroupShuffleSplit

from .config import CFG
from .data import find_recordings, frame_mask, load_audio, positive_events
from .events import event_scores, probs_to_events
from .features import logmel
from .infer import predict_probs
from .model import CRNN


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


def prepare(recs):
    items = []
    for r in recs:
        y = load_audio(r.path)
        X = logmel(y)
        m = frame_mask(r.events, len(X))
        items.append({"rec": r, "X": X, "m": m, "dur": len(y) / CFG.sr})
    return items


def to_chunks(items):
    L = CFG.chunk_frames
    xs, ys = [], []
    for it in items:
        X, m = it["X"], it["m"]
        for s in range(0, max(1, len(X) - L // 4), L):
            x, t = X[s:s + L], m[s:s + L]
            if len(x) < L:  # pad the tail
                pad = L - len(x)
                x = np.pad(x, ((0, pad), (0, 0)))
                t = np.pad(t, (0, pad))
            xs.append(x); ys.append(t)
    return np.stack(xs), np.stack(ys)


def split(items, seed):
    groups = np.array([it["rec"].subject for it in items])
    if len(set(groups)) >= 2:
        gss = GroupShuffleSplit(n_splits=1, test_size=CFG.val_fraction, random_state=seed)
        tr, va = next(gss.split(np.zeros(len(items)), groups=groups))
    else:
        print("[warn] only one subject found -> falling back to a random recording split "
              "(results will be optimistic). Use --subject-regex to identify subjects.")
        idx = np.random.permutation(len(items)); k = max(1, int(len(items) * CFG.val_fraction))
        va, tr = idx[:k], idx[k:]
    return [items[i] for i in tr], [items[i] for i in va]


def evaluate(model, items, device, threshold=None):
    probs = [predict_probs(model, it["X"], device) for it in items]
    p, t = np.concatenate(probs), np.concatenate([it["m"] for it in items])
    ap = average_precision_score(t, p) if t.any() else float("nan")
    if threshold is None:  # tune on this set
        grid = np.linspace(0.1, 0.9, 17)
        threshold = float(grid[np.argmax([f1_score(t, p >= g, zero_division=0) for g in grid])])
    ff1 = f1_score(t, p >= threshold, zero_division=0)
    tot = {"tp": 0, "fp": 0, "fn": 0}
    for pr, it in zip(probs, items):
        s = event_scores(probs_to_events(pr, threshold), positive_events(it["rec"].events))
        for k in tot: tot[k] += s[k]
    P = tot["tp"] / max(1, tot["tp"] + tot["fp"]); R = tot["tp"] / max(1, tot["tp"] + tot["fn"])
    return {"frame_AP": ap, "frame_F1": ff1, "event_P": P, "event_R": R,
            "event_F1": 2 * P * R / (P + R) if P + R else 0.0, "threshold": threshold}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--labels", default=None)
    ap.add_argument("--subject-regex", default=None)
    ap.add_argument("--epochs", type=int, default=CFG.epochs)
    ap.add_argument("--out", default="outputs")
    a = ap.parse_args()
    seed_all(CFG.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    recs = [r for r in find_recordings(a.data, a.labels, a.subject_regex) if r.labelled]
    if not recs:
        raise SystemExit("No labelled recordings found. Run `python -m src.inspect_dataset --data ...` to check the format.")
    print(f"{len(recs)} labelled recordings, {len({r.subject for r in recs})} subjects")
    items = prepare(recs)
    tr_items, va_items = split(items, CFG.seed)
    Xtr, Ytr = to_chunks(tr_items)
    pos = Ytr.mean()
    print(f"train chunks {len(Xtr)} | val recordings {len(va_items)} | positive frames {pos:.1%}")

    model = CRNN(n_mels=CFG.n_mels).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=CFG.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - pos) / max(pos, 1e-3)).clamp(max=20).to(device))
    Xtr_t, Ytr_t = torch.from_numpy(Xtr), torch.from_numpy(Ytr)

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    best, history = -1.0, []
    for ep in range(1, a.epochs + 1):
        model.train()
        perm = torch.randperm(len(Xtr_t)); tot = 0.0
        for i in range(0, len(perm), CFG.batch_size):
            b = perm[i:i + CFG.batch_size]
            x = Xtr_t[b].to(device)
            x = x + 0.05 * torch.randn_like(x)                      # light augmentation
            if random.random() < 0.5:                                 # SpecAugment-style freq mask
                f0 = random.randint(0, CFG.n_mels - 8); x[:, :, f0:f0 + random.randint(1, 8)] = 0
            loss = lossf(model(x), Ytr_t[b].to(device))
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(b)
        sched.step()
        model.eval()
        m = evaluate(model, va_items, device)
        history.append({"epoch": ep, "loss": tot / len(perm), **m})
        print(f"ep {ep:02d} loss {tot/len(perm):.4f} | val frameAP {m['frame_AP']:.3f} frameF1 {m['frame_F1']:.3f} "
              f"eventF1 {m['event_F1']:.3f} thr {m['threshold']:.2f}")
        if m["frame_AP"] > best:
            best = m["frame_AP"]
            torch.save({"state_dict": model.state_dict(), "threshold": m["threshold"], "n_mels": CFG.n_mels,
                        "val_subjects": sorted({it['rec'].subject for it in va_items}), "metrics": m},
                       out / "crnn_best.pt")
    pd.DataFrame(history).to_csv(out / "train_history.csv", index=False)
    print(f"best val frame AP {best:.3f} -> {out/'crnn_best.pt'}")
    json.dump(history[-1], open(out / "last_metrics.json", "w"), indent=2, default=float)


if __name__ == "__main__":
    main()
