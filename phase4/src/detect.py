"""Detect bowel sounds in new abdominal recordings and summarise bowel activity.

    python -m src.detect --model outputs/crnn_best.pt --audio my_recording.wav [--plot]
    python -m src.detect --model outputs/crnn_best.pt --audio folder_of_wavs/

Writes <name>_events.csv, <name>_per_minute.csv and a summary JSON to --out.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import CFG
from .data import load_audio
from .events import motility_summary, probs_to_events
from .infer import load_model, predict_audio


def run_one(model, thr, path: Path, out: Path, plot: bool):
    y = load_audio(path)
    dur = len(y) / CFG.sr
    probs = predict_audio(model, y)
    ev = probs_to_events(probs, thr)
    ev.to_csv(out / f"{path.stem}_events.csv", index=False)
    if len(ev):
        per_min = ev.assign(minute=(ev["start"] // 60).astype(int)).groupby("minute").size()
    else:
        per_min = pd.Series(dtype=int)
    per_min = per_min.reindex(range(int(np.ceil(dur / 60)) or 1), fill_value=0).rename("events")
    per_min.to_csv(out / f"{path.stem}_per_minute.csv", index_label="minute")
    summ = {"file": path.name, "threshold": thr, **motility_summary(ev, dur)}
    if plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        seg = slice(0, min(len(y), CFG.sr * 30))  # first 30 s for readability
        t = np.arange(len(y))[seg] / CFG.sr
        tp = np.arange(len(probs)) * CFG.hop_ms / 1000
        fig, ax = plt.subplots(2, 1, figsize=(12, 5), sharex=True)
        ax[0].plot(t, y[seg], lw=0.4, color="#444")
        for s, e in ev[["start", "end"]].itertuples(index=False):
            if s < t[-1]:
                ax[0].axvspan(s, e, color="tab:orange", alpha=0.35)
        ax[0].set_ylabel("amplitude"); ax[0].set_title(f"{path.name}: detected bowel sounds (first 30 s)")
        m = tp <= t[-1]
        ax[1].plot(tp[m], probs[m]); ax[1].axhline(thr, ls="--", color="r", lw=0.8)
        ax[1].set_ylabel("P(bowel sound)"); ax[1].set_xlabel("time (s)")
        fig.tight_layout(); fig.savefig(out / f"{path.stem}_detection.png", dpi=130); plt.close(fig)
    return summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--audio", required=True, help="a .wav file or a folder")
    ap.add_argument("--out", default="outputs/detections")
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--plot", action="store_true")
    a = ap.parse_args()
    model, thr = load_model(a.model)
    thr = a.threshold if a.threshold is not None else thr
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    src = Path(a.audio)
    files = sorted(p for p in src.rglob("*") if p.suffix.lower() in {".wav", ".flac"}) if src.is_dir() else [src]
    summaries = [run_one(model, thr, f, out, a.plot) for f in files]
    pd.DataFrame(summaries).to_csv(out / "summary.csv", index=False)
    for s in summaries[:10]:
        print(json.dumps(s))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
