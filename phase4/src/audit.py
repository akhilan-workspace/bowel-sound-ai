"""Data audit (proposal week 1): corrupt / silent / clipped files, annotation problems, class balance.

    python -m src.audit --data kaggle
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

from .data import positive_events
from .datasets import load_dataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    a = ap.parse_args()
    rows = []
    for r in load_dataset(a.data):
        row = {"stem": r.path.stem, "group": r.subject, "labelled": r.labelled}
        try:
            y, sr = sf.read(str(r.path), dtype="float32", always_2d=True)
            y = y.mean(axis=1)
            row.update(sr=sr, dur_s=len(y) / sr, rms_db=float(20 * np.log10(np.sqrt(np.mean(y ** 2)) + 1e-12)),
                       clip_frac=float(np.mean(np.abs(y) >= 0.999)), corrupt=False)
        except Exception as e:  # noqa: BLE001
            row.update(corrupt=True, error=str(e)); rows.append(row); continue
        ev = r.events
        pos = positive_events(ev)
        row.update(n_events=len(ev), n_pos=len(pos),
                   pos_s=float((pos["end"] - pos["start"]).clip(lower=0).sum()) if len(pos) else 0.0,
                   bad_order=int((ev["end"] <= ev["start"]).sum()) if len(ev) else 0,
                   out_of_range=int(((ev["start"] < 0) | (ev["end"] > row["dur_s"] + 0.01)).sum()) if len(ev) else 0,
                   untyped=int((ev["category"] == "nan").sum()) if len(ev) else 0)
        rows.append(row)
    d = pd.DataFrame(rows)
    out = Path("outputs"); out.mkdir(exist_ok=True)
    d.to_csv(out / f"audit_{a.data}.csv", index=False)
    summ = {
        "files": len(d), "corrupt": int(d["corrupt"].sum()),
        "silent_lt_-60dBFS": int((d["rms_db"] < -60).sum()), "clipped_gt_0.1pct": int((d["clip_frac"] > 1e-3).sum()),
        "sample_rates": d["sr"].value_counts().to_dict(), "total_min": round(d["dur_s"].sum() / 60, 1),
        "events": int(d["n_events"].sum()), "positive_events": int(d["n_pos"].sum()),
        "untyped_events": int(d["untyped"].sum()), "files_without_events": int((d["n_pos"] == 0).sum()),
        "bad_order": int(d["bad_order"].sum()), "out_of_range": int(d["out_of_range"].sum()),
        "positive_time_frac": round(d["pos_s"].sum() / d["dur_s"].sum(), 4),
        "groups": int(d["group"].nunique()),
        "files_per_group": d["group"].value_counts().sort_index().to_dict(),
        "events_per_min_by_group": (60 * d.groupby("group")["n_pos"].sum() / d.groupby("group")["dur_s"].sum()).round(1).to_dict(),
    }
    json.dump(summ, open(out / f"audit_{a.data}.json", "w"), indent=2, default=int)
    print(json.dumps(summ, indent=2, default=int))


if __name__ == "__main__":
    main()
