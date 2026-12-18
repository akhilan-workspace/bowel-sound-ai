"""Print what a downloaded dataset actually looks like before training.

    python -m src.inspect_dataset --data data/raw
"""
import argparse
from collections import Counter
from pathlib import Path

import pandas as pd
import soundfile as sf

from .data import find_recordings


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--labels", default=None)
    ap.add_argument("--subject-regex", default=None)
    a = ap.parse_args()
    root = Path(a.data)
    csvs = sorted(root.rglob("*.csv"))
    print(f"CSV files: {len(csvs)}")
    for c in csvs[:3]:
        print(f"  {c.relative_to(root)} -> columns {list(pd.read_csv(c, nrows=3).columns)}")
    recs = find_recordings(root, a.labels, a.subject_regex)
    print(f"Audio files: {len(recs)} | labelled: {sum(r.labelled for r in recs)}")
    if not recs:
        return
    infos = [sf.info(str(r.path)) for r in recs[:200]]
    print(f"Sample rates: {Counter(i.samplerate for i in infos)}")
    durs = [i.duration for i in infos]
    print(f"Durations (first 200): min {min(durs):.2f}s  max {max(durs):.2f}s  total {sum(durs)/60:.1f} min")
    print(f"Subjects detected: {Counter(r.subject for r in recs).most_common(25)}")
    cats = Counter(c for r in recs for c in r.events["category"]) if recs else {}
    print(f"Event categories: {dict(cats)}")
    print(f"Events total: {sum(len(r.events) for r in recs)}")
    print("If subjects look wrong, pass --subject-regex, e.g. --subject-regex '^(\\d+)'")


if __name__ == "__main__":
    main()
