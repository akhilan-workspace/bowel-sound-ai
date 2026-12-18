"""Generate synthetic 'abdominal' recordings with labelled bowel-sound-like bursts.
Only for testing the pipeline end to end before real data is downloaded - NOT for research results.

    python scripts/make_synthetic.py --out data/synthetic --subjects 6 --per-subject 4 --seconds 60
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf


def coloured_noise(n, rng, alpha=1.5):
    f = np.fft.rfftfreq(n); f[0] = f[1]
    spec = (rng.standard_normal(len(f)) + 1j * rng.standard_normal(len(f))) / f ** (alpha / 2)
    x = np.fft.irfft(spec, n)
    return x / np.std(x)


def burst(sr, rng, kind):
    if kind == "single":   # short click-like burst, 10-40 ms
        d = rng.uniform(0.01, 0.04); f0 = rng.uniform(250, 900); tau = d / 3
    elif kind == "multi":  # cluster of clicks
        d = rng.uniform(0.05, 0.25); f0 = rng.uniform(200, 700); tau = 0.01
    else:                  # harmonic / gurgle, 50-500 ms
        d = rng.uniform(0.05, 0.5); f0 = rng.uniform(150, 500); tau = d / 2
    t = np.arange(int(d * sr)) / sr
    if kind == "multi":
        env = np.zeros_like(t)
        for c in rng.uniform(0, d, rng.integers(2, 6)):
            env += np.exp(-np.clip(t - c, 0, None) / tau) * (t >= c)
    else:
        env = np.exp(-t / tau) * np.minimum(1, t / 0.002)
    sig = env * np.sin(2 * np.pi * f0 * t * (1 + rng.uniform(-0.2, 0.2) * t / max(d, 1e-3)))
    if kind == "harmonic":
        sig += 0.5 * env * np.sin(4 * np.pi * f0 * t)
    return sig, d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--subjects", type=int, default=6)
    ap.add_argument("--per-subject", type=int, default=4)
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--sr", type=int, default=8000)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for s in range(a.subjects):
        rate = rng.uniform(4, 20)  # events per minute - differs by subject
        for k in range(a.per_subject):
            n = int(a.seconds * a.sr)
            y = 0.05 * coloured_noise(n, rng)
            beat = 60 / rng.uniform(60, 90)  # heart-sound-like thumps (distractors, NOT labelled)
            for tb in np.arange(rng.uniform(0, 1), a.seconds, beat):
                i = int(tb * a.sr); L = int(0.06 * a.sr)
                if i + L < n:
                    tt = np.arange(L) / a.sr
                    y[i:i + L] += 0.15 * np.exp(-tt / 0.02) * np.sin(2 * np.pi * 45 * tt)
            rows, t = [], rng.exponential(60 / rate)
            while t < a.seconds - 0.6:
                kind = rng.choice(["single", "multi", "harmonic"], p=[0.5, 0.3, 0.2])
                b, d = burst(a.sr, rng, kind)
                i = int(t * a.sr)
                y[i:i + len(b)] += rng.uniform(0.2, 0.8) * b
                rows.append({"start": round(t, 4), "end": round(t + d, 4), "category": kind})
                t += d + rng.exponential(60 / rate)
            name = f"S{s:02d}_rec{k}"
            sf.write(out / f"{name}.wav", (y / np.max(np.abs(y)) * 0.9).astype(np.float32), a.sr)
            pd.DataFrame(rows, columns=["start", "end", "category"]).to_csv(out / f"{name}.csv", index=False)
    print(f"wrote {a.subjects * a.per_subject} recordings to {out}")


if __name__ == "__main__":
    main()
