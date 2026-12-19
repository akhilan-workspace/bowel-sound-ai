# Per-device threshold calibration on Oldenburg (version 5, subject q removed)

**Script:** `phase3/calibrate.py`, run at the end of Kaggle notebook `notebook98cfb36f44` version 5 on that run's saved zero-shot predictions (`ext_*_grouped_s*.npz`). No retraining. Earlier runs: `../v4_all_letters/calibration/NOTES.md`, `../v3_number_grouped/calibration/NOTES.md`.

## Design
For each Oldenburg recording, model and seed, the first C seconds of labelled audio choose the threshold and the rest is evaluated.
- `zero_shot`: the Warsaw threshold, scored on the same remaining audio.
- `calibrated`: threshold maximising frame F1 on the calibration window (grid 0.05–0.95).
- `calibrated_event`: threshold maximising event F1 on the calibration window.
- `oracle`: threshold maximising frame F1 on the evaluation audio itself (upper bound for the frame-F1 rule; not usable).

C = 120 s is primary; 60 s and 300 s are checks. Means are over 7 recordings, then mean and SD over 3 seeds; paired columns compare with zero-shot over 21 recording × seed pairs.

Sanity check printed by the run: rescoring zero-shot on whole recordings reproduces `external.csv` (max |difference| 0.0009 event F1).

## Event-F1 rule minus zero-shot
| C (s) | Model | Mean gain | Pairs better (of 21) |
|---|---|---|---|
| 60 | CNN14 | +0.047 | 12 |
| 60 | CRNN | +0.167 | 18 |
| 60 | HuBERT | +0.072 | 17 |
| 60 | LightGBM | +0.257 | 16 |
| 120 | CNN14 | +0.040 | 13 |
| 120 | CRNN | +0.164 | 17 |
| 120 | HuBERT | +0.073 | 16 |
| 120 | LightGBM | +0.272 | 18 |
| 300 | CNN14 | +0.046 | 14 |
| 300 | CRNN | +0.173 | 18 |
| 300 | HuBERT | +0.076 | 16 |
| 300 | LightGBM | +0.273 | 20 |

## Findings (C = 120 s)
- Event-F1 calibration gives CNN14 0.770, CRNN 0.762, HuBERT 0.763, LightGBM 0.732 (zero-shot on the same audio: 0.730, 0.598, 0.690, 0.460).
- Seed SD of event F1 falls for every model, e.g. LightGBM 0.185 → 0.014 and CRNN 0.146 → 0.020.
- The frame-F1 rule and the frame-F1 oracle both score below the event-F1 rule for every model, so the selection criterion, not the short window, limits them.

## Files
`calibration_summary.csv`, `calibration_paired.csv`, `calibration_per_recording.csv`, `sanity_zero_shot_full.csv`.
