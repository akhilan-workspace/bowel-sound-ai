# Phase 3: pretrained audio models, external validation and few-subject adaptation (subject q removed)

**Project:** Generalizable AI for Automated Bowel-Sound Detection (MD5001, AI in Medicine). Akhilan S K (MD24B001) and Nithilarasu A P (MD24B025).
**Run:** Kaggle notebook `notebook98cfb36f44`, version 5 ("Phase 3 GPU, subject q removed"), 1× Tesla T4, 22085 s, finished 19 Dec 2026. The calibration ran at the end of the same notebook.
**Script:** `phase3.py` at commit fc1e97e (md5 fe5ee74c0d7addf0b10b314fbce462f1), run as `python phase3.py --group_by letter --drop_letters q --loso_seeds 3`, then `python calibrate.py`.
**CSV source:** printed in full by the notebook and copied from its output page. Values are unrounded.

**Why version 5:** the letter in each Kaggle file name is the subject, and all 119 clips of subject `q` duplicate clips of subject `b` (S. Biswas 2026; we checked: waveform correlation ≥ 0.9999). Version 4 (all 19 letters) kept `b` and `q` in the same test fold, so its test scores were not leaked, but `b` was counted twice. Version 5 removes `q`. Version 4 is kept in `v4_all_letters/` and the number-grouped run (leaky) in `v3_number_grouped/`.

## Setup
- Warsaw/Poznań (Kaggle `robertnowak/bowel-sounds`, Ficek et al. 2021, CC BY-NC 4.0): 1487 two-second clips from 18 subjects, 5335 annotated events, contact microphone.
- Oldenburg (figshare 10.6084/m9.figshare.28595741, CC BY 4.0): 7 recordings from 4 subjects, 91 min, wearable sensor. External test only.
- Models: LightGBM (log-mel frame features), CRNN (from scratch), CNN14 (PANNs, AudioSet-pretrained, fine-tuned), HuBERT-base (fine-tuned).
- Internal protocols: grouped = 5-fold GroupKFold by subject, 3 seeds (test folds of 235–427 clips); random = 5-fold over clips (leaky), seed 0; official = authors' split, seed 0.
- Event F1 uses one-to-one matching with any overlap. Thresholds are chosen on an inner validation split of the training subjects (frame F1, grid 0.05–0.95). CIs: 1000 bootstrap resamples of subjects.
- External: for each seed, the mean of the 5 grouped-fold models with the median fold threshold, applied unchanged.

## Internal (Warsaw), event F1
| Model | Grouped (95% CI) | Grouped frame AUROC | Random | Official | Random − grouped (95% CI) |
|---|---|---|---|---|---|
| CNN14 | 0.655 (0.610–0.689) | 0.899 | 0.700 | 0.707 | +0.071 (0.027–0.156) |
| CRNN | 0.633 (0.585–0.684) | 0.878 | 0.701 | 0.703 | +0.087 (0.037–0.168) |
| HuBERT | 0.570 (0.529–0.614) | 0.811 | 0.665 | 0.674 | +0.116 (0.076–0.177) |
| LightGBM | 0.543 (0.468–0.607) | 0.802 | 0.671 | 0.656 | +0.171 (0.072–0.306) |

CNN14 − CRNN (grouped, paired): +0.014, +0.026, +0.026 for seeds 0–2; every 95% interval includes zero. LightGBM and HuBERT are below CRNN on every seed.

## External (Oldenburg), zero-shot
Mean over 7 recordings, then mean ± SD over 3 seeds.

| Model | Event F1 | Recall | Precision | False alarms/min | Frame AUROC |
|---|---|---|---|---|---|
| CNN14 | 0.732 ± 0.049 | 0.837 | 0.696 | 44.7 | 0.809 |
| CRNN | 0.605 ± 0.145 | 0.585 | 0.814 | 23.2 | 0.780 |
| HuBERT | 0.693 ± 0.021 | 0.774 | 0.693 | 38.6 | 0.815 |
| LightGBM | 0.463 ± 0.186 | 0.463 | 0.806 | 29.4 | 0.765 |

Frame AUROC is similar for all models; event F1 at the Warsaw threshold is not. CRNN and LightGBM miss events (low recall) and vary strongly between seeds.

## Threshold calibration (first 120 s of each recording, evaluated on the rest)
| Model | Zero-shot | Calibrated, frame-F1 rule | Calibrated, event-F1 rule | Gain of event-F1 rule (pairs better) |
|---|---|---|---|---|
| CNN14 | 0.730 ± 0.047 | 0.587 | 0.770 ± 0.013 | +0.040 (13/21) |
| CRNN | 0.598 ± 0.146 | 0.617 | 0.762 ± 0.020 | +0.164 (17/21) |
| HuBERT | 0.690 ± 0.021 | 0.574 | 0.763 ± 0.013 | +0.073 (16/21) |
| LightGBM | 0.460 ± 0.185 | 0.543 | 0.732 ± 0.014 | +0.272 (18/21) |

- The event-F1 rule improves every model; the spread between models falls from 0.269 to 0.038.
- The frame-F1 rule picks low thresholds (mean 0.12–0.34), gives 66–93 false alarms per minute, and lowers event F1 for CNN14 and HuBERT.
- With 60 s or 300 s of calibration audio the event-F1 rule still improves every model (smallest mean gain +0.047 at 60 s, +0.046 at 300 s).
- Details and files: `calibration/NOTES.md`.

## Few-subject adaptation (leave one Oldenburg subject out, 3 seeds; CRNN and CNN14)
| Model | Training data | Event F1 | Frame AUROC |
|---|---|---|---|
| CRNN | zero-shot (Warsaw only) | 0.605 | 0.780 |
| CRNN | 3 Oldenburg subjects only | 0.553 | 0.854 |
| CRNN | Warsaw + 3 Oldenburg | 0.643 | 0.856 |
| CNN14 | zero-shot (Warsaw only) | 0.732 | 0.809 |
| CNN14 | 3 Oldenburg subjects only | 0.534 | 0.863 |
| CNN14 | Warsaw + 3 Oldenburg | 0.656 | 0.871 |

Adding Oldenburg data raises frame AUROC for both models. Event F1 rises for CRNN and falls for CNN14 against zero-shot, and stays below two-minute calibration for both.

## Error analysis
Warsaw recall for events shorter than 15 ms: 0.476–0.532 across models, the lowest duration bin for every model (`recall_by_duration.csv`).

## Caveats
Oldenburg has 4 subjects; seed SDs reflect training randomness only. External event precision uses the lenient phase 3 rule (a prediction counts if it overlaps any annotation).

## Files
`internal_pooled_ci.csv`, `internal_folds.csv`, `paired_comparisons.csv`, `external.csv`, `loso.csv`, `recall_by_category.csv`, `recall_by_duration.csv`, `SUMMARY.txt` (the run's printed summary), `calibration/`, `figures/`.
