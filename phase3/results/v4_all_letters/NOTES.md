# Phase 3: pretrained audio models, external validation and few-subject adaptation

> **Superseded (19 Dec 2026)** by version 5 in the parent folder, which removes subject `q` (a duplicate of `b`). Kept for reference.

**Project:** Generalizable AI for Automated Bowel-Sound Detection (MD5001, AI in Medicine). Akhilan S K, MD24B001.
**Run:** Kaggle notebook `notebook98cfb36f44`, version 4 ("Phase 3 GPU, grouped by letter"), 1× Tesla T4, script time 286 min, finished 19 Dec 2026 with no failed blocks.
**Script:** `phase3.py` at commit 593fb81, run as `python phase3.py --group_by letter` (md5 9a2e0b71e091bf4759bab8aa80a5caff).
**CSV source:** copied from the run's output files through the companion Kaggle notebook `phase3-letter-results-and-calibration` (version 1), which prints them in full. Values are unrounded.

The earlier run (version 3, November 2026) grouped Kaggle clips by the file-name *number*, which is not the recording, so its "grouped" results leaked. Its files are kept in `../v3_number_grouped/` for reference only. See the correction at the top of the repository README.

## What was tested

**Datasets**

| Dataset | Role | Contents |
|---|---|---|
| Warsaw/Poznań (Kaggle `robertnowak/bowel-sounds`, Ficek et al. 2021) | Internal | 1606 two-second clips from 19 file-name letters (subjects; `q` duplicates `b`, see below). 6413 annotated events. 44.1 kHz contact microphone. |
| Oldenburg (figshare 10.6084/m9.figshare.28595741, CC BY 4.0) | External | 7 recordings from 4 subjects, 91 min, 2915 events typed SB/MB/CRS/HS. Different device (a wearable). Never used for training or threshold choice in the external test. |

**Models**

| Model | What it is |
|---|---|
| LightGBM | Hand-made log-mel frame features. |
| CRNN | Small CNN plus BiGRU, trained from scratch. |
| CNN14 | PANNs, pretrained on AudioSet. Frequency-only pooling keeps 10 ms resolution. BiGRU head, fine-tuned. |
| HuBERT-base | Self-supervised speech model, fine-tuned. |

**Internal evaluation protocols**

| Protocol | Splitting | Runs |
|---|---|---|
| Grouped (primary) | 5-fold GroupKFold by recording letter, so no recording is in both train and test | 3 seeds |
| Random | 5-fold over clips, which is leaky | seed 0 |
| Official | The authors' train/test split (all 321 test clips come from training recordings) | seed 0 |

With 19 recordings, the grouped test folds hold 275–427 clips each.

**Metrics**
- Event F1 uses one-to-one matching with any overlap.
- Thresholds are always chosen on an inner validation split of the training data.
- Confidence intervals: 1000 bootstrap resamples over recordings, with paired differences between models.

**External test.** The 5 grouped-fold models are averaged, then applied to Oldenburg zero-shot with the median fold threshold.
- External precision counts a detection as correct if it overlaps any annotation. Recall is one-to-one.
- Also reported: 100 ms segment F1, false alarms per minute and frame AUROC.

**Leave-one-subject-out (LOSO) adaptation on Oldenburg.** One subject is held out each time. CRNN and CNN14 are trained either on the other 3 Oldenburg subjects only, or on Warsaw plus those 3 subjects. 2 seeds.

## Main findings

### 1. Internal: CNN14 leads, the speech model and LightGBM trail

Event F1 under the grouped protocol (`internal_pooled_ci.csv`, `paired_comparisons.csv`, Fig. 1). Values from the run's `SUMMARY.txt`:

| Model | Event F1 (mean of 3 seeds) | 95% CI (mean of per-seed bounds) | Frame AUROC |
|---|---|---|---|
| CNN14 | 0.668 | 0.638–0.700 | 0.908 |
| CRNN | 0.642 | 0.613–0.680 | 0.891 |
| HuBERT | 0.586 | 0.548–0.634 | 0.846 |
| LightGBM | 0.563 | 0.490–0.624 | 0.815 |

- **CNN14 vs CRNN:** +0.040 (CI 0.025 to 0.058) and +0.028 (0.010 to 0.044) for seeds 0 and 1; +0.010 (−0.024 to 0.033) for seed 2, not significant.
- **HuBERT vs CRNN:** −0.043 to −0.070, CI excludes 0 in all 3 seeds.
- **LightGBM vs CRNN:** −0.062 to −0.102, CI excludes 0 in all 3 seeds.
- Per-fold scores and thresholds vary a lot (grouped fold thresholds range from 0.075 to 0.95), because each fold holds out only about 4 recordings.

**Leakage inflation** (random split minus grouped split, seed 0). All CIs exclude 0:

| Model | Inflation | CI |
|---|---|---|
| LightGBM | +0.118 | 0.069–0.211 |
| HuBERT | +0.083 | 0.037–0.140 |
| CRNN | +0.058 | 0.030–0.110 |
| CNN14 | +0.025 | 0.006–0.069 |

With a random or official split every model scores 0.66–0.71 and the ranking nearly disappears. Holding out whole recordings lowers all models, the weaker ones most.

### 2. External: CNN14 and HuBERT transfer; CRNN and LightGBM lose recall at the Warsaw threshold

See `external.csv` and Fig. 2. Mean over 7 recordings, then mean ± SD over 3 seeds:

| Model | Event F1 | Recall | Precision | Segment F1 | False alarms/min | Frame AUROC |
|---|---|---|---|---|---|---|
| CNN14 | 0.760 ± 0.012 | 0.793 | 0.765 | 0.637 | 31.2 | 0.809 |
| HuBERT | 0.742 ± 0.006 | 0.810 | 0.719 | 0.616 | 32.4 | 0.814 |
| CRNN | 0.570 ± 0.099 | 0.510 | 0.848 | 0.410 | 20.0 | 0.786 |
| LightGBM | 0.401 ± 0.102 | 0.366 | 0.845 | 0.298 | 25.3 | 0.767 |

How to read this:

1. **Two recordings are dominated by long sounds.** In `080524002_2` and `150524003_1`, every model scores about 0.79–0.82 event F1 with 31–127 false alarms per minute. The event metric doesn't separate models there.
2. **The model differences come from the 5 sparse recordings.**
   - Event F1: CNN14 0.742, HuBERT 0.712, CRNN 0.476, LightGBM 0.247.
   - Recall: CNN14 0.736, HuBERT 0.771, CRNN 0.346, LightGBM 0.153.
   - False alarms per minute: CNN14 15.1, HuBERT 24.1, CRNN 1.7, LightGBM 0.8.
3. **The transferred thresholds are high.** Median fold thresholds are 0.95 (CNN14), 0.925 (CRNN, HuBERT) and 0.775 (LightGBM). At these values the CRNN and LightGBM detect few events on the new device, and the result swings by seed (SD about 0.10).
4. **The threshold-free gap is small.** CNN14 vs CRNN per recording: frame AUROC +0.023 on average, CNN14 higher in 6 of 7 recordings; segment F1 higher in 7 of 7. Much of the event-F1 gap is the operating point, which the calibration experiment (`calibration/NOTES.md`) tests directly.
5. **Recall by Oldenburg event type** (mean over recordings and seeds):
   - CNN14: SB 0.77, MB 0.93, CRS 0.75, HS 0.79.
   - HuBERT: SB 0.78, MB 0.92, CRS 0.73, HS 0.65.
   - CRNN: SB 0.48, MB 0.69, CRS 0.39, HS 0.47.
   - LightGBM: SB 0.33, MB 0.50, CRS 0.32, HS 0.45.

### 3. Threshold calibration on the target device

Choosing the threshold on the first 2 minutes of each Oldenburg recording, by event F1, brings all four models to 0.73–0.76 event F1. Details in `calibration/NOTES.md`.

### 4. Adaptation: target data improves ranking; event F1 depends on the threshold

See `loso.csv` and Fig. 3. 2 seeds and only 4 subjects, so treat it as preliminary. Zero-shot values are for the same seeds (0 and 1).

| | Frame AUROC, CRNN | Frame AUROC, CNN14 | Event F1, CRNN | Event F1, CNN14 |
|---|---|---|---|---|
| Zero-shot (Warsaw only) | 0.787 | 0.814 | 0.621 | 0.755 |
| 3 Oldenburg subjects only | 0.862 | 0.854 | 0.563 | 0.532 |
| Warsaw + 3 Oldenburg subjects | 0.848 | 0.862 | 0.637 | 0.654 |

- Adding target-device subjects raises AUROC for both models.
- Event F1 with the tuned threshold stays below CNN14's zero-shot score and only slightly above CRNN's.
- Chosen thresholds range from 0.15 to 0.95 across LOSO folds, so operating-point selection with few subjects is unstable.
- Adding Warsaw to Oldenburg-only training improved event F1 in 8 of 14 held-out recording × seed pairs for CRNN (mean +0.074) and 10 of 14 for CNN14 (mean +0.122).

### 5. Error analysis (Warsaw, grouped)

See `recall_by_duration.csv` and Fig. 4.
- Recall for events shorter than 15 ms is 0.39–0.50, against 0.56–0.78 for events over 80 ms. Short events are the main failure mode for every model.
- HuBERT is best on the shortest events (0.495) and weakest on the longest (0.562).

## Limitations

- **Few internal recordings.** Warsaw has 19 recordings, so each grouped fold tests on about 4 and per-fold results vary widely. The bootstrap is over recordings, so CIs are wide.
- **Small external set.** Only 4 external subjects, 7 recordings.
- **Different labelling conventions.** Oldenburg annotates long multi-burst or rumbling events; Warsaw annotates short frames. External numbers are about agreement with another group's labels, not absolute accuracy.
- **Overlap-based precision.** It rewards fragmented detections inside long annotations. Segment F1, false alarms per minute and AUROC are reported for that reason.
- **LOSO thinness.** Two seeds. No CIs, because there are too few subjects for a meaningful bootstrap.
- **Untuned models.** Fixed epochs (CNN14 25, HuBERT 15, CRNN 40) and no hyperparameter search for any model.
- **Grouping unit and duplicates.** The letter is the subject (dataset authors, as reported by Biswas 2026, github.com/tuggypetu/bowel-sound-benchmark). Subject `q` duplicates subject `b` (all 119 `q` clips match a `b` clip, r ≥ 0.9999). GroupKFold put `b` and `q` in the same test fold, so test scores are not leaked, but the inner validation split could separate them, and `b` is counted twice in pooled metrics and the bootstrap.

## Summary claim

When whole recordings are held out, AudioSet pretraining (CNN14) gives the best in-domain event F1 and speech pretraining (HuBERT) does not help. On a new device, CNN14 and HuBERT keep recall at the Warsaw threshold, while the CRNN and LightGBM lose most of theirs. The threshold-free gap is small, and choosing the threshold for event F1 on 2 minutes of target-device audio closes most of the gap between models. Per-device threshold calibration matters more than the choice of model.

## Files

| File | Contents |
|---|---|
| `internal_pooled_ci.csv` | Pooled out-of-fold metrics with bootstrap CIs, per model, protocol and seed. |
| `internal_folds.csv` | Per-fold metrics, thresholds, sample sizes and fit times. |
| `paired_comparisons.csv` | Paired bootstrap model differences and leakage inflation. |
| `external.csv` | Per-recording zero-shot Oldenburg metrics, per model and seed. |
| `loso.csv` | Per-recording leave-one-subject-out metrics, 2 seeds. |
| `recall_by_duration.csv`, `recall_by_category.csv` | Warsaw recall by event duration bin and by annotation category code as given in the dataset. Counts are summed over 3 seeds. |
| `SUMMARY.txt` | The run's printed summary tables. |
| `calibration/` | Per-device threshold calibration on these predictions. |
| `figures/` | Figs. 1–4, drawn by `make_figs.py` from the CSVs in this folder. |
| `../v3_number_grouped/` | The November 2026 run (grouped by file-name number, leaky) and its calibration notes. |

The raw out-of-fold and Oldenburg prediction files (`*.npz`) and the log stay in the Kaggle output of version 4.
