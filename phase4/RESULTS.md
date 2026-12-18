# Results: leakage-free evaluation of bowel-sound detection (run 21 Oct 2026)

All numbers are out-of-fold. Each clip is scored by a model that never saw it, with a threshold tuned on a validation split *inside* the training fold. AP CIs for within-D1 runs come from a bootstrap that resamples the 19 recordings (letters); D1 → D2 CIs resample the 5 D2 sessions, and D2 → D1 CIs resample pseudo-clusters.  The event-F1 and rate CIs in `results_table.csv` for runs made on 21 Oct still resample pseudo-clusters, so don't quote those as recording-level. CPU only (16 cores). Reproduce with `bash scripts/run_d1.sh`, `bash scripts/run_d2.sh`, `python -m src.postproc` and `python -m src.summarize`. The raw tables are `outputs/results_table.csv`, `outputs/postproc.csv` and `outputs/leakage_tests.json`, and the figures are in `outputs/figures/`.

## 1. Data audit: what we found

| | D1 Kaggle (Ficek/Nowak) | D2 Figshare (Mansour) |
|---|---|---|
| Files | 1,606 clips × 2 s, 44.1 kHz | 7 recordings, 7.8–25 min, 48 kHz / 24-bit |
| Total audio | 53.5 min | 91.1 min |
| Bowel-sound events | 6,413 | 2,908 (SB/MB/CRS/HS; NONE dropped) |
| Bowel-sound time | 8.9% | 17.2% |
| Median event length | 26 ms | 51 ms (CRS events last up to 1.6 s) |
| Problems | 0 corrupt; 115 very quiet clips (< −60 dBFS); 13 slightly clipped; 203 events overrun the clip end (clipped to 2 s); 1 event with end < start | none |
| Licence | CC BY-NC 4.0 | CC BY 4.0 |

**Finding 1: D1 *does* contain recording IDs.** File names are `<index>_<letter>`. The letter takes exactly 19 values (a–s), matching the 19 volunteers. Each letter's indices run 0…n−1 without gaps, and the annotation style is uniform within a letter. Recordings a, b, d, e, f, g and n were annotated with times only (no type), while the others use type codes. We therefore treat the letter as the recording/subject ID. The proposal (following Çelik 2026) assumed no IDs exist. Recordings are very unequal: c has 427 clips, a 350, and k only 3. **The official Kaggle train/test split mixes clips of the same letter**, so its test set is leaky.

**Finding 2: a loader bug was hiding 43% of the labels.** In D1, 2,714 of 6,413 events have an empty category. The original loader treated "nan" as non-bowel, so those events were silently counted as negatives. This is now fixed in `src/data.py`.

**Finding 3: activity differs hugely between recordings.** The rate ranges from 34 to 1,080 events/min, and the two datasets also differ in labelling convention (D2 events are longer). Both are confounders for any pooled metric.

## 2. Leakage (O1, O2)

Frame-level AP (primary metric; 9.3% of D1 frames are positive) with 95% CI. Accuracy is shown only to compare with the literature.

| Protocol (D1, 5-fold) | GBDT AP | CRNN AP | CRNN F1 | CRNN accuracy | CRNN event F1 |
|---|---|---|---|---|---|
| P1 random clip split (as in literature) | 0.734 [0.663, 0.776] | **0.849** [0.792, 0.873] | 0.760 | 0.955 | 0.605 |
| P2 blind pseudo-groups (19 clusters) | 0.616 [0.566, 0.683] | 0.774 [0.709, 0.841] | 0.691 | 0.948 | 0.585 |
| P2 recording (letter) held out | 0.517 [0.474, 0.626] | **0.675** [0.637, 0.782] | 0.551 | 0.929 | 0.511 |

- **Random splitting inflates frame AP by 0.17 (CRNN) and 0.22 (GBDT)**, and F1 at the tuned threshold by about 0.2. Accuracy hides almost all of this (0.955 → 0.929) because 91% of frames are background.
- The drop is not spread evenly across recordings. The median per-recording AP loss is small (CRNN 0.010, Wilcoxon p = 0.026, n = 19; GBDT 0.028, p = 4×10⁻⁶, all 19 recordings worse), but three large recordings lose far more: CRNN c 0.155, b 0.152, q 0.164 (GBDT 0.180, 0.147, 0.152), while a, d and f barely change. Weighted by frames, per-recording AP falls 0.803 → 0.733 for CRNN and 0.705 → 0.615 for GBDT, which is about 40% of the pooled gap. The rest of the pooled drop appears to come from scores being less comparable across recordings, though this is not a formal decomposition. Why c, b and q lose so much is untested. Per-recording score normalisation (`src/recalibrate.py`) made pooled results worse, so that fix is rejected; this does not by itself prove what the leaky model learns. Figure: `outputs/figures/per_recording_crnn.png`.
- Pseudo-subject clustering (`src/pseudo_subjects.py`: background-noise spectrum + level, Ward clustering) recovers the true recordings only partly (k = 19: purity 0.71, ARI 0.32), and P2-pseudo removes only about half of the gap. It is not fully blind: annotations decide which frames count as background. Grouping should use real recording IDs wherever they exist.

## 3. Cross-dataset transfer (O3)

| Train → test | GBDT AP | CRNN AP | CRNN event F1 |
|---|---|---|---|
| D1 → D2 (new device, new subjects) | 0.589 [0.375, 0.816] | 0.679 [0.496, 0.831] | 0.523 |
| D2 → D1 | 0.413 [0.310, 0.533] | 0.580 [0.495, 0.621] | 0.281 |

The raw AP match with holding out a D1 recording (CRNN 0.679 vs 0.675) is misleading, because AP depends on prevalence: 17.7% of D2 frames are positive against 9.3% in D1. AP relative to prevalence is 3.8× on D2 vs 7.2× on D1 for CRNN, and ROC-AUC is 0.892 vs 0.921, so the CRNN probably does lose something on D2. GBDT ROC-AUC is unchanged (0.841 vs 0.842). The D2 CI is wide (5 sessions), and device, subject and labelling-convention effects cannot be separated here. CRNN beats GBDT on AP in every protocol; D2 → D1 is weaker, and D2 has only 5 training sessions.

## 4. Generalisation methods (O4)

**Device augmentation** (`src/augment.py`: random spectral tilt, band limit, coloured noise at 5–30 dB SNR; 2 extra copies per clip; SpecAugment time masks):

| | AP (no aug → aug) | F1 at tuned threshold | event F1 |
|---|---|---|---|
| CRNN, D1 recording held out | 0.675 → 0.615 | 0.551 → **0.596** | 0.511 → **0.564** |
| CRNN, D1 → D2 | 0.679 → 0.575 | 0.514 → 0.445 | 0.523 → 0.524 |
| GBDT, D1 recording held out | 0.517 → 0.535 | 0.457 → 0.496 | 0.451 → 0.475 |
| GBDT, D1 → D2 | 0.589 → 0.509 | 0.422 → 0.301 | 0.450 → 0.421 |

The result is mixed and comes from one seed. On D1 with recordings held out, CRNN F1 and event F1 rise while pooled AP falls, and the AP CIs overlap heavily (per-recording AP is nearly unchanged, 0.784 → 0.779). On D1 → D2 the point estimates are lower for AP in both models, also with overlapping CIs. So augmentation shows no demonstrated benefit for transfer to the D2 device, but these runs cannot establish that it harms it either. Multi-seed runs are needed to settle this.

**Event post-processing** (`src/postproc.py`). The original defaults (50 ms merge gap, 20 ms minimum length) fuse back-to-back sounds and drop short ones: in D1, 41% of gaps between events are under 50 ms and 25% of events are under 20 ms. The P1 CRNN, for example, had event precision 0.83 but recall only 0.48. The threshold, smoothing, merge gap, minimum length and a new valley-split option are now tuned leave-one-recording-out (the recording being scored never influences its own settings). The "default" column uses one median threshold across folds, so it differs slightly from section 2 (0.555 vs 0.511). Counting error is reported per whole recording (events/min), which is the clinically relevant number.

| CRNN unless noted | event F1 default → tuned | tuned event P / R | median rate error per recording, default → tuned | Spearman (rate) |
|---|---|---|---|---|
| D1 random split (P1) | 0.602 → **0.698** | 0.76 / 0.64 | 54% → 40% | 0.71 → 0.80 |
| D1 blind pseudo-groups | 0.578 → **0.675** | 0.69 / 0.66 | 54% → 41% | 0.71 → 0.79 |
| D1 recording held out (P2) | 0.555 → **0.627** | 0.63 / 0.63 | 58% → 42% | 0.69 → 0.71 |
| D1 recording held out, GBDT | 0.472 → **0.523** | 0.53 / 0.51 | 65% → 56% | 0.48 → 0.39 |
| D1 → D2 (P3) | 0.523 → **0.523** | 0.40 / 0.74 | 44% → 44% | 0.68 → 0.68 |
| D2 → D1 (P3) | 0.281 → **0.507** | 0.67 / 0.41 | 82% → 47% | 0.58 → 0.68 |

With recordings held out, tuning lifts CRNN event F1 from 0.555 to 0.627 and balances precision and recall (0.81/0.42 → 0.63/0.63). The median error in events/min per recording falls from 58% to 42%. On D1 the settings chosen almost every time are no median smoothing and a valley split (dip ≥ 0.1), applied after the usual 50 ms merge. The split separates back-to-back sounds that the merge had fused. On D2 the defaults are already optimal (its events are longer), so tuning changes nothing there. For GBDT D1 → D2, settings chosen on the other 6 D2 recordings transfer slightly worse (0.450 → 0.436). For the cross-dataset rows, tuning uses *other labelled recordings of the target dataset*, so that is light target-site calibration, not zero-shot transfer. Even after tuning, the per-recording rate error (about 40%) is too large for clinical counting. That is the main open problem.

## 5. What this means for the proposal
- **O1 mostly done.** The random-split inflation is measured with our own CRNN (accuracy 0.955). This is not a replication of Ficek et al.'s model (97.7%), and our implementation and metric definitions may differ.
- **O2 done, and better than planned.** Real recording IDs were found in the file names. Pseudo-groups are kept as the "blind" comparison, and they recover only about half the leakage.
- **O3 done.** D1 → D2 and the reverse are both measured. The CIs are wide (5 D2 sessions), which is a stated limitation.
- **O4 partly done.** Device augmentation shows no demonstrated cross-device benefit. Post-processing tuning gives the largest event-level gain on D1. Still to do: the pretrained encoder on GPU (`colab/finetune_hubert.ipynb`, smoke-tested only with a tiny random model, never yet run with the real weights) and multi-seed runs.
- Headline for the report: *"A random clip split overstates pooled frame AP by 0.17 (CRNN) to 0.22 (GBDT) on this dataset; with recordings held out, CRNN AP is 0.68 [0.64, 0.78]. External AP on D2 is 0.68 [0.50, 0.83], but D2's higher prevalence means this is not directly comparable."*

## 6. Limitations
- There is one training seed per experiment, and run-to-run noise was not measured, so small differences (including all augmentation effects) may be noise.
- D1 recordings are very unequal in size (2 to 427 clips), so pooled metrics are dominated by recordings a, c and q.
- D1 is short 2-second clips, and events/min per clip may not reflect a true motility rate. How the clips were selected was not checked.
- The two datasets use different annotation conventions (event length, type codes), which caps cross-dataset event F1 whatever model is used.
- Within-D1, "recording" = letter is inferred from the file structure. It is very likely one volunteer per letter, but this is not documented by the dataset authors.
