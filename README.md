# Generalizable AI for Automated Bowel-Sound Detection

**A leakage-controlled comparison of classical, deep and pretrained audio models**

Akhilan S K (MD24B001) and Nithilarasu A P (MD24B025) · MD5001 AI in Medicine · IIT Madras · 2026

This repository contains the code, result tables and figures for our course project. The project detects bowel sounds in abdominal audio, one 10 ms frame at a time. It compares five models under leak-free evaluation and tests them zero-shot on a second recording device.

> **Correction (December 2026).** Phases 1–3 group the Kaggle clips by the *number* in each file name (`12_c.wav` → `12`). The *letter* (`c`) is what identifies the source recording; the evidence is in [phase4/README.md](phase4/README.md). Grouping by number does not keep a recording out of both train and test, so the phase 1–3 "grouped" and "leak-free" results below are **not** leak-free. By letter, 321 of 321 official test clips (100%) come from recordings that are also in training. Phase 4 repeats the leakage study grouped by letter: CRNN frame AP falls from 0.849 (random split) to 0.675 (recording held out). Phase 3 was re-run by letter on a Kaggle GPU in December 2026 (`phase3.py --group_by letter`, now the default; `--group_by number` reproduces the earlier run), and the key results below come from its version 5, which also removes subject `q` (see the next note); version 4 is in `phase3/results/v4_all_letters/`. The phase 1–2 results and the earlier phase 3 run (`phase3/results/v3_number_grouped/`) are still grouped by number. The final course report (November 2026) uses the number-grouped phase 3 results, including "427 recordings" (the number of distinct file-name numbers; there are 19 recordings), so the same correction applies to it.

> **Prior work and duplicates (19 December 2026).** S. Biswas independently reported the same split leakage on this dataset, with a full leave-one-subject-out benchmark: "Data leakage in bowel sound detection: a subject-independent benchmark of four detectors" (submitted to IEEE EMBC 2027; code and splits [github.com/tuggypetu/bowel-sound-benchmark](https://github.com/tuggypetu/bowel-sound-benchmark), doi:10.5281/zenodo.25120319). That work reports that the dataset authors confirmed the letter is the first letter of the subject code, and that subject **q duplicates subject b**. We checked this: all 119 `q` clips match a `b` clip (waveform correlation ≥ 0.9999). In phase 3 version 4 and phase 4, GroupKFold(5) over the 19 letters put `b` and `q` in the same test fold, so no test clip had its copy in training. Two smaller effects remained: the inner 15% validation split used to pick thresholds can separate `b` from `q`, and `b`'s audio counts twice in pooled metrics and in the recording-level bootstrap, so CIs were somewhat narrow. Phase 3 version 5 (`--drop_letters q`, now the default) removes `q`; the key results below come from it.

![Study design](figures/study_design.png)

## Key results (phase 3 re-run with each subject held out and duplicate subject q removed, December 2026)

| Finding | Number |
| --- | --- |
| Official test clips that come from recordings also used in training | 282 of 321 (88%) by number; 321 of 321 (100%) by letter |
| Event F1, subject held out (grouped 5-fold, Warsaw, 18 subjects): CNN14 · CRNN · HuBERT · LightGBM | 0.655 · 0.633 · 0.570 · 0.543 |
| Inflation from a random (leaky) split, event F1: LightGBM · HuBERT · CRNN · CNN14 | +0.171 · +0.116 · +0.087 · +0.071 |
| Zero-shot event F1 on a new device (Oldenburg): CNN14 · HuBERT · CRNN · LightGBM | 0.732 · 0.693 · 0.605 · 0.463 |
| Same, threshold calibrated for event F1 on each recording's first 2 min: CNN14 · HuBERT · CRNN · LightGBM | 0.770 · 0.763 · 0.762 · 0.732 |
| Frame AUROC on the new device, all four models | 0.765–0.815 |
| Recall for sounds shorter than 15 ms (all models) | 0.48–0.53 |
| YAMNet (1 s windows) probe, event F1 (phase 2, grouped by number) | 0.17–0.31 |

The calibrated row is scored on the audio after the first 2 minutes; zero-shot on that same audio is 0.730 · 0.690 · 0.598 · 0.460 (same model order). Details: [phase3/results/NOTES.md](phase3/results/NOTES.md) and [phase3/results/calibration/NOTES.md](phase3/results/calibration/NOTES.md).

The take-home message: learned features transfer to a new device better than decision thresholds do. Choosing the threshold on 2 minutes of labelled audio from the new device closes most of the gap between models.

## Repository layout

```
phase1/   LightGBM vs CRNN, leakage audit, grouped CV (CPU)       train_bowel.py + results/
phase2/   YAMNet probe, CRNN, CRNN+YAMNet fusion (CPU)            train_phase2.py + results/
phase3/   LightGBM, CRNN, CNN14, HuBERT; CIs; external test;      phase3.py + make_figs.py + results/
          leave-one-subject-out adaptation; error analysis (GPU)
          calibrate.py: per-device threshold calibration on Oldenburg -> results/calibration/NOTES.md
          results/v3_number_grouped/: the earlier run grouped by file-name number (leaky)
phase4/   leakage study grouped by recording letter; cross-dataset;  src/ pipeline + RESULTS.md + results/
          device augmentation; event post-processing (CPU)
figures/  study design figure
```

Each `results/` folder has the CSV tables used in the report. The `NOTES` file in each folder gives the run settings and a summary.

## Data (not included)

The audio is not redistributed here. Download it from the original sources and respect their licences:

- **Warsaw/Poznań (internal):** Kaggle dataset `robertnowak/bowel-sounds` (Ficek et al., *Sensors* 2021, doi:10.3390/s21227602). CC BY-NC 4.0, so non-commercial use only.
- **Oldenburg (external):** figshare doi:10.6084/m9.figshare.28595741 (Mansour et al.). CC BY 4.0. `phase3.py` downloads the 7 recordings from figshare automatically.

## How to run

The scripts were run as Kaggle notebooks: Phases 1–2 on CPU, Phase 3 on a Tesla T4 GPU, and the calibration on CPU.

```bash
pip install -r requirements.txt

# Phase 1: LightGBM vs CRNN, official and grouped splits (CPU, about 10 h)
python phase1/train_bowel.py --data /path/to/bowel-sounds --out out/phase1

# Phase 2: YAMNet (TensorFlow SavedModel from Kaggle Models google/yamnet) vs CRNN vs fusion (CPU, about 6 h)
python phase2/train_phase2.py --data /path/to/bowel-sounds --yamnet /path/to/yamnet --epochs 20 --seeds 1 --out out/phase2

# Phase 3: all models, 3 seeds, external test and adaptation (GPU, about 5 h); groups by recording letter by default
python phase3/phase3.py --data /path/to/bowel-sounds --out out/phase3

# Per-device threshold calibration on the saved Oldenburg predictions (CPU, about 6 min)
python phase3/calibrate.py --pred out/phase3 --old out/oldenburg --out out/calibration

# Re-draw the Phase 3 figures from the CSVs in phase3/results
python phase3/make_figs.py
```

Every script has a `--quick` flag for a short smoke test.

## Method in brief

- **Labels:** 200 frames of 10 ms per 2 s clip. A frame is positive if it overlaps an annotated sound (9.3% positive overall).
- **Splits:** GroupKFold by recording, i.e. the file-name letter (phase 3 re-run and phase 4). Phases 1–2 and the earlier phase 3 run grouped by the file-name number, which is not the recording (see the correction above). The official split and a random split are reported for comparison. The threshold and best epoch are chosen on a 15% grouped validation slice of the training data only.
- **Models:**
  - LightGBM on 321 log-mel and context features.
  - CRNN (4 conv blocks + BiGRU).
  - YAMNet (frozen, 0.96 s windows).
  - CNN14 (PANNs, AudioSet). Pooling is changed to frequency-only so all 200 frames are kept.
  - HuBERT-base (speech, 20 ms frames, upsampled).
- **Metrics:**
  - Event F1 with one-to-one matching (primary).
  - Frame F1 and AUROC.
  - Recording-level bootstrap 95% CIs (1,000 resamples) and paired differences.
  - External test: segment F1 and false alarms per minute as well.

## Licence

The code is released under the MIT licence (see `LICENSE`). The datasets keep their own licences, listed above.

## Acknowledgements

We thank the authors of both public datasets. An AI assistant (Claude, Anthropic) helped write code, run analyses and draft documentation.
