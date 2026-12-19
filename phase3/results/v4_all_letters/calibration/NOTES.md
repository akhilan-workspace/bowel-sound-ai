# Per-device threshold calibration on Oldenburg

> **Superseded (19 Dec 2026)** by version 5 in the parent folder, which removes subject `q` (a duplicate of `b`). Kept for reference.

**Script:** `phase3/calibrate.py`. **Run:** Kaggle notebook `phase3-letter-results-and-calibration`, version 1 (CPU, 350 s, 19 Dec 2026).
**Input:** the saved zero-shot Oldenburg predictions of `notebook98cfb36f44` version 4 (`ext_*_grouped_s*.npz`, the mean of the 5 Warsaw-trained fold models per seed, grouped by recording letter) and its `external.csv`. No retraining. The earlier run on the number-grouped models is in `../../v3_number_grouped/calibration/NOTES.md`.

## Design
For each Oldenburg recording, model and seed, the first C seconds of labelled audio choose the threshold and the rest is evaluated:
- `zero_shot`: the transferred Warsaw threshold (median of the 5 fold thresholds), on the same evaluation audio.
- `calibrated`: threshold that maximises frame F1 on the calibration window (37-value grid 0.05-0.95, as in phase 3).
- `calibrated_event`: threshold that maximises event F1 (external metric) on the calibration window.
- `oracle`: threshold that maximises frame F1 on the evaluation audio itself (upper bound for the frame-F1 rule, not usable).

Events are scored with phase 3's external metric code. Annotated events starting inside the calibration window are excluded. C = 120 s is primary; 60 s and 300 s are a sensitivity check. Means are over 7 recordings, then mean and SD over 3 seeds. Paired columns compare each method with zero-shot over 21 recording x seed pairs.

Sanity check: rescoring zero-shot on whole recordings reproduces `external.csv` (max |difference| 0.0028 event F1, from float16 storage).

## Findings (C = 120 s)
- Calibrating for event F1 raises event F1 for every model: CNN14 0.764, HuBERT 0.763, CRNN 0.748, LightGBM 0.728 (zero-shot on the same audio: 0.758, 0.738, 0.560, 0.397).
- The gain is largest for the models whose Warsaw threshold transferred worst: CRNN +0.188 (better in 19 of 21 pairs), LightGBM +0.331 (17 of 21). It is small for HuBERT (+0.025, 16 of 21) and negligible for CNN14 (+0.006, 9 of 21).
- The spread between models shrinks from 0.361 (zero-shot) to 0.036. The seed SD for CRNN falls from 0.097 to 0.019 and for LightGBM from 0.101 to 0.014.
- Calibrating for frame F1 picks low thresholds (mean 0.13-0.37) that fragment events (65-82 false alarms per minute). It lowers event F1 for CNN14 and HuBERT. The frame-F1 oracle is no better, so the criterion, not the 2-minute window, is the problem.
- 60 s and 300 s give the same pattern; with 300 s, event-F1 calibration beats zero-shot for LightGBM in 21 of 21 pairs and for CRNN in 20 of 21.
- Caveats: 7 recordings from 4 subjects; the SD reflects training seeds only; external precision uses the lenient phase 3 rule.

## Files
- `calibration_summary.csv`: per C, model and method, mean and SD over seeds of the recording means.
- `calibration_paired.csv`: each method minus zero-shot, over 21 recording x seed pairs.
- `calibration_per_recording.csv`: every recording, model, seed, C and method.
- `sanity_zero_shot_full.csv`: whole-recording zero-shot rescoring, compared with `external.csv`.

## Printed output (verbatim)
```
sanity: max |event F1 here - external.csv| = 0.0028
 model           method  event_f1_mean  event_f1_std  event_recall_mean  fa_per_min_mean  threshold_mean
 cnn14       calibrated         0.6083        0.0133             0.8752          68.8239          0.2786
 cnn14 calibrated_event         0.7641        0.0083             0.8605          37.3345          0.8119
 cnn14           oracle         0.6202        0.0229             0.8709          64.6019          0.2833
 cnn14        zero_shot         0.7580        0.0120             0.7946          32.9917          0.8750
  crnn       calibrated         0.6133        0.0418             0.8639          64.5418          0.1917
  crnn calibrated_event         0.7480        0.0189             0.8426          39.9294          0.6083
  crnn           oracle         0.6184        0.0414             0.8406          55.0348          0.1845
  crnn        zero_shot         0.5600        0.0972             0.5037          22.2213          0.8917
hubert       calibrated         0.5864        0.0188             0.8481          72.2386          0.3667
hubert calibrated_event         0.7633        0.0045             0.8404          30.1245          0.8714
hubert           oracle         0.5966        0.0020             0.8421          63.4458          0.3405
hubert        zero_shot         0.7379        0.0037             0.8072          32.6762          0.9000
  lgbm       calibrated         0.5551        0.0547             0.8412          81.5674          0.1262
  lgbm calibrated_event         0.7283        0.0141             0.8166          48.0902          0.3810
  lgbm           oracle         0.5638        0.0346             0.8378          71.6047          0.1345
  lgbm        zero_shot         0.3973        0.1005             0.3690          28.8097          0.7750
 calib_s  model           method  d_event_f1_mean  n_better  n  d_recall_mean  d_fa_per_min_mean
    60.0  cnn14       calibrated          -0.1446         2 21         0.0645            33.7914
    60.0  cnn14 calibrated_event           0.0123         9 21         0.0198             0.1887
    60.0   crnn       calibrated           0.0516        14 21         0.3287            41.8053
    60.0   crnn calibrated_event           0.1954        17 21         0.3231            18.4156
    60.0 hubert       calibrated          -0.1603         3 21         0.0120            38.2188
    60.0 hubert calibrated_event           0.0277        16 21         0.0156            -4.0126
    60.0   lgbm       calibrated           0.1412        14 21         0.4664            63.8848
    60.0   lgbm calibrated_event           0.3184        17 21         0.4214            18.3353
   120.0  cnn14       calibrated          -0.1497         2 21         0.0806            35.8323
   120.0  cnn14 calibrated_event           0.0062         9 21         0.0658             4.3428
   120.0   crnn       calibrated           0.0532        13 21         0.3603            42.3205
   120.0   crnn calibrated_event           0.1880        19 21         0.3389            17.7081
   120.0 hubert       calibrated          -0.1515         2 21         0.0408            39.5624
   120.0 hubert calibrated_event           0.0253        16 21         0.0332            -2.5517
   120.0   lgbm       calibrated           0.1578        14 21         0.4722            52.7576
   120.0   lgbm calibrated_event           0.3310        17 21         0.4476            19.2804
   300.0  cnn14       calibrated          -0.1381         2 21         0.0868            33.7488
   300.0  cnn14 calibrated_event           0.0166        10 21         0.0326            -1.3474
   300.0   crnn       calibrated           0.0650        14 21         0.3286            26.2770
   300.0   crnn calibrated_event           0.1914        20 21         0.3259            11.9718
   300.0 hubert       calibrated          -0.1231         3 21         0.0457            33.4573
   300.0 hubert calibrated_event           0.0265        15 21         0.0248            -4.1540
   300.0   lgbm       calibrated           0.1649        15 21         0.4609            40.1599
   300.0   lgbm calibrated_event           0.3440        21 21         0.4268            11.6940
```
