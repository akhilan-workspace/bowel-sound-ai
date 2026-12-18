# Per-device threshold calibration on Oldenburg

**Script:** `phase3/calibrate.py`. **Run:** Kaggle notebook `oldenburg-threshold-calibration`, version 1 (CPU, 346 s, 18 Dec 2026).
**Input:** the saved zero-shot Oldenburg predictions of `notebook98cfb36f44` version 3 (`ext_*_grouped_s*.npz`, the mean of the 5 Warsaw-trained fold models per seed) and `external.csv`. No retraining. These phase 3 models were grouped by file-name number (see the README correction); the experiment will be repeated on the letter-grouped run.

## Design
For each Oldenburg recording, model and seed, the first C seconds of labelled audio choose the threshold and the rest is evaluated:
- `zero_shot`: the transferred Warsaw threshold (median of the 5 fold thresholds), on the same evaluation audio.
- `calibrated`: threshold that maximises frame F1 on the calibration window (37-value grid 0.05-0.95, as in phase 3).
- `calibrated_event`: threshold that maximises event F1 (external metric) on the calibration window.
- `oracle`: threshold that maximises frame F1 on the evaluation audio itself (upper bound for the frame-F1 rule, not usable).

Events are scored with phase 3's external metric code. Annotated events starting inside the calibration window are excluded. C = 120 s is primary; 60 s and 300 s are a sensitivity check. Means are over 7 recordings, then mean and SD over 3 seeds. Paired columns compare each method with zero-shot over 21 recording x seed pairs.

Sanity check: rescoring zero-shot on whole recordings reproduces `external.csv` (max |difference| 0.0014 event F1, from float16 storage).

## Findings (C = 120 s)
- Calibrating for frame F1 lowers event F1 for CNN14 (0.753 to 0.606), HuBERT (0.731 to 0.574) and the CRNN (0.665 to 0.640). It picks low thresholds (0.09-0.40) that fragment events (57-72 false alarms per minute). The frame-F1 oracle is no better, so the criterion, not the 2-minute window, is the problem.
- Calibrating for event F1 raises event F1 for every model: CNN14 0.763, HuBERT 0.757, CRNN 0.745, LightGBM 0.719. Gains are largest for the weaker models (CRNN +0.080, better in 17 of 21 pairs; LightGBM +0.173, 18 of 21) and negligible for CNN14 (+0.010, 12 of 21). The spread between models shrinks from 0.21 to 0.04.
- 60 s and 300 s give the same pattern.
- Caveats: 7 recordings from 4 subjects; the SD reflects training seeds only; external precision uses the lenient phase 3 rule.

## Printed output (verbatim)
```
sanity: max |event F1 here - external.csv| = 0.0014
 model           method  event_f1_mean  event_f1_std  event_recall_mean  fa_per_min_mean  threshold_mean
 cnn14       calibrated         0.6058        0.0137             0.8627          69.1942          0.2548
 cnn14 calibrated_event         0.7632        0.0109             0.8715          38.0941          0.8298
 cnn14           oracle         0.6141        0.0131             0.8551          60.5691          0.2155
 cnn14        zero_shot         0.7528        0.0123             0.8752          44.1943          0.8417
  crnn       calibrated         0.6402        0.0099             0.8813          57.1993          0.1202
  crnn calibrated_event         0.7446        0.0127             0.8276          36.2641          0.5845
  crnn           oracle         0.6453        0.0006             0.8789          53.8225          0.1107
  crnn        zero_shot         0.6646        0.0167             0.6276          26.1331          0.8583
hubert       calibrated         0.5737        0.0134             0.8318          72.3615          0.3952
hubert calibrated_event         0.7571        0.0064             0.8475          34.2638          0.8917
hubert           oracle         0.6033        0.0034             0.8519          63.3781          0.3750
hubert        zero_shot         0.7307        0.0047             0.8824          47.1176          0.8583
  lgbm       calibrated         0.6031        0.0088             0.8449          60.3758          0.0929
  lgbm calibrated_event         0.7192        0.0112             0.7822          44.0111          0.3810
  lgbm           oracle         0.5967        0.0017             0.8468          60.6902          0.0929
  lgbm        zero_shot         0.5466        0.0205             0.5074          34.2123          0.6667
 calib_s  model           method  d_event_f1_mean  n_better  n  d_recall_mean  d_fa_per_min_mean
    60.0  cnn14       calibrated          -0.1406         0 21        -0.0185            23.2902
    60.0  cnn14 calibrated_event           0.0135        13 21        -0.0142            -7.6572
    60.0   crnn       calibrated          -0.0275        11 21         0.2400            35.5172
    60.0   crnn calibrated_event           0.0880        18 21         0.1724             9.2212
    60.0 hubert       calibrated          -0.1443         1 21        -0.0598            22.3437
    60.0 hubert calibrated_event           0.0256        13 21        -0.0392           -12.2114
    60.0   lgbm       calibrated           0.0527        12 21         0.3322            30.3418
    60.0   lgbm calibrated_event           0.1653        17 21         0.3006            17.7524
   120.0  cnn14       calibrated          -0.1470         0 21        -0.0125            24.9998
   120.0  cnn14 calibrated_event           0.0104        12 21        -0.0037            -6.1002
   120.0   crnn       calibrated          -0.0244         9 21         0.2536            31.0663
   120.0   crnn calibrated_event           0.0800        17 21         0.1999            10.1311
   120.0 hubert       calibrated          -0.1570         0 21        -0.0506            25.2439
   120.0 hubert calibrated_event           0.0264        12 21        -0.0349           -12.8538
   120.0   lgbm       calibrated           0.0565        11 21         0.3375            26.1636
   120.0   lgbm calibrated_event           0.1725        18 21         0.2748             9.7988
   300.0  cnn14       calibrated          -0.1323         1 21        -0.0036            18.0055
   300.0  cnn14 calibrated_event           0.0219        11 21        -0.0217            -9.3395
   300.0   crnn       calibrated          -0.0169        11 21         0.2384            19.5204
   300.0   crnn calibrated_event           0.0962        18 21         0.2187             9.8220
   300.0 hubert       calibrated          -0.1136         1 21        -0.0207            20.0571
   300.0 hubert calibrated_event           0.0251        12 21        -0.0512           -16.1380
   300.0   lgbm       calibrated           0.0465        10 21         0.3232            18.9435
   300.0   lgbm calibrated_event           0.1728        20 21         0.2843             9.7230
```
