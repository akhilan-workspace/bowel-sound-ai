# Phase 4: leakage study grouped by recording letter (CPU)

Phases 1–3 grouped the Kaggle clips by the **number** in the file name (`12_c.wav` → `12`). This phase groups them by the **letter** (`12_c.wav` → recording `c`), which is what identifies the source recording. (Later confirmed: the letter is the first letter of the subject code, and subject `q` duplicates subject `b`; see the note in the top-level README.) Evidence:

- There are 19 letters, matching the 19 volunteers. Each letter's numbers run 0…n−1 without gaps.
- Each letter uses one annotation style. Recordings a, b, d, e, f, g and n are untyped; the others are typed.
- Clips per letter are not monotone (c 427 > a 350 > b 120), so the letter cannot be a within-recording index.
- Clusters built from the audio alone (background noise spectrum + level) share information with the letters (AMI 0.58) and none with the numbers (AMI 0.008).

Under this reading, all 321 test clips of the official split come from recordings that are also in its training set. The dataset authors have not documented the mapping, so treat this as strong inference, not ground truth.

See [RESULTS.md](RESULTS.md) for all numbers, CIs and caveats. In short (CRNN, frame AP):

| Protocol | AP [95% CI, recording bootstrap] |
|---|---|
| Random clip split | 0.849 [0.792, 0.873] |
| Recording (letter) held out | 0.675 [0.637, 0.782] |
| Train D1 → test D2 (Oldenburg) | 0.679 [0.496, 0.831], but D2 prevalence is 17.7% vs 9.3%, so the AP values aren't comparable |

## Layout
```
src/            pipeline: datasets.py (letter = recording), experiment.py (random | pseudo | subject protocols,
                --test-data for cross-dataset, --aug), stats.py, postproc.py, summarize.py, ssl_model.py (HuBERT) ...
scripts/        run_d1.sh (P1/P2 on D1), run_d2.sh (P3 + augmentation)
notebooks/      finetune_hubert.ipynb (GPU; not yet run)
results/        metrics.json per experiment, tables, figures (scripts write to outputs/; copied here)
```

## Run (from this folder, CPU)
```bash
pip install -r requirements.txt
# put D1 in data/raw/kaggle/data/ and D2 in data/raw/figshare/ (see notebooks/finetune_hubert.ipynb cell 2)
python -m src.audit --data kaggle
python -m src.pseudo_subjects --data kaggle --k 19
bash scripts/run_d1.sh && bash scripts/run_d2.sh
python -m src.recording_ci && python -m src.postproc && python -m src.summarize
```
On a 16-core CPU the whole run takes about 4–5 h. One seed per experiment.
