# Bowel-sound (abdominal audio) datasets

Found by web search on 21 Sep 2026. There are few public datasets in this area. The Kaggle set is the one most papers benchmark on, so start there.

## Publicly downloadable

| # | Dataset | What's inside | Link |
|---|---------|---------------|------|
| 1 | **Bowel Sounds (Ficek / Nowak et al., 2021)**, the main one | 1,606 WAV clips of 2 s each, 44.1 kHz / 24-bit, from 19 volunteers. Recorded with a piezo contact microphone on a Tascam DR-10CH. Experts annotated time-stamped events (single burst, double burst, burst-continuous, long digestive, mechanical-like, continuous random, and non-bowel). 1,283 clips contain events and 323 have none. Ethics approval: Poznań Univ. of Medical Sciences. | https://www.kaggle.com/datasets/robertnowak/bowel-sounds |
| 2 | **Figshare: Bowel sound pattern recordings (4 subjects)** | WAV recordings labelled with 5 pattern classes: SB, MB, CRS, HS and NONE. Used by the AI4HealthUOL benchmark. | https://doi.org/10.6084/m9.figshare.28595741.v1 |
| 3 | **Figshare: "Bowel Sounds Audio Files"** | An audio collection. The page blocked automated access, so check the licence and size yourself. | https://figshare.com/articles/media/Bowel_Sounds_Audio_Files/25772346 |
| 4 | **Zenodo 7728659: "Non-invasive detection of bowel sounds in real-life settings using spectrogram zeros and autoencoding"** | This record goes with a paper on real-life bowel-sound detection. The page rate-limited my request, so confirm whether it holds data, code or both. | https://zenodo.org/records/7728659 |

## Code and benchmarks that use this data

- **AI4HealthUOL / bowel-sound-classification** (MIT licence): benchmarks tabular features, CNNs and pretrained audio models. Repo: https://github.com/AI4HealthUOL/bowel-sound-classification/ · Paper: https://pmc.ncbi.nlm.nih.gov/articles/PMC12758754/
- **Deep learning-based detection of bowel sound events in continuous recordings** (Sci. Reports, 2026). Uses dataset #1. Paper: https://www.nature.com/articles/s41598-026-47018-3 · Code: https://zenodo.org/records/19202274
- **BowelRCNN**: region-based CNN for bowel-sound auscultation. https://arxiv.org/html/2504.08659v1
- **Self-attention + self-supervised pre-training for bowel sound recognition** (PLOS One). https://journals.plos.org/plosone/article?id=10.1371%2Fjournal.pone.0311503
- **AuscultaBase**: body-sound foundation-model benchmark. It includes dataset #1 as a "count bowel sounds" task. https://arxiv.org/html/2411.07547v1
- **Automated segmentation & annotation of bowel sounds** (SonicGuard wearable, 83 subjects). The data does not appear to be public. https://arxiv.org/abs/2603.07215
- Older review/method paper: https://link.springer.com/article/10.1186/s12938-021-00969-2

## Notes
- Check each dataset's licence before you publish results or redistribute the data.
- These datasets are small, with 4 to 19 subjects. Always split train and test **by subject**. The code here does this by default. A random clip-level split inflates the scores.
- "Bowel movement identification" in these datasets means detecting and classifying **bowel-sound events** (a proxy for GI motility). It does not mean detecting defecation.
