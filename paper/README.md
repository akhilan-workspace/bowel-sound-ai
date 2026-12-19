# Paper

**Thresholds, not features, limit cross-device bowel-sound detection: subject-grouped benchmarking, zero-shot transfer to a wearable sensor and two-minute threshold calibration**

Akhilan S K and Nithilarasu A P, IIT Madras. Submitted to *Biomedical Physics & Engineering Express* on 19 December 2026. It is under review and has not been peer reviewed yet.

- `bpex/main.pdf` is the submitted manuscript and `bpex/main.tex` is its source.
- `bpex/make_bpex.py` generates the numbers, tables and figures from `phase3/results`.
- `main.tex` in this folder is an earlier short conference-format draft, superseded by the version in `bpex/`.
- `make_numbers.py` writes the number macros. `bpex/make_bpex.py` also uses it.

## Rebuild
From `paper/bpex`:

```
python make_bpex.py ../../phase3/results --clips 1487 --subjects 18 --events 5335 --run "v5, q removed"
tectonic -X compile main.tex
```

The repository's MIT licence covers the code. It does not cover the manuscript text or PDF, whose copyright stays with the authors.
