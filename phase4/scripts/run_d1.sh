#!/usr/bin/env bash
# P1 (random clip split, as in the literature) vs P2 (grouped by recording letter / blind pseudo-subject) on D1.
set -e
for m in gbdt crnn; do
  for p in random subject pseudo; do
    python -m src.experiment --data kaggle --protocol $p --model $m
  done
done
