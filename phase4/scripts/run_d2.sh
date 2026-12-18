#!/usr/bin/env bash
# P3: train on all of D1 -> test on D2 (Figshare, other device/subjects), and the reverse. Then O4 (augmentation).
set -e
python -m src.audit --data figshare
for m in gbdt crnn; do
  python -m src.experiment --data kaggle   --test-data figshare --protocol subject --model $m
  python -m src.experiment --data figshare --test-data kaggle   --protocol subject --model $m
  python -m src.experiment --data kaggle   --test-data figshare --protocol subject --model $m --aug
  python -m src.experiment --data kaggle   --protocol subject --model $m --aug
done
python -m src.summarize
