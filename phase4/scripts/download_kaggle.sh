#!/usr/bin/env bash
# Downloads the Ficek/Nowak bowel-sounds dataset from Kaggle into data/raw.
# Setup once: kaggle.com -> Settings -> API -> "Create New Token", save kaggle.json to ~/.kaggle/ (Windows: C:\Users\<you>\.kaggle\)
set -e
mkdir -p data/raw
kaggle datasets download -d robertnowak/bowel-sounds -p data/raw --unzip
echo "Done. Next: python -m src.inspect_dataset --data data/raw"
