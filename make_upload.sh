#!/usr/bin/env bash
# Package code + prepared data for Kaggle (skips .venv, PDFs, local runs).
# usage (from the project folder):  ./make_upload.sh
set -euo pipefail
PROJECT=$(basename "$PWD")
OUT="$HOME/Desktop/stair-upload.zip"
[ -f "stair/evaluate.py" ] || { echo "run this from the project folder"; exit 1; }
ls data/*/stair/train.jsonl >/dev/null 2>&1 || { echo "no prepared data yet: run make_dataset first"; exit 1; }
rm -f "$OUT"
cd ..
zip -rq "$OUT" "$PROJECT" \
  -x "$PROJECT/.venv/*" "$PROJECT/books/*" "$PROJECT/adapters/*" "$PROJECT/runs/*" \
     "$PROJECT/tests/_work/*" "*/__pycache__/*" "*.pyc" "*/.DS_Store"
echo "created $OUT ($(du -h "$OUT" | cut -f1)) -> upload it as a Kaggle dataset"
