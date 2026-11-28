#!/usr/bin/env bash
# Dev-only ablations: what does each retrieval component add?  (test is NOT touched)
set -e
python -m src.baseline --evidence none
python -m src.baseline --evidence rerank
for MODE in none bm25 hybrid rerank; do
  python -m src.train --evidence $MODE --top_k 5 --out checkpoints/$MODE
  python -m src.predict --model_dir checkpoints/$MODE --evidence $MODE --top_k 5 \
         --dev_out predictions/dev_$MODE.csv --tag deberta_$MODE
done
cat results/results.csv
