#!/usr/bin/env bash
# Full pipeline for the final system (hybrid retrieval + rerank + fine-tuned DeBERTa NLI).
set -e
python -m src.common --corpus data/evidence_corpus          # sanity-check corpus parsing
python -m src.retrieve --corpus_dir data/evidence_corpus    # retrieval for train/val/test
python -m src.train --evidence rerank --top_k 5 --out checkpoints/final
python -m src.predict --model_dir checkpoints/final --evidence rerank --top_k 5 \
       --predict_test --test_out test_predictions.csv --tag final
python evaluate_t3.py --gold data/val_claims_quantemp.json --pred predictions/dev_predictions.csv
echo "Now score test ONCE:  python evaluate_t3.py --gold data/english_test_gold_labels.json --pred test_predictions.csv"
