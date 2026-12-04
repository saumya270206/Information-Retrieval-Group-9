"""Final test predictions with the FROZEN fusion model, and the one-time test scoring.

Step 1 (no labels):  python member5/src/predict_final.py --predict
   needs  member5/results/fusion_frozen_model.pkl            (train_fusion.py --confirm)
          outputs/neural_verification_final/*/test_logits.csv (Kaggle run)
          member5/features/numeric_features_test_RA_top3.csv  (m5_features.py --split test --allow_test)
          member3/nli_features/nli_features_test_RA_top3.csv  (only if the chosen config uses NLI)
   writes predictions/test_predictions.csv  (index,claim,verdict; same order as test_set_english_claim.json)

Step 2 (ONCE):       python member5/src/predict_final.py --score
   runs the official scorer (evaluate_t3.py) against data/english_test_gold_labels.json, saves its output to
   member5/results/test_score.txt and writes a lock file; a second call refuses to run.
"""
import argparse, json, os, pickle, subprocess, sys

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "member5", "src"))
from train_fusion import LABELS, load_inputs, predict_with_offsets, proba_ordered  # noqa: E402

PRED = os.path.join(ROOT, "predictions", "test_predictions.csv")
LOCK = os.path.join(ROOT, "member5", "results", "TEST_SCORED.lock")


def predict():
    frozen = pickle.load(open(os.path.join(ROOT, "member5", "results", "fusion_frozen_model.pkl"), "rb"))
    chosen = frozen["chosen"]
    model, off, inputs = frozen["models"][chosen]
    blocks, sources = load_inputs("test")
    missing = [b for b in inputs if b not in blocks]
    if missing:
        raise SystemExit(f"missing test inputs for {chosen}: {missing}")
    test = json.load(open(os.path.join(ROOT, "data", "test_set_english_claim.json"), encoding="utf-8"))
    ids = [f"test_{i:05d}" for i in range(len(test))]
    X = pd.concat([blocks[b].loc[ids] for b in inputs], axis=1).values.astype(float)
    assert not np.isnan(X).any(), "NaN in test inputs"
    pred = predict_with_offsets(np.log(np.clip(proba_ordered(model, X), 1e-9, 1)), off)
    os.makedirs(os.path.dirname(PRED), exist_ok=True)
    pd.DataFrame({"index": range(len(test)), "claim": [c["claim"] for c in test], "verdict": pred}).to_csv(PRED, index=False)
    json.dump({"config": chosen, "inputs": inputs, "offsets": off, "sources": {b: sources[b] for b in inputs},
               "label_counts": pd.Series(pred).value_counts().to_dict()},
              open(PRED.replace(".csv", "_meta.json"), "w"), indent=2)
    print(f"wrote {PRED} ({len(pred)} rows, config {chosen}); label counts {pd.Series(pred).value_counts().to_dict()}")


def score():
    if os.path.exists(LOCK):
        raise SystemExit(f"test already scored once ({LOCK}); see member5/results/test_score.txt")
    if not os.path.exists(PRED):
        raise SystemExit("run --predict first")
    out = subprocess.run([sys.executable, os.path.join(ROOT, "evaluate_t3.py"), "--gold",
                          os.path.join(ROOT, "data", "english_test_gold_labels.json"), "--pred", PRED],
                         capture_output=True, text=True, check=True).stdout
    open(os.path.join(ROOT, "member5", "results", "test_score.txt"), "w").write(out)
    open(LOCK, "w").write("test scored once with " + PRED + "\n")
    print(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--predict", action="store_true")
    g.add_argument("--score", action="store_true")
    a = ap.parse_args()
    predict() if a.predict else score()
