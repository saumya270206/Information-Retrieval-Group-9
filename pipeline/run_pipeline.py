"""End-to-end pipeline: claims -> evidence -> style-robust verifiers -> fusion -> test_predictions.csv.

Stages (run from the repository root; each stage skips work whose outputs already exist):
  retrieve   R-A evidence for train/dev/test (BM25 + bge-small dense, RRF, MiniLM rerank)  -> data/retrieved/
  verify     train the verifiers and write dev/test logits (GPU; the Kaggle script runs the same commands)
             -> outputs/neural_verification_v2/
  select     choose the verifier system on test-like Dev-A (pipeline/verifier_select.py --select)
  confirm    ONCE: Dev-B look, freeze the fusion model            (pipeline/verifier_select.py --confirm)
  predict    frozen model + test logits -> predictions/test_predictions_v2.csv (index,claim,verdict; test order)
  score      ONCE: official scorer evaluate_t3.py with the test gold labels -> pipeline/results/test_score.txt

  python pipeline/run_pipeline.py --stages retrieve verify select confirm predict
  python pipeline/run_pipeline.py --stages score         # only after the system is frozen; refuses a second run
"""
import argparse, json, os, pickle, subprocess, sys

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "pipeline"))
from verifier_select import RES, V2_DIR, load_system  # noqa: E402
from train_fusion import LABELS, predict_with_offsets, proba_ordered  # noqa: E402  (path set by verifier_select)

PRED = os.environ.get("PIPELINE_PRED", os.path.join(ROOT, "predictions", "test_predictions_v2.csv"))  # override only for tests
LOCK = os.path.join(RES, "TEST_SCORED.lock")
PY = sys.executable
TRAIN = [PY, "member4/src/m4_final_runs.py", "--mode", "final", "--out_dir", "outputs/neural_verification_v2",
         "--lowercase", "--epochs", "2"]
LARGE = ["--model", "V2L", "--lr", "1e-5", "--batch_size", "4", "--accum", "8", "--style_norm"]
# verifier runs (the same list, in the same order, as member4/kaggle/run_v2.sh)
RUNS = [
    LARGE + ["--k", "0", "--seed", "1", "--max_len", "128"],
    LARGE + ["--k", "3", "--seed", "1"],
    ["--model", "V2", "--k", "0", "--seed", "1", "--max_len", "128", "--styled_dev"],
    ["--model", "V2", "--k", "3", "--seed", "1", "--styled_dev"],
    ["--model", "V2", "--style_norm", "--k", "0", "--seed", "1", "--max_len", "128"],
    ["--model", "V2", "--style_norm", "--k", "3", "--seed", "1"],
    LARGE + ["--k", "0", "--seed", "2", "--max_len", "128"],
]


def run(cmd):
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def run_dir(args):
    g = {f: args[i + 1] for i, f in enumerate(args[:-1]) if f.startswith("--") and not args[i + 1].startswith("--")}
    return (f"final_{g.get('--model', 'V2')}_k{g['--k']}_seed{g['--seed']}_lc" + ("_sn" if "--style_norm" in args else ""))


def stage_retrieve():
    if all(os.path.exists(os.path.join(ROOT, "data", "retrieved", f"{s}_rerank.json")) for s in ["train", "val", "test"]):
        print("retrieve: data/retrieved/{train,val,test}_rerank.json present, skipping")
        return
    run([PY, "-m", "src.retrieve", "--corpus_dir", "data/evidence_corpus"])


def stage_verify():
    for args in RUNS:
        if os.path.exists(os.path.join(V2_DIR, run_dir(args), "test_logits.csv")):
            print("verify: exists", run_dir(args))
            continue
        run(TRAIN + args)


def stage_predict(v2_dir=V2_DIR):
    frozen = pickle.load(open(os.path.join(RES, "frozen_model.pkl"), "rb"))
    chosen = frozen["chosen"]
    model, off, cols = frozen["models"][chosen]
    X, src = load_system(chosen, "test", v2_dir)
    test = json.load(open(os.path.join(ROOT, "data", "test_set_english_claim.json"), encoding="utf-8"))
    ids = [f"test_{i:05d}" for i in range(len(test))]
    X = X.loc[ids, cols].values.astype(float)
    assert not np.isnan(X).any()
    pred = predict_with_offsets(np.log(np.clip(proba_ordered(model, X), 1e-9, 1)), off)
    os.makedirs(os.path.dirname(PRED), exist_ok=True)
    pd.DataFrame({"index": range(len(test)), "claim": [c["claim"] for c in test], "verdict": pred}).to_csv(PRED, index=False)
    json.dump({"system": chosen, "offsets": off, "sources": src, "label_counts": pd.Series(pred).value_counts().to_dict()},
              open(PRED.replace(".csv", "_meta.json"), "w"), indent=2)
    print(f"predict: {PRED} ({len(pred)} rows, system {chosen}); {pd.Series(pred).value_counts().to_dict()}")


def stage_score():
    if os.path.exists(LOCK):
        raise SystemExit(f"test already scored for the v2 system ({LOCK}); see pipeline/results/test_score.txt")
    out = subprocess.run([PY, os.path.join(ROOT, "evaluate_t3.py"), "--gold",
                          os.path.join(ROOT, "data", "english_test_gold_labels.json"), "--pred", PRED],
                         capture_output=True, text=True, check=True).stdout
    open(os.path.join(RES, "test_score.txt"), "w").write(out)
    open(LOCK, "w").write("v2 system scored once with " + PRED + "\n")
    print(out)


STAGES = {"retrieve": stage_retrieve, "verify": stage_verify,
          "select": lambda: run([PY, "pipeline/verifier_select.py", "--select"]),
          "confirm": lambda: run([PY, "pipeline/verifier_select.py", "--confirm"]),
          "predict": lambda: stage_predict(ARGS.v2_dir), "score": stage_score}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", nargs="+", choices=list(STAGES), required=True)
    ap.add_argument("--v2_dir", default=V2_DIR)
    a = ARGS = ap.parse_args()
    if "score" in a.stages and len(a.stages) > 1:
        raise SystemExit("run --stages score on its own, after looking at the frozen system")
    for s in a.stages:
        STAGES[s]()
