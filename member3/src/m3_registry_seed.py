"""Task 3: seed experiment_registry.csv from results/results.csv and recompute
per-class metrics + confusion matrices from the saved dev prediction files."""
import json, os, sys
import pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from m3_common import LABELS, load_claims
from evaluate import load_pred, metrics

REPO, DATA = sys.argv[1], sys.argv[2]
PRED = {"final": "predictions/dev_predictions.csv", "deberta_none": "predictions/dev_none.csv",
        "deberta_bm25": "predictions/dev_bm25.csv", "deberta_hybrid": "predictions/dev_hybrid.csv",
        "v2l4": "predictions/dev_v2l4.csv"}
RETR = {"none": "none", "rerank": "R-A", "bm25": "BM25", "hybrid": "HYBRID", "v2l4_numdedup": "v2l4"}
MODEL = lambda t: "TF-IDF + logistic regression" if t.startswith("tfidf") else "microsoft DeBERTa-v3-base-mnli-fever-anli (NLI head reused)"
HP = {"deberta": "3 ep, AdamW lr 2e-5, wd 0.01, warmup 10%, bs 8x4, fp16, clip 1.0, sqrt-inv-freq class weights, epoch picked on FULL dev",
      "tfidf": "see src/baseline.py"}
c = load_claims(DATA, "val")
gold = pd.DataFrame([{k: v for k, v in x.items() if not k.startswith("_")} for x in c])
res = pd.read_csv(f"{REPO}/results/results.csv"); rows = []
for i, r in res.iterrows():
    row = {"experiment_id": f"EXP-{i+1:03d}", "tag": r.tag, "owner": "baseline team (pre-plan; Saumya Singh built pipeline)",
           "split_version": "official-dev (val_claims_quantemp.json, n=3084) - pre-grouped-splits",
           "retrieval": RETR.get(r.evidence, r.evidence), "model": MODEL(r.tag), "seed": 42 if not r.tag.startswith("tfidf") else "",
           "top_k": r.top_k if r.evidence != "none" else 0,
           "hyperparameters": HP["tfidf" if r.tag.startswith("tfidf") else "deberta"],
           "dev_macro_f1_raw_reported": r.dev_f1_raw, "dev_macro_f1_tuned_reported": r.dev_f1_tuned,
           "class_offsets_[Cf,F]": r.bias if isinstance(r.bias, str) else ""}
    p = PRED.get(r.tag)
    if p:
        m = metrics(*[load_pred(f"{REPO}/{p}", "val", gold)[k] for k in ("label", "pred")])
        row.update({"macro_f1_recomputed": round(m["macro_f1"], 4), "prediction_file": p,
                    "confusion_matrix_[True,False,Conflicting]": json.dumps(m["confusion_matrix"])})
        for l in LABELS: row.update({f"{l}_P": round(m["per_class"][l]["precision"], 4), f"{l}_R": round(m["per_class"][l]["recall"], 4), f"{l}_F1": round(m["per_class"][l]["f1"], 4)})
        ok = abs(m["macro_f1"] - (r.dev_f1_tuned if pd.notna(r.dev_f1_tuned) else r.dev_f1_raw)) < 5e-4
        row["matches_reported_tuned_f1"] = ok
    else:
        row["notes"] = "no prediction file saved; per-class/confusion not recoverable"
    row["notes"] = (row.get("notes", "") + " | dev scores optimistic: epoch+offsets chosen on full dev").strip(" |")
    rows.append(row)
rows.append({"experiment_id": "EXP-008", "tag": "final_test", "owner": "baseline team (pre-plan)", "split_version": "official test",
             "retrieval": "R-A", "model": MODEL("final"), "seed": 42, "top_k": 5, "dev_macro_f1_raw_reported": "", "dev_macro_f1_tuned_reported": "",
             "prediction_file": "test_predictions.csv", "notes": "test macro-F1 0.5365 REPORTED in README (per-class F1 T .4808/F .7710/C .3577); not recomputed - english_test_gold_labels.json not available here. Test already used once: do not re-score."})
pd.DataFrame(rows).to_csv("results/experiment_registry.csv", index=False)
d = pd.DataFrame(rows); print(d[["experiment_id", "tag", "retrieval", "dev_macro_f1_tuned_reported", "macro_f1_recomputed", "matches_reported_tuned_f1"]].to_string(index=False))
