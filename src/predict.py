"""Predict dev (+ test), tune per-class logit offsets on dev, write CSVs and log results."""
import argparse, csv, json, os
import numpy as np, pandas as pd, torch
from sklearn.metrics import classification_report
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from src.common import L2I, LABELS, load_claims, load_evidence, macro_f1
from src.nli import predict_logits


def tune_bias(lg, y):
    best, bb = macro_f1(y, lg.argmax(1)), (0.0, 0.0)
    for bc in np.arange(-2, 2.01, 0.1):
        for bf in np.arange(-2, 2.01, 0.1):
            f = macro_f1(y, (lg + np.array([0, bc, bf])).argmax(1))
            if f > best + 1e-9:
                best, bb = f, (bc, bf)
    return np.array([0.0, *bb]), best


def write_csv(path, claims, pred_idx):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    pd.DataFrame({"index": range(len(claims)), "claim": claims,
                  "verdict": [LABELS[i] for i in pred_idx]}).to_csv(path, index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--evid_dir", default="data/retrieved")
    ap.add_argument("--evidence", default="rerank")
    ap.add_argument("--top_k", type=int, default=5)
    ap.add_argument("--max_len", type=int, default=384)
    ap.add_argument("--no_bias", action="store_true")
    ap.add_argument("--predict_test", action="store_true", help="only for the FINAL system")
    ap.add_argument("--dev_out", default="predictions/dev_predictions.csv")
    ap.add_argument("--test_out", default="test_predictions.csv")
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(a.model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(a.model_dir).float().to(device)
    lmap = json.load(open(f"{a.model_dir}/label_map.json")); order = [lmap[l] for l in LABELS]

    va = load_claims(a.data_dir, "val"); vc = [x["claim"] for x in va]
    y = np.array([L2I[x["label"]] for x in va])
    lg = predict_logits(model, tok, load_evidence(a.evid_dir, "val", a.evidence, len(va), a.top_k),
                        vc, order, a.max_len, 32, device)
    raw = macro_f1(y, lg.argmax(1))
    bias, tuned = (np.zeros(3), raw) if a.no_bias else tune_bias(lg, y)
    print(f"dev macro-F1 raw={raw:.4f}  with dev-tuned bias {bias.round(2).tolist()} = {tuned:.4f}")
    pred = (lg + bias).argmax(1)
    print(classification_report(y, pred, labels=[0, 1, 2], target_names=LABELS, digits=4, zero_division=0))
    tax = {}
    for t in sorted({x.get("taxonomy") for x in va if x.get("taxonomy")}):
        m = np.array([x.get("taxonomy") == t for x in va])
        tax[t] = round(float(macro_f1(y[m], pred[m])), 4)
    print("macro-F1 by taxonomy:", tax)
    write_csv(a.dev_out, vc, pred)

    os.makedirs("results", exist_ok=True)
    row = {"tag": a.tag or os.path.basename(a.model_dir.rstrip("/")), "evidence": a.evidence,
           "top_k": a.top_k, "dev_f1_raw": round(raw, 4), "dev_f1_tuned": round(tuned, 4),
           "bias": bias.round(2).tolist()}
    new = not os.path.exists("results/results.csv")
    with open("results/results.csv", "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)

    if a.predict_test:
        te = load_claims(a.data_dir, "test"); tc = [x["claim"] for x in te]
        tl = predict_logits(model, tok, load_evidence(a.evid_dir, "test", a.evidence, len(te), a.top_k),
                            tc, order, a.max_len, 32, device)
        write_csv(a.test_out, tc, (tl + bias).argmax(1))
        print(f"wrote {a.test_out} ({len(tc)} rows). Score it ONCE with evaluate_t3.py.")


if __name__ == "__main__":
    main()