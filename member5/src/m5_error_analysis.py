"""Member 5: error analysis of the fusion systems on Dev-A out-of-fold predictions (no Dev-B, no test labels).

Slices (all defined from claim text or label-free features only):
  style      PolitiFact house style: leading "says" or a double quote in the claim (test claims rarely have it)
  taxonomy   QuanTemp taxonomy (statistical / temporal / interval / comparison)
  numeric    alignment state of the claim vs its R-A top-3: no quantity / quantity but no aligned evidence /
             any MATCH / any CONFLICT
For each slice: n, macro-F1 and per-class F1 of F3 and of the other variants, plus the confusion matrix of F3.
Also reports the share of styled claims in train / dev / test claim TEXT (no test labels are read).

  python member5/src/m5_error_analysis.py      # needs member5/results/fusion_v2_dev_a_oof_predictions.csv
"""
import json, os, re, sys

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RES = os.path.join(ROOT, "member5", "results")
LABELS = ["True", "Conflicting", "False"]
STYLE = re.compile(r'^\s*says\b|"|“|”', re.I)


def is_styled(text):
    return bool(STYLE.search(text))


def claims(split):
    f = {"train": "train_claims_quantemp.json", "val": "val_claims_quantemp.json", "test": "test_set_english_claim.json"}
    d = json.load(open(os.path.join(ROOT, "data", f[split]), encoding="utf-8"))
    return pd.DataFrame({"claim_id": [f"{split}_{i:05d}" for i in range(len(d))], "claim": [c["claim"] for c in d]})


def numeric_state(r):
    if r.c_has_quantity == 0:
        return "no_quantity"
    if r.any_conflict > 0:
        return "conflict"
    if r.any_match > 0:
        return "match"
    return "quantity_unaligned"


def main():
    oof = pd.read_csv(os.path.join(RES, "fusion_v2_dev_a_oof_predictions.csv"))
    systems = [c for c in oof.columns if c not in ("claim_id", "label")]
    val = claims("val")
    num = pd.read_csv(os.path.join(ROOT, "member5", "features", "numeric_features_val_RA_top3.csv"))
    tax = pd.read_csv(os.path.join(ROOT, "member3", "splits", "dev_a.csv"))[["claim_id", "taxonomy"]]
    d = oof.merge(val, on="claim_id").merge(num, on="claim_id").merge(tax, on="claim_id")
    d["style"] = np.where(d.claim.map(is_styled), "styled", "plain")
    d["numeric"] = d.apply(numeric_state, axis=1)
    out = {"style_share": {s: float(claims(s).claim.map(is_styled).mean()) for s in ("train", "val", "test")},
           "slices": {}}
    rows = []
    for dim in ("style", "taxonomy", "numeric"):
        for val_, g in d.groupby(dim):
            r = {"slice": f"{dim}={val_}", "n": len(g),
                 "label_dist": {l: int((g.label == l).sum()) for l in LABELS}}
            for s in systems:
                r[f"{s}_macroF1"] = f1_score(g.label, g[s], labels=LABELS, average="macro", zero_division=0)
            pc = f1_score(g.label, g["F3"], labels=LABELS, average=None, zero_division=0)
            r.update({f"F3_F1_{l}": pc[i] for i, l in enumerate(LABELS)})
            r["F3_confusion_rows_gold"] = confusion_matrix(g.label, g["F3"], labels=LABELS).tolist()
            rows.append(r)
    out["slices"] = rows
    json.dump(out, open(os.path.join(RES, "fusion_v2_error_analysis.json"), "w"), indent=2, default=float)
    flat = pd.DataFrame([{k: v for k, v in r.items() if k not in ("label_dist", "F3_confusion_rows_gold")}
                         for r in rows]).round(4)
    flat.to_csv(os.path.join(RES, "fusion_v2_error_analysis.csv"), index=False)
    print("styled-claim share:", {k: round(v, 3) for k, v in out["style_share"].items()})
    cols = ["slice", "n"] + [c for c in flat.columns if c.endswith("_macroF1") and c.split("_macroF1")[0] in
                             ("F3", "F5", "B_sel", "B_gate", "C_agree")] + [f"F3_F1_{l}" for l in LABELS]
    print(flat[cols].to_string(index=False))


if __name__ == "__main__":
    main()
