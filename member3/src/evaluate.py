"""Task 4: macro-F1, per-class P/R/F1, confusion matrix, taxonomy and year analysis,
with claim-ID alignment validation.  Builds on evaluate_t3.py's label normalisation.
Pred CSV needs `verdict` and either `claim_id` or `index` (0..N-1 = row in the gold file)."""
import argparse, json, os, re, sys
import numpy as np, pandas as pd
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix, f1_score
sys.path.insert(0, os.path.dirname(__file__))
from m3_common import LABELS, norm_label, load_claims, claim_id

YEAR = re.compile(r"\b(?:1[5-9]\d\d|20\d\d)\b")

def load_pred(path, split, gold):
    p = pd.read_csv(path)
    if "claim_id" not in p:
        assert "index" in p, "pred needs claim_id or index"
        p["claim_id"] = [claim_id(split, int(i)) for i in p["index"]]
    errs = []
    if p.claim_id.duplicated().any(): errs.append("duplicate claim_ids")
    if set(p.claim_id) != set(gold.claim_id):
        errs.append(f"claim_id set differs from gold (missing {len(set(gold.claim_id)-set(p.claim_id))}, extra {len(set(p.claim_id)-set(gold.claim_id))})")
    if "claim" in p:   # text alignment check when the prediction file carries claims
        m = gold.set_index("claim_id")["claim"]
        from m3_common import normalize_text
        exact = [(i, c) for i, c in zip(p.claim_id, p["claim"]) if str(c).strip() != m.get(i)]
        # tolerate CSV round-trip differences (whitespace/newlines/unicode forms); fail on real text differences
        real = [(i, c) for i, c in exact if normalize_text(c) != normalize_text(m.get(i))]
        for i, c in exact:
            print(f"[align] {'REAL MISMATCH' if (i, c) in real else 'whitespace/unicode-only diff'} at {i}:\n  pred: {str(c)[:150]!r}\n  gold: {str(m.get(i))[:150]!r}")
        if real: errs.append(f"{len(real)} rows whose claim text != gold claim at that claim_id")
    if errs: raise SystemExit("ALIGNMENT FAILED: " + "; ".join(errs))
    p["pred"] = [norm_label(v) for v in p["verdict"]]
    bad = sorted(set(p.pred) - set(LABELS))
    assert not bad, f"unknown labels {bad}"
    return gold.merge(p[["claim_id", "pred"]], on="claim_id", validate="1:1")

def metrics(y, yh):
    pr, rc, f1, sup = precision_recall_fscore_support(y, yh, labels=LABELS, zero_division=0)
    return {"macro_f1": float(f1_score(y, yh, labels=LABELS, average="macro", zero_division=0)),
            "accuracy": float(np.mean(np.array(y) == np.array(yh))),
            "per_class": {l: {"precision": float(pr[i]), "recall": float(rc[i]), "f1": float(f1[i]), "support": int(sup[i])} for i, l in enumerate(LABELS)},
            "confusion_matrix": confusion_matrix(y, yh, labels=LABELS).tolist(), "n": len(y)}

def evaluate(df):
    out = {"labels_order": LABELS, "overall": metrics(df.label, df.pred), "by_taxonomy": {}, "by_year": {}}
    for t, d in df.groupby("taxonomy"): out["by_taxonomy"][t] = metrics(d.label, d.pred)
    # year-containing claims are reported SEPARATELY from the Temporal taxonomy
    has = df.claim.str.contains(YEAR)
    for name, d in (("has_year", df[has]), ("no_year", df[~has])): out["by_year"][name] = metrics(d.label, d.pred)
    tm = df.taxonomy == "temporal"
    out["year_vs_temporal"] = {"year&temporal": int((has & tm).sum()), "year&not_temporal": int((has & ~tm).sum()),
                               "no_year&temporal": int((~has & tm).sum())}
    return out

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True); ap.add_argument("--split", default="val")
    ap.add_argument("--pred", required=True); ap.add_argument("--subset", help="split csv (claim_id) to restrict to, e.g. splits/dev_a.csv")
    ap.add_argument("--out_json"); a = ap.parse_args()
    c = load_claims(a.data_dir, a.split)
    gold = pd.DataFrame([{k: v for k, v in x.items() if not k.startswith("_")} for x in c])
    df = load_pred(a.pred, a.split, gold)
    if a.subset: df = df[df.claim_id.isin(set(pd.read_csv(a.subset).claim_id))]
    r = evaluate(df)
    o = r["overall"]; print(f"n={o['n']}  Macro-F1={o['macro_f1']:.4f}  acc={o['accuracy']:.4f}")
    for l in LABELS: print(f"  {l:12s} P={o['per_class'][l]['precision']:.4f} R={o['per_class'][l]['recall']:.4f} F1={o['per_class'][l]['f1']:.4f}")
    print("confusion (rows gold, cols pred)", LABELS, o["confusion_matrix"])
    for t, m in r["by_taxonomy"].items(): print(f"  taxonomy {t:12s} n={m['n']:5d} macroF1={m['macro_f1']:.4f}")
    for t, m in r["by_year"].items(): print(f"  {t:12s} n={m['n']:5d} macroF1={m['macro_f1']:.4f}")
    if a.out_json: json.dump(r, open(a.out_json, "w"), indent=1)