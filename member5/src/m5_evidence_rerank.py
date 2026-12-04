"""Member 5, Experiment D: alignment-aware evidence selection, judged on Member 2's 100-claim pool.  CPU only.

Question: if the RA top-5 (MiniLM cross-encoder) is reordered using the STRUCTURED alignment verdicts of
src/numeric_reasoning.py (a claim quantity MATCHes or CONFLICTs with a passage quantity of the same property, or the
claim's year appears in the passage), do more SUPPORTS/REFUTES passages reach the top-3 that the verifier reads?
Raw number overlap is NOT used: a bare shared digit is not a relevance signal.

Fairness: we only reorder within RA's own top-5, and every RA top-5 passage is in the judged pool, so every passage
that can enter the top-3 is judged (no unjudged-as-irrelevant bias).  The bonus weight W is fixed a priori (1.0 CE
logit, about the typical gap between adjacent top-5 passages); other weights are a sensitivity check only.

  score(p) = CE(p) + W * [p aligns (MATCH or CONFLICT) with a claim quantity]  + W/2 * [claim year in p]

Labels are the pilot-100 judged labels (LLM-assisted, partly double-annotated, see member2/SUMMARY.md).

  python member5/src/m5_evidence_rerank.py
"""
import csv, glob, json, os, sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
from src.numeric_reasoning import CONFLICT, MATCH, claim_quantity_verdicts, parse_quantities  # noqa: E402

KEY = os.path.join(ROOT, "member2", "pilot_100_r3", "pool_key.json")
RERANK = os.path.join(ROOT, "data", "retrieved", "val_rerank.json")
OUT = os.path.join(ROOT, "member5", "results", "evidence_rerank_judged.json")
W_PRIMARY = 1.0
W_SENS = [0.25, 0.5, 1.0, 2.0, 4.0]
USEFUL = {"SUPPORTS", "REFUTES"}
LMAP = {"S": "SUPPORTS", "R": "REFUTES", "REL": "RELATED", "IRR": "IRRELEVANT", "I": "IRRELEVANT"}


def load_labels():
    lab = {}
    files = [os.path.join(ROOT, "member2", "pilot_100", "annotation_sheet_A_labelled.csv")] + \
        sorted(glob.glob(os.path.join(ROOT, "member2", "pilot_100_r*", "annotation_sheet_new_labelled.csv")))
    for f in files:
        for r in csv.DictReader(open(f, encoding="utf-8-sig")):
            l = str(r.get("label", "")).strip().upper()
            l = LMAP.get(l, l)
            if l in ("SUPPORTS", "REFUTES", "RELATED", "IRRELEVANT"):
                lab.setdefault(r["pid_key"], l)
    return lab


def alignment_flags(claim, passage):
    """(aligned, year_in_passage) from the structured parser; raw digit overlap is deliberately not used."""
    cq = parse_quantities(claim)
    pq = parse_quantities(passage, is_snippet=True)
    nonyear = [q for q in cq if q.unit != "year"]
    aligned = any(v in (MATCH, CONFLICT) for _, v, *_ in claim_quantity_verdicts(nonyear, pq)) if nonyear else False
    cy = {q.value for q in cq if q.unit == "year" and q.value is not None}
    py = {q.value for q in pq if q.unit == "year" and q.value is not None}
    return float(aligned), float(bool(cy & py))


def rerank(ce, aligned, year, w):
    s = np.asarray(ce, float) + w * np.asarray(aligned) + (w / 2) * np.asarray(year)
    return list(np.argsort(-s, kind="stable"))


def metrics(order_labels, k=3):
    top = order_labels[:k]
    rr = next((1.0 / (i + 1) for i, l in enumerate(order_labels) if l in USEFUL), 0.0)
    return {"supref_hit3": float(any(l in USEFUL for l in top)), "supref_n3": float(sum(l in USEFUL for l in top)),
            "refute_hit3": float("REFUTES" in top), "support_hit3": float("SUPPORTS" in top), "mrr5": rr}


def boot(a, b, n=10000, seed=0):
    d = np.asarray(a) - np.asarray(b)
    rng = np.random.default_rng(seed)
    bs = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return {"diff": float(d.mean()), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}


def main():
    key = json.load(open(KEY, encoding="utf-8"))
    labels = load_labels()
    ra = json.load(open(RERANK, encoding="utf-8"))
    per = {"RA": [], **{f"RA+align_w{w}": [] for w in W_SENS}}
    n_unjudged, n_changed, rows = 0, 0, []
    for cid, c in key["claims"].items():
        pid2key = {pid: p["pid_key"] for p in c["pool"] for pid in p["passage_ids"]}
        top5 = ra[c["row_index"]][:5]
        labs = []
        for p in top5:
            l = labels.get(pid2key.get(p["id"], ""), None)
            n_unjudged += l is None
            labs.append(l or "IRRELEVANT")
        flags = [alignment_flags(c["claim"], p["text"]) for p in top5]
        al, yr = [f[0] for f in flags], [f[1] for f in flags]
        ce = [p["score"] for p in top5]
        per["RA"].append(metrics(labs))
        for w in W_SENS:
            o = rerank(ce, al, yr, w)
            per[f"RA+align_w{w}"].append(metrics([labs[i] for i in o]))
            if w == W_PRIMARY and o[:3] != [0, 1, 2]:
                n_changed += 1
        rows.append({"claim_id": cid, "gold": c["gold_label"], "labels_top5": labs, "aligned": al, "year": yr})
    summary = {}
    for sysname, ms in per.items():
        summary[sysname] = {k: float(np.mean([m[k] for m in ms])) for k in ms[0]}
        if sysname != "RA":
            summary[sysname]["vs_RA"] = {k: boot([m[k] for m in ms], [m[k] for m in per["RA"]])
                                         for k in ("supref_hit3", "supref_n3", "refute_hit3", "mrr5")}
    res = {"n_claims": len(rows), "unjudged_in_RA_top5": n_unjudged, "W_primary": W_PRIMARY,
           "claims_with_changed_top3_at_W_primary": n_changed,
           "label_counts_RA_top5": {l: sum(r["labels_top5"].count(l) for r in rows)
                                    for l in ("SUPPORTS", "REFUTES", "RELATED", "IRRELEVANT")},
           "summary": summary, "note": "labels are LLM-assisted pilot labels; bootstrap over claims"}
    json.dump(res, open(OUT, "w"), indent=2)
    print(json.dumps({k: v for k, v in res.items() if k != "summary"}, indent=1))
    for s, v in summary.items():
        line = " ".join(f"{k}={v[k]:.3f}" for k in ("supref_hit3", "supref_n3", "refute_hit3", "support_hit3", "mrr5"))
        ci = v.get("vs_RA", {}).get("supref_n3")
        print(f"{s:16s} {line}" + (f"  d_n3={ci['diff']:+.3f} CI[{ci['ci95'][0]:+.3f},{ci['ci95'][1]:+.3f}]" if ci else ""))


if __name__ == "__main__":
    main()
