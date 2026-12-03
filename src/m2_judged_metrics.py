"""Member 2 / Task 2 (step 2): judged retrieval metrics from the filled annotation sheet(s).  CPU only.

    python -m src.m2_judged_metrics --key member2/pilot/pool_key.json \
        --sheet_a member2/pilot/annotation_sheet_A.csv [--sheet_b member2/pilot/annotation_sheet_B.csv] \
        [--final member2/pilot/adjudicated.csv] --out_dir member2/pilot

Labels: SUPPORTS, REFUTES, RELATED, IRRELEVANT (short forms S/R/REL/IRR accepted).
Final labels = --final (adjudicated, same columns) if given, else sheet A.
If sheet_b is given, Cohen's kappa is computed on the double-annotated passages (A vs B).

Per system and per group (ALL, True, False, Conflicting) it reports, over the pool-judged passages:
  support_recall5 / refute_recall5 / supref_recall5 : mean over claims that have >=1 such passage in the pool of
        (#such passages in system top-5) / (#such passages in the whole pool)   [pooled recall]
  support_hit5 / refute_hit5 / supref_hit5 : share of those claims with >=1 such passage in top-5
  mrr : mean reciprocal rank of the first SUPPORTS-or-REFUTES passage (0 if none in top-5)
  judged5 : share of top-5 passages that carry a valid label
Also the key question: refuting/supporting passages found by RA (rerank) in its top-5 but NOT by v2l4, and vice versa.
Pooled recall is relative to the pool (4 systems), not to the whole corpus: state this in the report.
"""
import argparse, csv, json, os
from collections import Counter, defaultdict

MAP = {"SUPPORTS": "SUPPORTS", "SUPPORT": "SUPPORTS", "S": "SUPPORTS", "REFUTES": "REFUTES", "REFUTE": "REFUTES",
       "R": "REFUTES", "RELATED": "RELATED", "REL": "RELATED", "IRRELEVANT": "IRRELEVANT", "IRR": "IRRELEVANT", "I": "IRRELEVANT"}
GROUPS = ["ALL", "True", "False", "Conflicting"]


def read_labels(path):
    out = {}
    for r in csv.DictReader(open(path, encoding="utf-8-sig")):
        l = MAP.get(str(r.get("label", "")).strip().upper())
        if l:
            out[r["pid_key"]] = l
    return out


def cohen_kappa(a, b):
    keys = sorted(set(a) & set(b))
    if not keys:
        return None, 0
    n = len(keys)
    po = sum(a[k] == b[k] for k in keys) / n
    ca, cb = Counter(a[k] for k in keys), Counter(b[k] for k in keys)
    pe = sum(ca[l] * cb[l] for l in set(ca) | set(cb)) / (n * n)
    return (1.0 if pe == 1 else (po - pe) / (1 - pe)), n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", default="member2/pilot/pool_key.json")
    ap.add_argument("--sheet_a", default="member2/pilot/annotation_sheet_A.csv")
    ap.add_argument("--more", nargs="*", default=[], help="extra labelled sheets (e.g. from m2_extend_pool)")
    ap.add_argument("--sheet_b", default=None)
    ap.add_argument("--final", default=None)
    ap.add_argument("--out_dir", default="member2/pilot")
    a = ap.parse_args()
    key = json.load(open(a.key, encoding="utf-8"))
    la = read_labels(a.sheet_a)
    for extra in a.more:
        la.update(read_labels(extra))
    lb = read_labels(a.sheet_b) if a.sheet_b else {}
    labels = dict(la)
    if a.final:
        labels.update(read_labels(a.final))   # adjudicated labels override
    systems, K = list(key["systems"]), key["k"]

    if not labels:
        raise SystemExit("No valid labels found in the sheet(s): fill the `label` column first.")
    res = {"n_labeled": len(labels), "label_counts": dict(Counter(labels.values()))}
    if lb:
        kap, n = cohen_kappa(la, lb)
        res["kappa_A_vs_B"] = {"kappa": kap, "n_passages": n}
        print(f"Cohen's kappa A vs B = {kap if kap is None else round(kap, 3)} on {n} passages")

    # per system, per claim top-K lists of pid_keys
    topk = {s: {} for s in systems}
    for cid, c in key["claims"].items():
        for p in c["pool"]:
            for h in p["hits"]:
                if h["rank"] <= K:
                    topk[h["system"]].setdefault(cid, []).append((h["rank"], p["pid_key"]))
    for s in systems:
        for cid in topk[s]:
            topk[s][cid] = [k for _, k in sorted(topk[s][cid])]

    def lab(k):
        return labels.get(k)

    rows, per_claim = [], defaultdict(dict)
    for g in GROUPS:
        cids = [c for c, v in key["claims"].items() if g == "ALL" or v["gold_label"] == g]
        for s in systems:
            acc = defaultdict(list)
            for cid in cids:
                pool = [p["pid_key"] for p in key["claims"][cid]["pool"]]
                top = topk[s].get(cid, [])
                for name, want in (("support", {"SUPPORTS"}), ("refute", {"REFUTES"}), ("supref", {"SUPPORTS", "REFUTES"})):
                    rel = [k for k in pool if lab(k) in want]
                    if rel:
                        got = [k for k in top if lab(k) in want]
                        acc[f"{name}_recall5"].append(len(got) / len(rel))
                        acc[f"{name}_hit5"].append(1.0 if got else 0.0)
                rr = next((1 / r for r, k in enumerate(top, 1) if lab(k) in ("SUPPORTS", "REFUTES")), 0.0)
                acc["mrr"].append(rr)
                acc["judged5"].append(sum(lab(k) is not None for k in top) / max(1, len(top)))
            row = {"group": g, "system": s, "n_claims": len(cids)}
            for m, v in acc.items():
                row[m] = round(sum(v) / len(v), 4) if v else None
                row[m + "_n"] = len(v)
            rows.append(row)
    res["metrics"] = rows

    # ---- key question: does the numeric boost (v2l4) lose refuting evidence that RA (rerank) found?
    if "RA" in systems and "v2l4" in systems:
        kq = {}
        for g in GROUPS:
            cnt = Counter()
            for cid, c in key["claims"].items():
                if g != "ALL" and c["gold_label"] != g:
                    continue
                for cls in ("REFUTES", "SUPPORTS"):
                    ra = {k for k in topk["RA"].get(cid, []) if lab(k) == cls}
                    v2 = {k for k in topk["v2l4"].get(cid, []) if lab(k) == cls}
                    cnt[f"{cls}_in_RA_only"] += len(ra - v2)
                    cnt[f"{cls}_in_v2l4_only"] += len(v2 - ra)
                    cnt[f"{cls}_in_both"] += len(ra & v2)
                    if cls == "REFUTES":
                        cnt["claims_losing_all_refutes_under_v2l4"] += int(bool(ra) and not v2)
                        cnt["claims_gaining_first_refute_under_v2l4"] += int(bool(v2) and not ra)
            kq[g] = dict(cnt)
        res["numeric_boost_check_RA_vs_v2l4"] = kq

    os.makedirs(a.out_dir, exist_ok=True)
    json.dump(res, open(os.path.join(a.out_dir, "judged_metrics.json"), "w"), indent=1)
    cols = ["group", "system", "n_claims", "support_recall5", "refute_recall5", "supref_recall5",
            "support_hit5", "refute_hit5", "supref_hit5", "mrr", "judged5", "supref_recall5_n", "refute_recall5_n"]
    with open(os.path.join(a.out_dir, "judged_metrics.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(cols)
        for r in rows:
            w.writerow([r.get(c) for c in cols])
    print(f"labeled passages: {len(labels)} {res['label_counts']}")
    for r in rows:
        print(f"{r['group']:12s}{r['system']:7s} n={r['n_claims']:3d} supRec={r.get('support_recall5')} "
              f"refRec={r.get('refute_recall5')} s|rRec={r.get('supref_recall5')} MRR={r.get('mrr')} judged={r.get('judged5')}")
    if "numeric_boost_check_RA_vs_v2l4" in res:
        print("\nRA vs v2l4 (REFUTES/SUPPORTS found by one system's top-5 but not the other):")
        for g, v in res["numeric_boost_check_RA_vs_v2l4"].items():
            print(f"  {g:12s}", {k: x for k, x in v.items() if x})
    print(f"-> {a.out_dir}/judged_metrics.json , judged_metrics.csv")


if __name__ == "__main__":
    main()
