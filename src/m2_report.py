"""Member 2 / Task 3 deliverables: retrieval_experiments.csv + retrieval_metrics.json, with the R-B selection rule.  CPU only.

    python -m src.m2_report --metrics member2/pilot_100_r1/judged_metrics.json --out_dir member2/deliverables

R-B selection rule (from the team plan), applied to the ALL group against the baseline R-A (system 'RA'):
  a candidate replaces R-A only if support-or-refute Recall@5 IMPROVES and Refutation Recall@5 does NOT decrease.
  A tie keeps R-A.  Proxy MRR is reported but never used for the decision.
A candidate whose top-5 contains unjudged passages (judged5 < 1) is flagged 'incomplete' and not eligible.
A comparison on fewer than --min_rel judged supporting/refuting passages is flagged 'underpowered'.
"""
import argparse, csv, json, os

COLS = ["group", "system", "n_claims", "support_recall5", "refute_recall5", "supref_recall5",
        "support_hit5", "refute_hit5", "supref_hit5", "mrr", "judged5"]


def decide(base, cand, min_rel, eps=1e-9):
    if cand.get("judged5") is not None and cand["judged5"] < 1 - eps:
        return "incomplete (unjudged passages in top-5)", False
    sb, sc = base.get("supref_recall5"), cand.get("supref_recall5")
    rb, rc = base.get("refute_recall5"), cand.get("refute_recall5")
    if sb is None or sc is None:
        return "no judged support/refute passages", False
    ref_ok = (rb is None or rc is None) or rc >= rb - eps
    better = sc > sb + eps
    note = []
    if min(base.get("supref_recall5_n") or 0, cand.get("supref_recall5_n") or 0) < min_rel:
        note.append("underpowered")
    if better and ref_ok:
        return "R-B wins" + (" (" + ", ".join(note) + ")" if note else ""), True
    why = "support-or-refute not improved" if not better else "refutation recall decreased"
    return "keep R-A: " + why + (" (" + ", ".join(note) + ")" if note else ""), False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", default="member2/pilot_100_r1/judged_metrics.json")
    ap.add_argument("--baseline", default="RA")
    ap.add_argument("--exclude", nargs="*", default=["BM25", "HYBRID", "v2l4", "RA"],
                    help="systems not treated as R-B candidates (v2l4 is judged separately via --include v2l4 if wanted)")
    ap.add_argument("--include", nargs="*", default=[], help="extra candidates removed from --exclude, e.g. v2l4")
    ap.add_argument("--min_rel", type=int, default=30, help="min #claims with a judged relevant passage for 'powered'")
    ap.add_argument("--out_dir", default="member2/deliverables")
    ap.add_argument("--bootstrap", default=None, help="bootstrap.json from m2_bootstrap")
    a = ap.parse_args()
    res = json.load(open(a.metrics, encoding="utf-8"))
    rows = res["metrics"]
    boot = json.load(open(a.bootstrap, encoding="utf-8")) if a.bootstrap else None
    skip = set(a.exclude) - set(a.include)
    by = {(r["group"], r["system"]): r for r in rows}
    out = {"source": a.metrics, "baseline": a.baseline, "rule": "R-B replaces R-A only if support-or-refute Recall@5 improves "
           "and Refutation Recall@5 does not decrease; tie keeps R-A; proxy MRR never decides", "decisions": {}, "label_counts": res.get("label_counts")}
    for (g, s), r in by.items():
        if g != "ALL" or s in skip or s == a.baseline:
            continue
        d, win = decide(by[("ALL", a.baseline)], r, a.min_rel)
        if win and boot:
            b = boot.get("results", {}).get("supref", {}).get(s)
            if b is None:
                d += " [no bootstrap CI]"
            elif not b["ci_excludes_0"]:
                d = d.replace("R-B wins", "nominal win, not distinguishable from R-A")
        out["decisions"][s] = {"decision": d, "wins": win}
    if "numeric_boost_check_RA_vs_v2l4" in res:
        out["numeric_boost_check_RA_vs_v2l4"] = res["numeric_boost_check_RA_vs_v2l4"]
    out["metrics"] = rows
    os.makedirs(a.out_dir, exist_ok=True)
    json.dump(out, open(os.path.join(a.out_dir, "retrieval_metrics.json"), "w"), indent=1)
    with open(os.path.join(a.out_dir, "retrieval_experiments.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(COLS + ["decision_vs_" + a.baseline])
        for r in rows:
            dec = out["decisions"].get(r["system"], {}).get("decision", "") if r["group"] == "ALL" else ""
            w.writerow([r.get(c) for c in COLS] + [dec])
    for s, d in out["decisions"].items():
        print(f"{s:12s} -> {d['decision']}")
    print(f"-> {a.out_dir}/retrieval_experiments.csv , retrieval_metrics.json")


if __name__ == "__main__":
    main()
