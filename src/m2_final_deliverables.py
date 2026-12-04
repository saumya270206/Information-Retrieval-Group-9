import argparse, csv, json, os
from src.m2_report import decide

COLS = ["table", "group", "system", "n_claims", "support_recall5", "refute_recall5", "supref_recall5",
        "support_hit5", "refute_hit5", "supref_hit5", "mrr", "judged5", "supref_recall5_n", "refute_recall5_n"]

NOTES = ["Single labeller, blind to system identity and gold verdict; labels are not adjudicated by a human.",
         "Pooled recall is relative to the judged pool, not the whole corpus.",
         "Bootstrap intervals (paired, over claims) cover claim sampling only, not labelling error.",
         "Tables are separate claim sets and pools; numbers must not be mixed across tables.",
         "subset50 is a subset of the 100-claim pilot; R2 and R3 are not independent of it.",
         "A candidate whose support-or-refute interval includes 0 is reported as a nominal win, not distinguishable from R-A."]


def spec(s):
    name, rest = s.split("=", 1)
    m, _, b = rest.partition(":")
    return name, m, (b or None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", nargs="+", required=True)
    ap.add_argument("--extra", nargs="*", default=[])
    ap.add_argument("--baseline", default="RA")
    ap.add_argument("--exclude", nargs="*", default=["BM25", "RA", "R3minilm_ce"])
    ap.add_argument("--min_rel", type=int, default=30)
    ap.add_argument("--out_dir", default="member2/deliverables")
    a = ap.parse_args()
    out = {"baseline": a.baseline,
           "rule": "R-B replaces R-A only if support-or-refute Recall@5 improves and Refutation Recall@5 does not decrease; a tie keeps R-A; proxy MRR never decides",
           "r_b_files": "none shipped: no candidate improves support-or-refute recall@5 with a bootstrap interval that excludes 0",
           "notes": NOTES, "tables": {}, "extra": {}}
    rows = []
    for s in a.table:
        name, mp, bp = spec(s)
        res = json.load(open(mp, encoding="utf-8"))
        boot = json.load(open(bp, encoding="utf-8")) if bp else None
        by = {(r["group"], r["system"]): r for r in res["metrics"]}
        dec = {}
        for (g, sysname), r in by.items():
            if g != "ALL" or sysname == a.baseline or sysname in a.exclude:
                continue
            d, win = decide(by[("ALL", a.baseline)], r, a.min_rel)
            if win and boot:
                b = boot.get("results", {}).get("supref", {}).get(sysname)
                if b is None:
                    d += " [no bootstrap CI]"
                elif not b["ci_excludes_0"]:
                    d = d.replace("R-B wins", "nominal win, not distinguishable from R-A")
            dec[sysname] = d
        out["tables"][name] = {"source": mp, "bootstrap": bp, "n_claims": by[("ALL", a.baseline)]["n_claims"],
                               "label_counts": res.get("label_counts"), "decisions": dec,
                               "metrics": res["metrics"], "bootstrap_results": boot["results"] if boot else None}
        for r in res["metrics"]:
            d = dec.get(r["system"], "") if r["group"] == "ALL" else ""
            rows.append([name] + [r.get(c) for c in COLS[1:]] + [d])
        print(name, {k: v[:60] for k, v in dec.items()})
    for s in a.extra:
        name, path = s.split("=", 1)
        out["extra"][name] = json.load(open(path, encoding="utf-8"))
    os.makedirs(a.out_dir, exist_ok=True)
    json.dump(out, open(os.path.join(a.out_dir, "retrieval_metrics.json"), "w"), indent=1)
    with open(os.path.join(a.out_dir, "retrieval_experiments.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLS + ["decision_vs_" + a.baseline])
        w.writerows(rows)
    print("->", a.out_dir)


if __name__ == "__main__":
    main()
