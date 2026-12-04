"""Member 5: do the numerical rules behave the same on data they were not developed on?  (no labels are read)

The parser/alignment rules were developed by inspecting train_fit sentences.  If they were fitted to those
sentences, their firing rates would drift on other splits.  This script reports, for each subset, how often each
rule fires (claims with a quantity, unit mix, MATCH/CONFLICT/UNKNOWN per claim-passage pair over R-A top-3,
and the reason a candidate CONFLICT was blocked), so train_fit can be compared with train_holdout and dev_a.

dev_b is deliberately NOT included: it stays untouched until the one-time fusion confirmation.
Labels are never read (only claim text, retrieved passages and the split membership).

Optionally writes a seeded random sample of dev_a MATCH/CONFLICT decisions for BLIND human labelling
(columns ok_human left empty).  It must be labelled by someone and only used to REPORT precision, not to tune.

  python member5/src/m5_rule_stability.py                         # -> member5/results/rule_stability.csv
  python member5/src/m5_rule_stability.py --sample_out member5/results/blind_precision_sample_dev_a.csv
"""
import argparse, collections, csv, json, os, random, sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
from src.common import load_claims  # noqa: E402
from src.numeric_reasoning import (__version__, align, claim_quantity_verdicts, parse_quantities,  # noqa: E402
                                   CONFLICT, MATCH)

SUBSETS = ("train_fit", "train_holdout", "dev_a")            # never dev_b
SPLIT_OF = {"train_fit": "train", "train_holdout": "train", "dev_a": "val"}


def subset_rows(path):
    out = collections.defaultdict(list)
    for r in csv.DictReader(open(path, encoding="utf-8")):
        if r["subset"] in SUBSETS:                               # the label column is not read
            out[r["subset"]].append(int(r["row_index"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", default=os.path.join(ROOT, "member3", "splits", "claim_groups.csv"))
    ap.add_argument("--top_k", type=int, default=3)
    ap.add_argument("--out", default=os.path.join(ROOT, "member5", "results", "rule_stability.csv"))
    ap.add_argument("--sample_out", default=None)
    ap.add_argument("--sample_n", type=int, default=60)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()

    rows_by_subset = subset_rows(a.groups)
    data = {}
    for split in ("train", "val"):
        data[split] = (load_claims(os.path.join(ROOT, "data"), split),
                       json.load(open(os.path.join(ROOT, "data", "retrieved", f"{split}_rerank.json"), encoding="utf-8")))
    stats, sample_pool = {}, []
    for sub in SUBSETS:
        claims, evid = data[SPLIT_OF[sub]]
        c = collections.Counter()
        for i in rows_by_subset[sub]:
            cqs = parse_quantities(claims[i]["claim"])
            nonyear = [q for q in cqs if q.unit != "year"]
            c["claims"] += 1
            c["claims_with_quantity"] += bool(nonyear)
            for q in nonyear:
                c["unit:" + q.unit] += 1
                c["quantities"] += 1
            for e in evid[i][:a.top_k]:
                pqs = parse_quantities(e["text"], is_snippet=True)
                for cq, label, pq, al in claim_quantity_verdicts(nonyear, pqs):
                    c["pairs"] += 1
                    c["verdict:" + label] += 1
                    if sub == "dev_a" and label in (MATCH, CONFLICT):
                        sample_pool.append((f"val_{i:05d}", claims[i]["claim"], cq, e, pq, label, al))
                # why candidate conflicts are blocked (pairwise, before passage-level aggregation)
                for cq in nonyear:
                    for pq in pqs:
                        r = align(cq, pq).reason
                        if r in ("weak_context_for_conflict", "period_unknown_for_conflict", "head_mismatch",
                                 "implausible_ratio", "label_not_compared_for_conflict", "value_different"):
                            c["pairwise:" + r] += 1
        stats[sub] = c

    keys = sorted({k for c in stats.values() for k in c if k not in ("claims", "quantities", "pairs")})
    out_rows = []
    for k in ["claims", "quantities", "pairs"] + keys:
        row = {"statistic": k}
        for sub in SUBSETS:
            c = stats[sub]
            if k in ("claims", "quantities", "pairs"):
                row[sub] = c[k]
            elif k == "claims_with_quantity":
                row[sub] = round(c[k] / c["claims"], 4)
            elif k.startswith("unit:"):
                row[sub] = round(c[k] / max(c["quantities"], 1), 4)
            elif k.startswith("verdict:"):
                row[sub] = round(c[k] / max(c["pairs"], 1), 4)
            else:                                                  # pairwise reasons per quantity pair-candidate
                row[sub] = round(c[k] / max(c["pairs"], 1), 4)
        row["max_abs_diff_vs_train_fit"] = (round(max(abs(row[s] - row["train_fit"]) for s in SUBSETS), 4)
                                            if k not in ("claims", "quantities", "pairs") else "")
        out_rows.append(row)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["statistic", *SUBSETS, "max_abs_diff_vs_train_fit"])
        w.writeheader()
        w.writerows(out_rows)
    print(f"parser {__version__}; wrote {a.out}")
    for r in out_rows:
        print(f"  {r['statistic']:42s} " + "  ".join(f"{r[s]!s:>9}" for s in SUBSETS) + f"   {r['max_abs_diff_vs_train_fit']}")

    if a.sample_out:
        rnd = random.Random(a.seed)
        by = {MATCH: [x for x in sample_pool if x[5] == MATCH], CONFLICT: [x for x in sample_pool if x[5] == CONFLICT]}
        pick = rnd.sample(by[MATCH], min(a.sample_n // 2, len(by[MATCH]))) + \
            rnd.sample(by[CONFLICT], min(a.sample_n // 2, len(by[CONFLICT])))
        rnd.shuffle(pick)
        with open(a.sample_out, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["sample_id", "claim_id", "claim", "claim_quantity", "passage_id", "passage_window",
                        "passage_quantity", "system_verdict", "ok_human"])
            for n, (cid, claim, cq, e, pq, label, al) in enumerate(pick):
                txt = e["text"]
                win = txt[max(0, pq.start - 150):pq.end + 150]
                w.writerow([n, cid, claim, cq.text, e["id"], win, pq.text, label, ""])
        print(f"wrote {len(pick)} blind-labelling rows to {a.sample_out} (seed {a.seed}); fill ok_human with 1/0")


if __name__ == "__main__":
    main()
