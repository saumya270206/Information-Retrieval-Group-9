import argparse, json
from collections import Counter
from src.m2_judged_metrics import read_labels

ap = argparse.ArgumentParser()
ap.add_argument("--key", required=True)
ap.add_argument("--sheet_a", required=True)
ap.add_argument("--more", nargs="*", default=[])
ap.add_argument("--a", default="HYBRID")
ap.add_argument("--b", default="RA")
ap.add_argument("--out", default=None)
x = ap.parse_args()
key = json.load(open(x.key, encoding="utf-8"))
lab = read_labels(x.sheet_a)
for p in x.more:
    lab.update(read_labels(p))
K = key["k"]
res = {}
for g in ("ALL", "True", "False", "Conflicting"):
    c = Counter()
    for cid, cl in key["claims"].items():
        if g != "ALL" and cl["gold_label"] != g:
            continue
        top = {x.a: set(), x.b: set()}
        for p in cl["pool"]:
            for h in p["hits"]:
                if h["system"] in top and h["rank"] <= K and lab.get(p["pid_key"]) in ("SUPPORTS", "REFUTES"):
                    top[h["system"]].add((p["pid_key"], lab[p["pid_key"]]))
        a_only, b_only, both = top[x.a] - top[x.b], top[x.b] - top[x.a], top[x.a] & top[x.b]
        c["claims"] += 1
        c[f"{x.a}_only"] += len(a_only)
        c[f"{x.b}_only"] += len(b_only)
        c["both"] += len(both)
        c[f"{x.a}_only_REFUTES"] += sum(l == "REFUTES" for _, l in a_only)
        c[f"{x.b}_only_REFUTES"] += sum(l == "REFUTES" for _, l in b_only)
        c[f"claims_{x.a}_finds_more"] += int(len(top[x.a]) > len(top[x.b]))
        c[f"claims_{x.b}_finds_more"] += int(len(top[x.b]) > len(top[x.a]))
        c["claims_neither"] += int(not top[x.a] and not top[x.b])
    res[g] = dict(c)
    print(g, dict(c))
if x.out:
    json.dump(res, open(x.out, "w"), indent=1)
