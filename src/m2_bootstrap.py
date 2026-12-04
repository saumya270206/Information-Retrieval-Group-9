"""Member 2: paired bootstrap over claims for judged pooled recall@5.  CPU only.

For each candidate system the statistic is the difference to the base system in
  supref : support-or-refute recall@5
  refute : refutation recall@5
  support: support recall@5
Each is the mean over claims that have >=1 such passage in the pool (same definition as m2_judged_metrics).
Claims are resampled with replacement (the same resample for all systems = paired).
A difference is called distinguishable only if its 95% percentile CI excludes 0.
"""
import argparse, json, os
import numpy as np
from src.m2_judged_metrics import read_labels

WANT = {"supref": {"SUPPORTS", "REFUTES"}, "refute": {"REFUTES"}, "support": {"SUPPORTS"}}


def per_claim(key, labels, systems, group):
    K = key["k"]
    top = {s: {} for s in systems}
    for cid, c in key["claims"].items():
        for p in c["pool"]:
            for h in p["hits"]:
                if h["system"] in top and h["rank"] <= K:
                    top[h["system"]].setdefault(cid, set()).add(p["pid_key"])
    cids = [c for c, v in key["claims"].items() if group == "ALL" or v["gold_label"] == group]
    out = {}
    for m, want in WANT.items():
        mask = np.zeros(len(cids))
        vals = {s: np.zeros(len(cids)) for s in systems}
        for j, cid in enumerate(cids):
            rel = {p["pid_key"] for p in key["claims"][cid]["pool"] if labels.get(p["pid_key"]) in want}
            if rel:
                mask[j] = 1.0
                for s in systems:
                    vals[s][j] = len(top[s].get(cid, set()) & rel) / len(rel)
        out[m] = (mask, vals)
    return cids, out


def boot_mean(vals, mask, idx):
    num = (vals * mask)[idx].sum(1)
    den = mask[idx].sum(1)
    return np.where(den > 0, num / np.maximum(den, 1), np.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", required=True)
    ap.add_argument("--sheet_a", required=True)
    ap.add_argument("--more", nargs="*", default=[])
    ap.add_argument("--final", default=None)
    ap.add_argument("--base", default="RA")
    ap.add_argument("--cand", nargs="+", required=True)
    ap.add_argument("--group", default="ALL", choices=["ALL", "True", "False", "Conflicting"])
    ap.add_argument("--n_boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    key = json.load(open(a.key, encoding="utf-8"))
    labels = read_labels(a.sheet_a)
    for p in a.more:
        labels.update(read_labels(p))
    if a.final:
        labels.update(read_labels(a.final))
    systems = [a.base] + a.cand
    missing = [s for s in systems if s not in key["systems"]]
    if missing:
        raise SystemExit(f"systems not in key: {missing}; available: {list(key['systems'])}")
    cids, data = per_claim(key, labels, systems, a.group)
    n = len(cids)
    rng = np.random.default_rng(a.seed)
    idx = rng.integers(0, n, size=(a.n_boot, n))
    res = {"group": a.group, "n_claims": n, "n_boot": a.n_boot, "seed": a.seed, "base": a.base, "results": {}}
    print(f"group={a.group} claims={n} resamples={a.n_boot} base={a.base}")
    for m in ("supref", "refute", "support"):
        mask, vals = data[m]
        elig = int(mask.sum())
        b0 = boot_mean(vals[a.base], mask, idx)
        pt0 = float((vals[a.base] * mask).sum() / max(1, elig))
        print(f"\n[{m}] claims with a judged relevant passage: {elig} | {a.base} point estimate {pt0:.3f}")
        for s in a.cand:
            pt = float((vals[s] * mask).sum() / max(1, elig))
            d = boot_mean(vals[s], mask, idx) - b0
            d = d[~np.isnan(d)]
            lo, hi = np.percentile(d, [2.5, 97.5])
            better = int(((vals[s] > vals[a.base] + 1e-9) & (mask > 0)).sum())
            worse = int(((vals[s] < vals[a.base] - 1e-9) & (mask > 0)).sum())
            dist = bool(lo > 0 or hi < 0)
            res["results"].setdefault(m, {})[s] = {"point": pt, "diff": pt - pt0, "ci95": [float(lo), float(hi)],
                                                   "p_diff_gt0": float((d > 0).mean()), "claims_better": better,
                                                   "claims_worse": worse, "eligible_claims": elig, "ci_excludes_0": dist}
            print(f"  {s:10s} {pt:.3f} diff {pt - pt0:+.3f} CI95 [{lo:+.3f}, {hi:+.3f}] "
                  f"P(diff>0)={(d > 0).mean():.2f} claims better/worse {better}/{worse} "
                  f"-> {'distinguishable' if dist else 'not distinguishable'}")
    out = a.out or os.path.join(os.path.dirname(a.key) or ".", "bootstrap.json")
    json.dump(res, open(out, "w"), indent=1)
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
