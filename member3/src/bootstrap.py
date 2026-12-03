"""Task 4: paired bootstrap (10,000 resamples, 95% CI) of macro-F1(A) - macro-F1(B).
Resamples whole groups (group_id) so duplicate/same-source claims stay together.
Also reports the CI half-width used by the Task-7 verifier-selection rule."""
import argparse, json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from m3_common import LABELS, load_claims
from evaluate import load_pred

def macro_f1_from_counts(cm):      # cm: (B,3,3) rows gold, cols pred
    tp = np.einsum("bii->bi", cm).astype(float)
    p, g = cm.sum(1), cm.sum(2)
    f1 = np.where(p + g > 0, 2 * tp / np.maximum(p + g, 1), 0.0)
    return f1.mean(1)

def paired_bootstrap(y, a, b, groups, n=10000, seed=0, alpha=0.05):
    L = {l: i for i, l in enumerate(LABELS)}
    y, a, b = (np.array([L[v] for v in x]) for x in (y, a, b))
    ug, gi = np.unique(groups, return_inverse=True)
    members = [np.where(gi == k)[0] for k in range(len(ug))]
    # per-group confusion counts for A and B -> resampling groups = summing rows
    def gcounts(pred):
        c = np.zeros((len(ug), 3, 3), dtype=np.int64)
        np.add.at(c, (gi, y, pred), 1); return c
    ca, cb = gcounts(a), gcounts(b)
    rng = np.random.default_rng(seed)
    d = np.empty(n)
    for s in range(0, n, 500):
        m = min(500, n - s)
        idx = rng.integers(0, len(ug), size=(m, len(ug)))
        w = np.stack([np.bincount(r, minlength=len(ug)) for r in idx])       # (m, G) counts per group
        d[s:s + m] = macro_f1_from_counts(np.tensordot(w, ca, 1)) - macro_f1_from_counts(np.tensordot(w, cb, 1))
    lo, hi = np.percentile(d, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    full = lambda c: float(macro_f1_from_counts(c.sum(0, keepdims=True))[0])
    return {"macroF1_A": full(ca), "macroF1_B": full(cb), "diff_A_minus_B": full(ca) - full(cb),
            "ci95": [float(lo), float(hi)], "half_width": float((hi - lo) / 2),
            "p_A_not_better": float((d <= 0).mean()), "n_resamples": n, "n_claims": int(len(y)), "n_groups": int(len(ug)),
            "decision": "tied (CI includes 0 -> keep the simpler/earlier system)" if lo <= 0 <= hi else ("A better" if lo > 0 else "B better")}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True); ap.add_argument("--split", default="val")
    ap.add_argument("--pred_a", required=True); ap.add_argument("--pred_b", required=True)
    ap.add_argument("--groups", default="splits/claim_groups.csv"); ap.add_argument("--subset")
    ap.add_argument("--n", type=int, default=10000); ap.add_argument("--seed", type=int, default=0); ap = ap.parse_args()
    c = load_claims(ap.data_dir, ap.split)
    gold = pd.DataFrame([{k: v for k, v in x.items() if not k.startswith("_")} for x in c])
    A, B = load_pred(ap.pred_a, ap.split, gold), load_pred(ap.pred_b, ap.split, gold)
    g = pd.read_csv(ap.groups)[["claim_id", "group_id"]]
    m = A.rename(columns={"pred": "pa"}).merge(B[["claim_id", "pred"]].rename(columns={"pred": "pb"}), on="claim_id").merge(g, on="claim_id")
    if ap.subset: m = m[m.claim_id.isin(set(pd.read_csv(ap.subset).claim_id))]
    print(json.dumps(paired_bootstrap(m.label, m.pa, m.pb, m.group_id.values, ap.n, ap.seed), indent=1))
