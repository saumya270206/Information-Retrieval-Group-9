"""Task 7: verifier selection rule (and the same tie rule for k=0 vs k=3 etc.).

Rule (from the plan): compute the paired-bootstrap half-width on the TRAIN-HOLDOUT; if |macroF1(V2) - macroF1(V1)| is
within it, treat V1/V2 as tied and keep V1.  Only a difference larger than the half-width promotes the challenger.

Input: Member 4's logits CSVs, one per (model, seed), with columns
    claim_id, logit_True, logit_Conflicting, logit_False      (probabilities optional, ignored)
Several seeds per system are averaged at the logit level (as Member 4 does for the final model) before the argmax.

  python member3/src/m3_verifier_rule.py --v1 logits/v1_k3_s1.csv logits/v1_k3_s2.csv \
      --v2 logits/v2_k3_s1.csv logits/v2_k3_s2.csv --names V1 V2 --out member3/results/verifier_rule_k3.json

Defaults: baseline = first system ("keep V1"), holdout = splits/train_holdout.csv, groups from splits/claim_groups.csv.
Class offsets are NOT applied here (they are fitted on Dev-A only, never on the holdout).
Writes the decision plus both macro-Fs, the difference, the 95% CI and the half-width.
"""
import argparse, json, os, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from bootstrap import paired_bootstrap

COLS = ["logit_True", "logit_Conflicting", "logit_False"]
NAMES = ["True", "Conflicting", "False"]


def load_avg(paths, ids):
    arr = []
    for p in paths:
        d = pd.read_csv(p)
        miss = [c for c in ["claim_id"] + COLS if c not in d]
        if miss: raise SystemExit(f"{p}: missing columns {miss}")
        if d.claim_id.duplicated().any(): raise SystemExit(f"{p}: duplicate claim_ids")
        if set(d.claim_id) != set(ids): raise SystemExit(f"{p}: claim_id set != holdout split "
                                                          f"(missing {len(set(ids)-set(d.claim_id))}, extra {len(set(d.claim_id)-set(ids))})")
        arr.append(d.set_index("claim_id").loc[ids, COLS].values)
    return np.mean(arr, 0)


def run(v1, v2, holdout_csv, groups_csv, names=("V1", "V2"), n=10000, seed=0):
    h = pd.read_csv(holdout_csv); ids = h.claim_id.tolist()
    g = pd.read_csv(groups_csv).set_index("claim_id").loc[ids, "group_id"].values
    p1 = [NAMES[i] for i in load_avg(v1, ids).argmax(1)]
    p2 = [NAMES[i] for i in load_avg(v2, ids).argmax(1)]
    r = paired_bootstrap(h.label.tolist(), p2, p1, g, n=n, seed=seed)        # A = challenger (2nd), B = baseline (1st)
    d, hw = r["diff_A_minus_B"], r["half_width"]
    tied = abs(d) <= hw
    keep = names[0] if tied or d < 0 else names[1]
    why = (f"|{names[1]}-{names[0]}| = {abs(d):.4f} <= half-width {hw:.4f}: tied, keep {names[0]}" if tied else
           f"{names[1]} beats {names[0]} by {d:+.4f} > half-width {hw:.4f}: promote {names[1]}" if d > 0 else
           f"{names[0]} beats {names[1]} by {-d:.4f} > half-width {hw:.4f}: keep {names[0]}")
    return {"baseline": names[0], "challenger": names[1], f"macroF1_{names[0]}": r["macroF1_B"], f"macroF1_{names[1]}": r["macroF1_A"],
            "diff_challenger_minus_baseline": d, "ci95": r["ci95"], "half_width": hw, "n_claims": r["n_claims"],
            "n_groups": r["n_groups"], "n_seeds": {names[0]: len(v1), names[1]: len(v2)}, "tied": bool(tied),
            "selected": keep, "reason": why, "rule": "paired-bootstrap (group-resampled, 10,000, 95%) half-width on train-holdout; within it -> keep baseline"}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--v1", nargs="+", required=True, help="baseline logits CSV(s), one per seed")
    ap.add_argument("--v2", nargs="+", required=True, help="challenger logits CSV(s), one per seed")
    ap.add_argument("--names", nargs=2, default=["V1", "V2"])
    ap.add_argument("--holdout", default=os.path.join(HERE, "..", "splits", "train_holdout.csv"))
    ap.add_argument("--groups", default=os.path.join(HERE, "..", "splits", "claim_groups.csv"))
    ap.add_argument("--n", type=int, default=10000); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None); a = ap.parse_args()
    res = run(a.v1, a.v2, a.holdout, a.groups, tuple(a.names), a.n, a.seed)
    print(json.dumps(res, indent=1))
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True); json.dump(res, open(a.out, "w"), indent=1)
