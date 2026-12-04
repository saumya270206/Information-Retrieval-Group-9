"""Final verifier stack (v2): choose the verifier system on TEST-LIKE dev, confirm once on Dev-B, freeze.

Why test-like dev.  Train/dev claims carry PolitiFact house style that the test claims lack (a leading "Says ..." in
10 % of dev claims vs 1.9 % of test claims; double quotes in 22 % vs 7 %), and "Says" claims are 38 % Conflicting in
train.  The v1 verifiers learned that cue, so on test their Conflicting predictions collapsed.  Every system is
therefore scored on a copy of dev whose claims are written like the test claims (quotes and a leading "says"
removed, see style_norm in member4/src/m4_final_runs.py).  This uses only the claim text of the test set, never its
labels; it is the same kind of decision as lowercasing.
  * systems trained WITHOUT style normalisation are scored on their `dev_logits_styled.csv`
    (the same model, predicting dev claims with the style removed);
  * systems trained WITH it (`*_sn` runs) already see normalised dev claims in `dev_logits.csv`.

Candidate systems (each one fused exactly like the v1 system F3: multinomial LR on the claim-only and evidence
log-probabilities, C from a grid, class offsets kept only if they add >= 0.005; all on Dev-A, 5-fold x 3 grouped CV):
  base        v1 recipe (DeBERTa-v3-base NLI, lowercase), seed 1          reference: what we submitted, on test-like dev
  base_sn     + claim-style normalisation                                  isolates the style fix
  large_sn    DeBERTa-v3-large NLI + style normalisation (seeds averaged)  model-size upgrade
  large_base  large_sn and base_sn blocks together (4 inputs)              ensemble
Selection rule (team protocol): the best test-like Dev-A OOF system replaces the reference only if the paired group
bootstrap CI of its OOF gain is above 0.

  python pipeline/verifier_select.py --select      # -> pipeline/results/selection.json, dev_a_cv.csv
  python pipeline/verifier_select.py --confirm     # ONCE: Dev-B (test-like), bootstrap vs reference, freeze model
"""
import argparse, glob, json, os, pickle, sys

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "member5", "src"))
sys.path.insert(0, os.path.join(ROOT, "member3", "src"))
from bootstrap import paired_bootstrap  # noqa: E402  (Member 3)
from train_fusion import (C_GRID, LABELS, fit_offsets, macro, make_model, oof_proba, per_class,  # noqa: E402
                          predict_with_offsets, proba_ordered)

V2_DIR = os.path.join(ROOT, "outputs", "neural_verification_v2")
RES = os.environ.get("PIPELINE_RES", os.path.join(ROOT, "pipeline", "results"))   # override only for tests
REFERENCE = "base"
# system -> list of (block name, run-directory glob, dev file used for TEST-LIKE dev)
SYSTEMS = {
    "base":       [("claim", "final_V2_k0_seed*_lc", "dev_logits_styled.csv"),
                   ("evidence", "final_V2_k3_seed*_lc", "dev_logits_styled.csv")],
    "base_sn":    [("claim", "final_V2_k0_seed*_lc_sn", "dev_logits.csv"),
                   ("evidence", "final_V2_k3_seed*_lc_sn", "dev_logits.csv")],
    "large_sn":   [("claim", "final_V2L_k0_seed*_lc_sn", "dev_logits.csv"),
                   ("evidence", "final_V2L_k3_seed*_lc_sn", "dev_logits.csv")],
    "large_base": [("claim", "final_V2L_k0_seed*_lc_sn", "dev_logits.csv"),
                   ("evidence", "final_V2L_k3_seed*_lc_sn", "dev_logits.csv"),
                   ("claim_base", "final_V2_k0_seed*_lc_sn", "dev_logits.csv"),
                   ("evidence_base", "final_V2_k3_seed*_lc_sn", "dev_logits.csv")],
}


def log_softmax_avg(files, prefix):
    dfs = [pd.read_csv(f).set_index("claim_id")[["logit_True", "logit_Conflicting", "logit_False"]] for f in files]
    m = (sum(dfs) / len(dfs)).values
    mx = m.max(1, keepdims=True)
    lp = m - mx - np.log(np.exp(m - mx).sum(1, keepdims=True))
    return pd.DataFrame(lp, index=dfs[0].index, columns=[f"{prefix}_lp_{l}" for l in LABELS])


def load_system(name, split, v2_dir=V2_DIR):
    """split: 'dev' (test-like dev) or 'test'.  Returns (feature frame, source files) or (None, reason)."""
    parts, sources = [], {}
    for block, pat, dev_file in SYSTEMS[name]:
        fname = dev_file if split == "dev" else "test_logits.csv"
        files = sorted(f for f in glob.glob(os.path.join(v2_dir, pat, fname))
                       if (pat.endswith("_sn") or not os.path.dirname(f).endswith("_sn")))
        if not files:
            return None, f"missing {pat}/{fname}"
        parts.append(log_softmax_avg(files, block))
        sources[block] = [os.path.relpath(f, ROOT) if f.startswith(ROOT) else f for f in files]
    return pd.concat(parts, axis=1), sources


def splits():
    da = pd.read_csv(os.path.join(ROOT, "member3", "splits", "dev_a.csv"))
    db = pd.read_csv(os.path.join(ROOT, "member3", "splits", "dev_b.csv"))
    return da, db


def select(a):
    da, _ = splits()
    y, groups = da.label.values, da.group_id.values
    rows, oof, sources = [], {}, {}
    for name in SYSTEMS:
        X, src = load_system(name, "dev", a.v2_dir)
        if X is None:
            print(f"{name:11s} skipped ({src})")
            continue
        X = X.loc[da.claim_id].values.astype(float)
        cands = [(macro(y, np.array(LABELS)[(P := oof_proba(X, y, groups, "lr", C, a.seed)).argmax(1)]), C, P)
                 for C in C_GRID]
        _, C, P = max(cands, key=lambda c: c[0])
        logp = np.log(np.clip(P, 1e-9, 1))
        off, base, _, use = fit_offsets(logp, y)
        pred = predict_with_offsets(logp, off)
        oof[name], sources[name] = pred, src
        rows.append({"system": name, "C": C, "offsets_[Cf,F]": off, "offsets_used": use,
                     "oof_macro_f1_no_offsets": base, "oof_macro_f1": macro(y, pred),
                     "pred_conflicting_rate": float((pred == "Conflicting").mean()), **per_class(y, pred)})
        print(f"{name:11s} C={C!s:5s} test-like Dev-A OOF macro-F1 {rows[-1]['oof_macro_f1']:.4f} "
              f"(no offsets {base:.4f}; offsets {off})", flush=True)
    if REFERENCE not in oof:
        raise SystemExit("the reference system (diag runs with dev_logits_styled.csv) is missing")
    comps, chosen = {}, REFERENCE
    for r in sorted(rows, key=lambda r: -r["oof_macro_f1"]):
        if r["system"] == REFERENCE:
            break
        bt = paired_bootstrap(y, oof[r["system"]], oof[REFERENCE], groups, n=10000, seed=a.seed)
        comps[f"{r['system']}_vs_{REFERENCE}"] = bt
        print(f"  {r['system']} vs {REFERENCE}: {bt['diff_A_minus_B']:+.4f} CI [{bt['ci95'][0]:+.4f}, {bt['ci95'][1]:+.4f}]")
        if bt["ci95"][0] > 0 and chosen == REFERENCE:
            chosen = r["system"]
    os.makedirs(RES, exist_ok=True)
    json.dump({"chosen": chosen, "reference": REFERENCE, "metric": "test-like Dev-A OOF macro-F1",
               "rule": "best system replaces the reference only if the paired group bootstrap CI of its gain is > 0",
               "comparisons": comps, "systems": rows, "sources": sources},
              open(os.path.join(RES, "selection.json"), "w"), indent=2, default=str)
    pd.DataFrame(rows).round(4).to_csv(os.path.join(RES, "dev_a_cv.csv"), index=False)
    print("chosen:", chosen)


def confirm(a):
    out = os.path.join(RES, "dev_b_results.csv")
    if os.path.exists(out):
        raise SystemExit(f"{out} exists: the v2 Dev-B look has already been used.  Not running again.")
    sel = json.load(open(os.path.join(RES, "selection.json")))
    da, db = splits()
    rows, preds, models = [], {}, {}
    for r in sel["systems"]:
        name = r["system"]
        X, _ = load_system(name, "dev", a.v2_dir)
        m = make_model("lr", r["C"], a.seed).fit(X.loc[da.claim_id].values, da.label.values)
        off = tuple(r["offsets_[Cf,F]"])
        p = predict_with_offsets(np.log(np.clip(proba_ordered(m, X.loc[db.claim_id].values), 1e-9, 1)), off)
        preds[name], models[name] = p, (m, off, list(X.columns))
        rows.append({"system": name, "dev_a_oof_macro_f1": r["oof_macro_f1"], "dev_b_macro_f1": macro(db.label.values, p),
                     "pred_conflicting_rate": float((p == "Conflicting").mean()),
                     **per_class(db.label.values, p), "chosen": name == sel["chosen"]})
    tests = {f"{n}_vs_{REFERENCE}": paired_bootstrap(db.label.values, preds[n], preds[REFERENCE], db.group_id.values,
                                                    n=10000, seed=a.seed) for n in preds if n != REFERENCE}
    pd.DataFrame(rows).round(4).to_csv(out, index=False)
    json.dump(tests, open(os.path.join(RES, "dev_b_bootstrap.json"), "w"), indent=2)
    with open(os.path.join(RES, "frozen_model.pkl"), "wb") as fh:
        pickle.dump({"chosen": sel["chosen"], "models": models, "labels": LABELS}, fh)
    print(pd.DataFrame(rows)[["system", "dev_a_oof_macro_f1", "dev_b_macro_f1", "pred_conflicting_rate", "chosen"]]
          .round(4).to_string(index=False))
    for k, v in tests.items():
        print(f"{k:24s} {v['diff_A_minus_B']:+.4f} CI [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] {v['decision']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--select", action="store_true")
    g.add_argument("--confirm", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--v2_dir", default=V2_DIR)
    a = ap.parse_args()
    select(a) if a.select else confirm(a)
