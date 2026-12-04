"""Member 5, Task 6: fusion experiments F0-F6.  Fit and select on Dev-A, confirm ONCE on Dev-B, then freeze.

Inputs, all keyed by claim_id and loaded only if present:
  claim-only logits    outputs/neural_verification_final/final_V2_k0_seed*_lc/dev_logits.csv  (seeds averaged)
  evidence logits      outputs/neural_verification_final/final_V2_k3_seed*_lc/dev_logits.csv  (seeds averaged)
  numerical features   member5/features/numeric_features_val_RA_top3.csv
  NLI features         member3/nli_features/nli_features_val_RA_top3.csv   (Member 3, frozen NLI, R-A top-3)
Configurations (plan, Task 6):
  F0 claim-only | F1 evidence model | F2 numerical only | F3 claim-only + evidence (priority)
  F4 evidence + numerical | F5 claim-only + evidence + numerical | F5n = F5 + NLI features (extra)
  F6 = F5 + retrieval features: only if Member 2 validates them (not validated -> not run)
Protocol:
  * Dev-A only: 5-fold StratifiedGroupKFold (groups = Member 3's group_id), repeated with 3 shuffles.
    Regularised multinomial logistic regression (C grid) first; a small LightGBM is the challenger.
  * Class offsets (added to the log-probabilities of Conflicting and False) are fitted on the out-of-fold
    predictions of Dev-A and kept only if they raise out-of-fold macro-F1 by >= OFFSET_MIN_GAIN.
  * Selection rule: the config with the best Dev-A out-of-fold macro-F1 wins, but a more complex config replaces
    the priority config F3 only if a paired group bootstrap on the out-of-fold predictions puts its gain above 0.
  * --select writes member5/results/fusion_selection.json (frozen).  --confirm then fits every config on all of
    Dev-A, scores Dev-B ONCE and writes fusion_ablation_results.csv; it refuses to run a second time.

  python member5/src/train_fusion.py --select
  python member5/src/train_fusion.py --confirm          # once, after --select
"""
import argparse, glob, json, os, pickle, sys, warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "member3", "src"))
from bootstrap import paired_bootstrap  # noqa: E402

LABELS = ["True", "Conflicting", "False"]
C_GRID = [0.01, 0.03, 0.1, 0.3, 1.0]
LGB_PARAMS = dict(n_estimators=200, learning_rate=0.05, num_leaves=7, min_child_samples=30, subsample=0.8,
                  subsample_freq=1, colsample_bytree=0.8, class_weight="balanced", verbose=-1)
OFFSET_GRID = np.round(np.arange(-1.0, 1.01, 0.1), 2)
OFFSET_MIN_GAIN = 0.005
N_REPEATS, N_FOLDS = 3, 5
RES = os.path.join(ROOT, "member5", "results")
LOGIT_DIR = os.path.join(ROOT, "outputs", "neural_verification_final")


# ---------------------------------------------------------------------------------------------- inputs ----
def avg_logits(pattern, split_file, prefix):
    files = sorted(glob.glob(os.path.join(LOGIT_DIR, pattern, split_file)))
    if not files:
        return None, []
    dfs = [pd.read_csv(f).set_index("claim_id")[["logit_True", "logit_Conflicting", "logit_False"]] for f in files]
    m = sum(dfs) / len(dfs)
    lp = m.values - np.log(np.exp(m.values - m.values.max(1, keepdims=True)).sum(1, keepdims=True)) - \
        m.values.max(1, keepdims=True)                                     # log-softmax of the seed-averaged logits
    return pd.DataFrame(lp, index=m.index, columns=[f"{prefix}_lp_{l}" for l in LABELS]), files


def load_inputs(split="val", lc_suffix="_lc"):
    blocks, sources = {}, {}
    for name, pat in [("claim", f"final_V2_k0_seed*{lc_suffix}"), ("evidence", f"final_V2_k3_seed*{lc_suffix}")]:
        df, files = avg_logits(pat, "dev_logits.csv" if split == "val" else "test_logits.csv", name)
        if df is not None:
            blocks[name], sources[name] = df, [os.path.relpath(f, ROOT) for f in files]
    nf = os.path.join(ROOT, "member5", "features", f"numeric_features_{split}_RA_top3.csv")
    if os.path.exists(nf):
        blocks["numeric"], sources["numeric"] = pd.read_csv(nf).set_index("claim_id"), [os.path.relpath(nf, ROOT)]
    nli = os.path.join(ROOT, "member3", "nli_features", f"nli_features_{split}_RA_top3.csv")
    if os.path.exists(nli):
        blocks["nli"] = pd.read_csv(nli).set_index("claim_id").drop(columns=["n_passages"], errors="ignore")
        sources["nli"] = [os.path.relpath(nli, ROOT)]
    return blocks, sources


CONFIGS = {"F0": ["claim"], "F1": ["evidence"], "F2": ["numeric"], "F3": ["claim", "evidence"],
           "F4": ["evidence", "numeric"], "F5": ["claim", "evidence", "numeric"],
           "F5n": ["claim", "evidence", "numeric", "nli"]}


def matrix(blocks, cfg, ids):
    return pd.concat([blocks[b].loc[ids] for b in CONFIGS[cfg]], axis=1)


# ---------------------------------------------------------------------------------------------- models ----
def make_model(kind, C=None, seed=0):
    if kind == "lr":
        return make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=3000))
    from lightgbm import LGBMClassifier
    return LGBMClassifier(random_state=seed, **LGB_PARAMS)


def proba_ordered(m, X):
    p = m.predict_proba(X)
    cls = list(m.classes_)
    return p[:, [cls.index(l) for l in LABELS]]


def predict_with_offsets(logp, off):
    return np.array(LABELS)[(logp + np.array([0.0, off[0], off[1]])).argmax(1)]


def macro(y, p):
    return f1_score(y, p, labels=LABELS, average="macro")


def oof_proba(X, y, groups, kind, C, seed):
    """Out-of-fold class probabilities on Dev-A, averaged over N_REPEATS shuffled grouped 5-fold splits."""
    P = np.zeros((len(y), 3))
    for r in range(N_REPEATS):
        cv = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed + r)
        for tr, va in cv.split(X, y, groups):
            m = make_model(kind, C, seed)
            m.fit(X[tr], y[tr])
            P[va] += proba_ordered(m, X[va])
    return P / N_REPEATS


def fit_offsets(logp, y):
    base = macro(y, predict_with_offsets(logp, (0, 0)))
    best = (base, (0.0, 0.0))
    for a in OFFSET_GRID:
        for b in OFFSET_GRID:
            s = macro(y, predict_with_offsets(logp, (a, b)))
            if s > best[0] + 1e-12:
                best = (s, (float(a), float(b)))
    use = best[0] - base >= OFFSET_MIN_GAIN
    return (best[1] if use else (0.0, 0.0)), base, best[0], use


def per_class(y, p):
    pr, rc, f, _ = precision_recall_fscore_support(y, p, labels=LABELS, zero_division=0)
    out = {}
    for i, l in enumerate(LABELS):
        out.update({f"P_{l}": pr[i], f"R_{l}": rc[i], f"F1_{l}": f[i]})
    return out


# ---------------------------------------------------------------------------------------------- select ----
def select(a):
    blocks, sources = load_inputs("val")
    split = pd.read_csv(os.path.join(ROOT, "member3", "splits", "dev_a.csv"))
    ids, y, groups = split.claim_id.tolist(), split.label.values, split.group_id.values
    avail = {c: b for c, b in CONFIGS.items() if all(x in blocks for x in b)}
    print("available inputs:", sorted(blocks), "| configs:", list(avail))
    rows, oof = [], {}
    for cfg in avail:
        X = matrix(blocks, cfg, ids).values.astype(float)
        cands = []
        for C in C_GRID:
            P = oof_proba(X, y, groups, "lr", C, a.seed)
            cands.append((macro(y, np.array(LABELS)[P.argmax(1)]), "lr", C, P))
        P = oof_proba(X, y, groups, "lgbm", None, a.seed)
        cands.append((macro(y, np.array(LABELS)[P.argmax(1)]), "lgbm", None, P))
        best_lr = max([c for c in cands if c[1] == "lr"], key=lambda c: c[0])
        lgb = cands[-1]
        # LightGBM replaces LR only if it is clearly better on the out-of-fold predictions
        pick = best_lr
        bt = paired_bootstrap(y, np.array(LABELS)[lgb[3].argmax(1)], np.array(LABELS)[best_lr[3].argmax(1)], groups,
                              n=2000, seed=a.seed)
        if bt["ci95"][0] > 0:
            pick = lgb
        score, kind, C, P = pick
        logp = np.log(np.clip(P, 1e-9, 1))
        off, base, tuned, use = fit_offsets(logp, y)
        pred = predict_with_offsets(logp, off)
        oof[cfg] = pred
        rows.append({"config": cfg, "inputs": "+".join(CONFIGS[cfg]), "model": kind, "C": C,
                     "oof_macro_f1_lr_best": best_lr[0], "oof_macro_f1_lgbm": lgb[0],
                     "lgbm_minus_lr_ci95": bt["ci95"], "offsets_[Cf,F]": off, "offsets_used": use,
                     "oof_macro_f1_no_offsets": base, "oof_macro_f1": macro(y, pred), **per_class(y, pred)})
        print(f"{cfg:4s} {kind:4s} C={C!s:5s} oof macro-F1={rows[-1]['oof_macro_f1']:.4f} "
              f"(lr {best_lr[0]:.4f} / lgbm {lgb[0]:.4f}; offsets {off} used={use})", flush=True)
    # selection: best OOF config, but a config other than the priority F3 must beat F3 significantly
    ranked = sorted(rows, key=lambda r: -r["oof_macro_f1"])
    prio = "F3" if "F3" in avail else ranked[0]["config"]
    chosen, comparisons = prio, {}
    for r in ranked:
        if r["config"] == prio:
            break
        bt = paired_bootstrap(y, oof[r["config"]], oof[prio], groups, n=10000, seed=a.seed)
        comparisons[f"{r['config']}_vs_{prio}"] = bt
        if bt["ci95"][0] > 0:
            chosen = r["config"]
            break
    sel = {"chosen": chosen, "priority": prio, "rule": "best Dev-A OOF config replaces the priority config only if "
           "the paired group bootstrap CI of its gain is above 0", "comparisons": comparisons, "configs": rows,
           "sources": sources, "dev_a_n": len(ids), "complete": all(c in avail for c in ["F0", "F1", "F3", "F5"])}
    os.makedirs(RES, exist_ok=True)
    json.dump(sel, open(os.path.join(RES, "fusion_selection.json"), "w"), indent=2, default=str)
    pd.DataFrame(rows).drop(columns=["lgbm_minus_lr_ci95"]).round(4).to_csv(
        os.path.join(RES, "fusion_dev_a_cv.csv"), index=False)
    print("chosen:", chosen, "| complete set of inputs:", sel["complete"])


# ---------------------------------------------------------------------------------------------- confirm ---
def confirm(a):
    out_csv = os.path.join(RES, "fusion_ablation_results.csv")
    if os.path.exists(out_csv) and not a.force_i_know:
        raise SystemExit(f"{out_csv} exists: Dev-B has already been used once.  Not running again.")
    sel = json.load(open(os.path.join(RES, "fusion_selection.json")))
    if not sel["complete"]:
        raise SystemExit("fusion_selection.json was made without all neural inputs; rerun --select first")
    blocks, _ = load_inputs("val")
    da = pd.read_csv(os.path.join(ROOT, "member3", "splits", "dev_a.csv"))
    db = pd.read_csv(os.path.join(ROOT, "member3", "splits", "dev_b.csv"))
    rows, preds, models = [], {}, {}
    for r in sel["configs"]:
        cfg = r["config"]
        Xa = matrix(blocks, cfg, da.claim_id.tolist()).values.astype(float)
        Xb = matrix(blocks, cfg, db.claim_id.tolist()).values.astype(float)
        m = make_model(r["model"], r["C"], a.seed)
        m.fit(Xa, da.label.values)
        off = tuple(r["offsets_[Cf,F]"])
        p = predict_with_offsets(np.log(np.clip(proba_ordered(m, Xb), 1e-9, 1)), off)
        preds[cfg], models[cfg] = p, (m, off, CONFIGS[cfg])
        rows.append({"config": cfg, "inputs": r["inputs"], "model": r["model"], "C": r["C"], "offsets": off,
                     "dev_a_oof_macro_f1": r["oof_macro_f1"], "dev_b_macro_f1": macro(db.label.values, p),
                     **{k: v for k, v in per_class(db.label.values, p).items()}, "chosen": cfg == sel["chosen"]})
    tests = {f"{c}_vs_F3": paired_bootstrap(db.label.values, preds[c], preds["F3"], db.group_id.values, n=10000,
                                            seed=a.seed) for c in preds if c != "F3" and "F3" in preds}
    pd.DataFrame(rows).round(4).to_csv(out_csv, index=False)
    json.dump(tests, open(os.path.join(RES, "fusion_dev_b_bootstrap.json"), "w"), indent=2)
    with open(os.path.join(RES, "fusion_frozen_model.pkl"), "wb") as fh:
        pickle.dump({"chosen": sel["chosen"], "models": models, "labels": LABELS}, fh)
    pd.DataFrame({"claim_id": db.claim_id, **{c: preds[c] for c in preds}}).to_csv(
        os.path.join(RES, "fusion_dev_b_predictions.csv"), index=False)
    print(pd.DataFrame(rows)[["config", "model", "dev_a_oof_macro_f1", "dev_b_macro_f1", "chosen"]].round(4).to_string(index=False))
    for k, v in tests.items():
        print(f"{k:12s} diff={v['diff_A_minus_B']:+.4f} CI=[{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] {v['decision']}")
    print("frozen model -> member5/results/fusion_frozen_model.pkl (chosen", sel["chosen"] + ")")


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=UserWarning)
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--select", action="store_true")
    g.add_argument("--confirm", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force_i_know", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    select(a) if a.select else confirm(a)
