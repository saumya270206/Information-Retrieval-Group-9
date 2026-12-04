"""Member 5, Task 4: kill-or-keep test for the numerical features.

Fit on train_fit, evaluate once per configuration on train_holdout (Member 3's grouped splits).  Dev is not used.
Model: multinomial logistic regression, standardised inputs, class_weight='balanced' (the metric is macro-F1).
The regularisation strength C is chosen by 5-fold GROUPED cross-validation inside train_fit only.

Systems:
  majority            always the most frequent train_fit class
  B_overlap           raw number overlap (literal digit strings in the evidence), the plan's first baseline
  B_claim             claim-only numeric features (number count, has-year, scale words, ...), the second baseline
  numeric_full        all numerical features
  - no_match / no_conflict / no_time / no_error   ablations (one group removed)
Reports macro-F1, per-class P/R/F1, macro-F1 on claims with and without quantities, and a group-resampled paired
bootstrap (Member 3's bootstrap.py, 10,000 resamples) of numeric_full against each baseline.

  python member5/src/m5_numeric_only.py      # -> member5/results/numeric_only_results.csv / .json
"""
import argparse, json, os, sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_recall_fscore_support
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "member3", "src"))
sys.path.insert(0, os.path.join(ROOT, "member5", "src"))
from bootstrap import paired_bootstrap  # noqa: E402
from m5_features import GROUPS  # noqa: E402

LABELS = ["True", "Conflicting", "False"]
C_GRID = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0]
SEED = 0


def fit_lr(X, y, groups):
    """C by grouped 5-fold CV macro-F1 on the training rows only; then refit on all of them."""
    best = (-1, None)
    for C in C_GRID:
        scores = []
        for tr, va in GroupKFold(n_splits=5).split(X, y, groups):
            m = make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=2000))
            m.fit(X[tr], y[tr])
            scores.append(f1_score(y[va], m.predict(X[va]), labels=LABELS, average="macro"))
        if np.mean(scores) > best[0]:
            best = (float(np.mean(scores)), C)
    m = make_pipeline(StandardScaler(), LogisticRegression(C=best[1], class_weight="balanced", max_iter=2000))
    m.fit(X, y)
    return m, best[1], best[0]


def report(name, y, pred, has_q, extra=None):
    p, r, f, _ = precision_recall_fscore_support(y, pred, labels=LABELS, zero_division=0)
    row = {"system": name, "macro_f1": f1_score(y, pred, labels=LABELS, average="macro")}
    for i, l in enumerate(LABELS):
        row.update({f"P_{l}": p[i], f"R_{l}": r[i], f"F1_{l}": f[i]})
    row["macro_f1_with_quantity"] = f1_score(y[has_q], pred[has_q], labels=LABELS, average="macro")
    row["macro_f1_without_quantity"] = f1_score(y[~has_q], pred[~has_q], labels=LABELS, average="macro")
    row.update(extra or {})
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default=os.path.join(ROOT, "member5", "features", "numeric_features_train_RA_top3.csv"))
    ap.add_argument("--groups", default=os.path.join(ROOT, "member3", "splits", "claim_groups.csv"))
    ap.add_argument("--out", default=os.path.join(ROOT, "member5", "results", "numeric_only_results"))
    a = ap.parse_args()

    g = pd.read_csv(a.groups)
    g = g[g.subset.isin(["train_fit", "train_holdout"])]
    d = pd.read_csv(a.features).merge(g[["claim_id", "subset", "group_id", "label"]], on="claim_id", how="inner")
    assert len(d) == len(g), "every train claim must have features"
    tr, ho = d[d.subset == "train_fit"].reset_index(drop=True), d[d.subset == "train_holdout"].reset_index(drop=True)
    y_tr, y_ho = tr.label.values, ho.label.values
    has_q = ho.c_has_quantity.values > 0

    full = [f for grp, fs in GROUPS.items() for f in fs]
    systems = {
        "B_overlap": GROUPS["overlap"],
        "B_claim": GROUPS["claim"],
        "numeric_full": full,
        "numeric_no_match": [f for f in full if f not in GROUPS["match"]],
        "numeric_no_conflict": [f for f in full if f not in GROUPS["conflict"]],
        "numeric_no_time": [f for f in full if f not in GROUPS["time"]],
        "numeric_no_error": [f for f in full if f not in GROUPS["error"]],
        "numeric_alignment_only": GROUPS["match"] + GROUPS["conflict"] + GROUPS["error"] + GROUPS["time"],
    }
    rows, preds = [], {}
    maj = pd.Series(y_tr).mode()[0]
    preds["majority"] = np.array([maj] * len(y_ho))
    rows.append(report("majority", y_ho, preds["majority"], has_q))
    for name, cols in systems.items():
        m, C, cv = fit_lr(tr[cols].values, y_tr, tr.group_id.values)
        preds[name] = m.predict(ho[cols].values)
        rows.append(report(name, y_ho, preds[name], has_q, {"C": C, "cv_macro_f1_train_fit": cv, "n_features": len(cols)}))
        print(f"{name:24s} C={C:<5} cv={cv:.4f}  holdout macro-F1={rows[-1]['macro_f1']:.4f}", flush=True)

    tests = {}
    for base in ["majority", "B_overlap", "B_claim"]:
        tests[f"numeric_full_vs_{base}"] = paired_bootstrap(y_ho, preds["numeric_full"], preds[base], ho.group_id.values,
                                                            n=10000, seed=SEED)
    for abl in ["numeric_no_match", "numeric_no_conflict", "numeric_no_time", "numeric_no_error"]:
        tests[f"numeric_full_vs_{abl}"] = paired_bootstrap(y_ho, preds["numeric_full"], preds[abl], ho.group_id.values,
                                                           n=10000, seed=SEED)
    beats = all(tests[f"numeric_full_vs_{b}"]["ci95"][0] > 0 for b in ["B_overlap", "B_claim"])
    verdict = ("KEEP: the numerical module beats both baselines (bootstrap CI above 0)" if beats else
               "NOT CLEARLY BETTER than the baselines: inspect errors before adding rules (plan, Task 4)")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    pd.DataFrame(rows).round(4).to_csv(a.out + ".csv", index=False)
    json.dump({"verdict": verdict, "bootstrap": tests, "fit": "train_fit", "eval": "train_holdout",
               "n_train_fit": len(tr), "n_holdout": len(ho)}, open(a.out + ".json", "w"), indent=2)
    print(pd.DataFrame(rows)[["system", "macro_f1", "F1_True", "F1_Conflicting", "F1_False",
                               "macro_f1_with_quantity", "macro_f1_without_quantity"]].round(4).to_string(index=False))
    for k, v in tests.items():
        print(f"{k:40s} diff={v['diff_A_minus_B']:+.4f}  CI=[{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]  {v['decision']}")
    print(verdict)


if __name__ == "__main__":
    main()
