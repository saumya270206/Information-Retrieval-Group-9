"""Member 5, fusion v2: evidence-aware numerical fusion (Experiment B) and calibration/ensembling (Experiment C).

Question: do numerical features help when they interact with the evidence verifier's output, rather than being
appended as 30 independent columns (F5, which did not beat F3)?

Variants (all built by build_features() from saved artifacts only, no model is retrained):
  F3          claim lp + evidence lp                                    (frozen reference, chosen in v1)
  F5          F3 + all 30 numeric features                              (v1 config, for reference)
  B_sel       F3 + 11 selected alignment features (SEL)                 (fewer, a-priori chosen numeric columns)
  B_int       B_sel + evidence lp x {any_match, any_conflict, has_aligned_pair}
  B_gate      B_sel + SEL x evidence uncertainty (1 - max evidence prob): numeric cues matter when the verifier is unsure
  B_qual      B_sel + alignment-quality: match-without-conflict, conflict-without-match, aligned-but-far (min_rel_err)
  B_full      B_sel + interactions + gates + quality
  C_prob      F3 with seeds averaged as probabilities instead of logits
  C_seeds     F3 with every seed's log-probs as separate inputs (stacked ensemble)
  C_agree     F3 + claim/evidence disagreement and evidence-confidence features (entropy, margin, |claim-evid|)
  S_style     F3 + claim-style indicator (leading "says" / double quote, claim text only) + indicator x lp.
              FOLLOW-UP added after the Dev-A error analysis (m5_error_analysis.py) showed F3's Conflicting F1 is
              0.21 on plain claims vs 0.51 on styled ones; it is run with --followup and judged on train_holdout first.
Each variant is fused with class-balanced multinomial LR (C grid), LightGBM as challenger.  Class offsets are
CROSS-FITTED (fitted on the other folds' OOF predictions), so the reported OOF macro-F1 is not optimistic.
(Note: per-block temperature scaling and class-specific bias are already subsumed by the LR fusion layer on
standardised log-probs, so they are not separate variants.)

Protocol (no Dev-B, no test labels):
  stage 1  --stage select   train_holdout (1,419 claims) with the select-run logits (seed 13, trained on train_fit
                            only, so these predictions are out-of-sample) + numeric train features. Grouped 5-fold x 3.
                            The single best variant is pre-registered in fusion_v2_selection.json; it must beat F3.
  stage 2  --stage confirm  Dev-A (2,004 claims) with the final-run logits.  Grouped 5-fold x 3 OOF, paired group
                            bootstrap (10,000) of the pre-registered variant vs F3.  All other variants are reported
                            as post-hoc diagnostics only.

  python member5/src/m5_fusion_v2.py --stage select
  python member5/src/m5_fusion_v2.py --stage confirm
"""
import argparse, glob, json, os, re, sys, warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "member5", "src"))
sys.path.insert(0, os.path.join(ROOT, "member3", "src"))
from bootstrap import paired_bootstrap  # noqa: E402
from train_fusion import (C_GRID, LABELS, OFFSET_GRID, OFFSET_MIN_GAIN, macro, make_model, per_class,  # noqa: E402
                          predict_with_offsets, proba_ordered)

RES = os.environ.get("M5_RES", os.path.join(ROOT, "member5", "results"))
LOGIT_DIR = os.path.join(ROOT, "outputs", "neural_verification_final")
SPLITS = os.path.join(ROOT, "member3", "splits")
FEAT = os.path.join(ROOT, "member5", "features")
N_REPEATS, N_FOLDS = 3, 5
LCOLS = ["logit_True", "logit_Conflicting", "logit_False"]

# a-priori selection: the alignment verdicts themselves, not claim-shape descriptors (decided before any run)
SEL = ["c_has_quantity", "any_match", "frac_match", "match_top1", "any_conflict", "frac_conflict",
       "conflict_with_debunk_cue", "match_with_debunk_cue", "has_aligned_pair", "min_rel_err", "has_year_gap"]
INTERACT = ["any_match", "any_conflict", "has_aligned_pair"]
VARIANTS = ["F3", "F5", "B_sel", "B_int", "B_gate", "B_qual", "B_full", "C_prob", "C_seeds", "C_agree"]
FOLLOWUP = ["F3", "S_style"]
STYLE_RE = re.compile(r'^\s*says\b|["“”]', re.I)


def is_styled(text):
    """PolitiFact house style (leading 'says' or a double quote); from claim text only."""
    return bool(STYLE_RE.search(text))


def styled_series(split_name):
    f = {"train": "train_claims_quantemp.json", "val": "val_claims_quantemp.json"}[split_name]
    d = json.load(open(os.path.join(ROOT, "data", f), encoding="utf-8"))
    return pd.Series([float(is_styled(c["claim"])) for c in d], index=[f"{split_name}_{i:05d}" for i in range(len(d))])


# ---------------------------------------------------------------------------------------------- inputs ----
def log_softmax(m):
    m = np.asarray(m, dtype=float)
    mx = m.max(1, keepdims=True)
    return m - mx - np.log(np.exp(m - mx).sum(1, keepdims=True))


def seed_logits(pattern, fname):
    files = sorted(glob.glob(os.path.join(LOGIT_DIR, pattern, fname)))
    if not files:
        raise SystemExit(f"missing logits {pattern}/{fname}")
    return [pd.read_csv(f).set_index("claim_id")[LCOLS] for f in files], [os.path.relpath(f, ROOT) for f in files]


def load_raw(stage):
    """Per-seed raw logits for the claim-only and evidence verifiers + numeric features, for one stage."""
    if stage == "select":
        claim, cs = seed_logits("select_V2_k0_seed13_lc", "holdout_logits_epoch2.csv")
        evid, es = seed_logits("select_V2_k3_seed13_lc", "holdout_logits_epoch2.csv")
        num = pd.read_csv(os.path.join(FEAT, "numeric_features_train_RA_top3.csv")).set_index("claim_id")
        split = pd.read_csv(os.path.join(SPLITS, "train_holdout.csv"))
    else:
        claim, cs = seed_logits("final_V2_k0_seed*_lc", "dev_logits.csv")
        evid, es = seed_logits("final_V2_k3_seed*_lc", "dev_logits.csv")
        num = pd.read_csv(os.path.join(FEAT, "numeric_features_val_RA_top3.csv")).set_index("claim_id")
        split = pd.read_csv(os.path.join(SPLITS, "dev_a.csv"))
    styled = styled_series("train" if stage == "select" else "val")
    return {"claim": claim, "evid": evid, "num": num, "styled": styled}, split, {"claim": cs, "evidence": es}


def _avg_lp(seeds, ids, how):
    if how == "logit":
        return log_softmax(sum(s.loc[ids].values for s in seeds) / len(seeds))
    p = sum(np.exp(log_softmax(s.loc[ids].values)) for s in seeds) / len(seeds)
    return np.log(np.clip(p, 1e-9, 1))


def build_features(raw, ids, variant):
    """Feature matrix (DataFrame, one row per id) for a variant.  Pure function of saved artifacts."""
    how = "prob" if variant == "C_prob" else "logit"
    clp, elp = _avg_lp(raw["claim"], ids, how), _avg_lp(raw["evid"], ids, how)
    cols = {}
    if variant == "C_seeds":
        for k, s in enumerate(raw["claim"]):
            cols.update({f"claim{k}_lp_{l}": log_softmax(s.loc[ids].values)[:, j] for j, l in enumerate(LABELS)})
        for k, s in enumerate(raw["evid"]):
            cols.update({f"evid{k}_lp_{l}": log_softmax(s.loc[ids].values)[:, j] for j, l in enumerate(LABELS)})
    else:
        cols.update({f"claim_lp_{l}": clp[:, j] for j, l in enumerate(LABELS)})
        cols.update({f"evid_lp_{l}": elp[:, j] for j, l in enumerate(LABELS)})
    num = raw["num"].loc[ids]
    pe = np.exp(elp)
    unc = 1.0 - pe.max(1)
    if variant == "F5":
        cols.update({c: num[c].values for c in num.columns})
    if variant.startswith("B_"):
        cols.update({c: num[c].values for c in SEL})
    if variant in ("B_int", "B_full"):
        for c in INTERACT:
            cols.update({f"evid_lp_{l}_x_{c}": elp[:, j] * num[c].values for j, l in enumerate(LABELS)})
    if variant in ("B_gate", "B_full"):
        cols.update({f"{c}_x_unc": num[c].values * unc for c in SEL})
        cols["evid_unc"] = unc
    if variant in ("B_qual", "B_full"):
        am, ac, ap = num["any_match"].values, num["any_conflict"].values, num["has_aligned_pair"].values
        cols["match_only"] = am * (1 - ac)
        cols["conflict_only"] = ac * (1 - am)
        cols["match_and_conflict"] = am * ac
        cols["aligned_far"] = ap * num["min_rel_err"].values * (1 - am)
        cols["no_claim_qty_evidence"] = num["c_has_quantity"].values * (1 - ap)
    if variant == "C_agree":
        pc = np.exp(clp)
        cols.update({f"absdiff_{l}": np.abs(clp[:, j] - elp[:, j]) for j, l in enumerate(LABELS)})
        cols["evid_entropy"] = -(pe * np.log(np.clip(pe, 1e-9, 1))).sum(1)
        srt = np.sort(pe, 1)
        cols["evid_margin"] = srt[:, -1] - srt[:, -2]
        cols["argmax_agree"] = (pc.argmax(1) == pe.argmax(1)).astype(float)
    if variant == "S_style":
        st = raw["styled"].loc[ids].values
        cols["styled"] = st
        cols.update({f"styled_x_{k}": v * st for k, v in list(cols.items()) if "_lp_" in k})
    X = pd.DataFrame(cols, index=ids)
    if not np.isfinite(X.values).all():
        raise ValueError(f"non-finite features in {variant}")
    return X


# ---------------------------------------------------------------------------------------------- CV --------
def oof_runs(X, y, groups, kind, C, seed):
    """Per-repeat OOF probabilities and fold assignment (so offsets can be cross-fitted)."""
    runs = []
    for r in range(N_REPEATS):
        P, fold = np.zeros((len(y), 3)), np.zeros(len(y), dtype=int)
        cv = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed + r)
        for k, (tr, va) in enumerate(cv.split(X, y, groups)):
            m = make_model(kind, C, seed)
            m.fit(X[tr], y[tr])
            P[va], fold[va] = proba_ordered(m, X[va]), k
        runs.append((P, fold))
    return runs


def best_offsets(logp, y):
    base = macro(y, predict_with_offsets(logp, (0, 0)))
    best = (base, (0.0, 0.0))
    for a in OFFSET_GRID:
        for b in OFFSET_GRID:
            s = macro(y, predict_with_offsets(logp, (a, b)))
            if s > best[0] + 1e-12:
                best = (s, (float(a), float(b)))
    return best[1] if best[0] - base >= OFFSET_MIN_GAIN else (0.0, 0.0)


def crossfit_predict(runs, y):
    """Average repeats' probabilities; offsets for fold k are fitted on the other folds (repeat 0's partition)."""
    P = sum(r[0] for r in runs) / len(runs)
    fold = runs[0][1]
    logp = np.log(np.clip(P, 1e-9, 1))
    pred = np.empty(len(y), dtype=object)
    for k in np.unique(fold):
        off = best_offsets(logp[fold != k], y[fold != k])
        pred[fold == k] = predict_with_offsets(logp[fold == k], off)
    return P, pred, best_offsets(logp, y)


def evaluate_variant(raw, split, variant, seed, with_lgbm=True):
    ids, y, groups = split.claim_id.tolist(), split.label.values, split.group_id.values
    X = build_features(raw, ids, variant).values
    cands = []
    for C in C_GRID:
        runs = oof_runs(X, y, groups, "lr", C, seed)
        P = sum(r[0] for r in runs) / len(runs)
        cands.append((macro(y, np.array(LABELS)[P.argmax(1)]), "lr", C, runs))
    best = max(cands, key=lambda c: c[0])
    out = {"variant": variant, "n_features": X.shape[1], "model": "lr", "C": best[2], "oof_raw_lr": best[0]}
    if with_lgbm:
        runs = oof_runs(X, y, groups, "lgbm", None, seed)
        P = sum(r[0] for r in runs) / len(runs)
        out["oof_raw_lgbm"] = macro(y, np.array(LABELS)[P.argmax(1)])
        bt = paired_bootstrap(y, np.array(LABELS)[P.argmax(1)],
                              np.array(LABELS)[(sum(r[0] for r in best[3]) / N_REPEATS).argmax(1)], groups,
                              n=2000, seed=seed)
        if bt["ci95"][0] > 0:                       # LightGBM only if clearly better than LR (v1 rule)
            best = (out["oof_raw_lgbm"], "lgbm", None, runs)
            out.update(model="lgbm", C=None)
    _, pred, full_off = crossfit_predict(best[3], y)
    out.update({"oof_macro_f1": macro(y, pred), "offsets_full_fit": full_off, **per_class(y, pred)})
    return out, pred


def run_stage(stage, variants, seed, with_lgbm):
    raw, split, sources = load_raw(stage)
    y, groups = split.label.values, split.group_id.values
    rows, preds = [], {}
    for v in variants:
        r, p = evaluate_variant(raw, split, v, seed, with_lgbm)
        rows.append(r)
        preds[v] = p
        print(f"[{stage}] {v:8s} nfeat={r['n_features']:3d} {r['model']:4s} C={r['C']!s:5s} "
              f"raw={r['oof_raw_lr']:.4f} lgbm={r.get('oof_raw_lgbm', float('nan')):.4f} "
              f"OOF macro-F1 (cross-fitted offsets)={r['oof_macro_f1']:.4f}", flush=True)
    for r in rows:
        if r["variant"] != "F3":
            bt = paired_bootstrap(y, preds[r["variant"]], preds["F3"], groups, n=10000, seed=seed)
            r.update(diff_vs_F3=bt["diff_A_minus_B"], ci95_lo=bt["ci95"][0], ci95_hi=bt["ci95"][1],
                     p_not_better=bt["p_A_not_better"])
    return rows, preds, split, sources


def main(a):
    os.makedirs(RES, exist_ok=True)
    if a.followup:
        return followup(a)
    sel_path = os.path.join(RES, "fusion_v2_selection.json")
    if a.stage == "select":
        rows, _, split, sources = run_stage("select", VARIANTS, a.seed, not a.no_lgbm)
        cand = [r for r in rows if r["variant"] != "F3"]
        best = max(cand, key=lambda r: r["oof_macro_f1"])
        f3 = next(r for r in rows if r["variant"] == "F3")
        chosen = best["variant"] if best["oof_macro_f1"] > f3["oof_macro_f1"] else "F3"
        json.dump({"stage": "select", "set": "train_holdout", "n": len(split), "chosen_candidate": chosen,
                   "rule": "best train_holdout OOF variant (cross-fitted offsets) is pre-registered for the single "
                           "Dev-A confirmation vs F3; it is adopted only if the Dev-A paired group bootstrap CI > 0",
                   "sources": sources, "rows": rows}, open(sel_path, "w"), indent=2, default=str)
        pd.DataFrame(rows).round(4).to_csv(os.path.join(RES, "fusion_v2_train_holdout_cv.csv"), index=False)
        print("pre-registered candidate:", chosen)
    else:
        sel = json.load(open(sel_path))
        rows, preds, split, sources = run_stage("confirm", VARIANTS, a.seed, not a.no_lgbm)
        cand = sel["chosen_candidate"]
        r = next(x for x in rows if x["variant"] == cand)
        adopted = cand != "F3" and r.get("ci95_lo", -1) > 0
        res = {"stage": "confirm", "set": "dev_a", "n": len(split), "pre_registered": cand,
               "adopted": cand if adopted else "F3", "decision": (f"{cand} adopted" if adopted else
               f"keep F3: {cand} gain {r.get('diff_vs_F3', 0):+.4f} CI [{r.get('ci95_lo', 0):+.4f}, "
               f"{r.get('ci95_hi', 0):+.4f}] includes 0" if cand != "F3" else "keep F3 (no candidate beat it)"),
               "post_hoc_note": "rows for other variants are diagnostics; selecting among them on Dev-A would be "
                                "selection on the confirmation set", "sources": sources, "rows": rows}
        json.dump(res, open(os.path.join(RES, "fusion_v2_dev_a_confirm.json"), "w"), indent=2, default=str)
        pd.DataFrame(rows).round(4).to_csv(os.path.join(RES, "fusion_v2_dev_a_cv.csv"), index=False)
        pd.DataFrame({"claim_id": split.claim_id, "label": split.label, **preds}).to_csv(
            os.path.join(RES, "fusion_v2_dev_a_oof_predictions.csv"), index=False)
        print(res["decision"])


def followup(a):
    """S_style vs F3 on train_holdout (independent of the Dev-A analysis that motivated it), then Dev-A.
    Reports overall and per-style macro-F1; plain claims are the test-like slice (73 % of test claims are plain)."""
    out = {}
    for stage in ("select", "confirm"):
        rows, preds, split, _ = run_stage(stage, FOLLOWUP, a.seed, False)
        st = load_raw(stage)[0]["styled"].loc[split.claim_id].values.astype(bool)
        y, g = split.label.values, split.group_id.values
        sl = {}
        for name, m in (("plain", ~st), ("styled", st)):
            bt = paired_bootstrap(y[m], preds["S_style"][m], preds["F3"][m], g[m], n=10000, seed=a.seed)
            sl[name] = {"n": int(m.sum()), "F3": bt["macroF1_B"], "S_style": bt["macroF1_A"],
                        "diff": bt["diff_A_minus_B"], "ci95": bt["ci95"],
                        **{f"{v}_{k}": per_class(y[m], preds[v][m])[k] for v in ("F3", "S_style")
                           for k in ("F1_True", "F1_Conflicting", "F1_False")}}
            print(f"[{stage}] {name:6s} n={sl[name]['n']} F3={bt['macroF1_B']:.4f} S_style={bt['macroF1_A']:.4f} "
                  f"diff={bt['diff_A_minus_B']:+.4f} CI[{bt['ci95'][0]:+.4f},{bt['ci95'][1]:+.4f}]")
        out[stage] = {"set": "train_holdout" if stage == "select" else "dev_a", "rows": rows, "by_style": sl}
    json.dump(out, open(os.path.join(RES, "fusion_v2_followup_style.json"), "w"), indent=2, default=str)


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["select", "confirm"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_lgbm", action="store_true")
    ap.add_argument("--followup", action="store_true", help="S_style follow-up (both stages, LR only)")
    main(ap.parse_args())
