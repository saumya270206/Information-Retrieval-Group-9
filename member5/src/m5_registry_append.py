"""Append the Member 2-5 completion runs to Member 3's experiment registry (EXP-010 onward).

Append-only: existing rows are never changed, and IDs already present are skipped, so it is safe to re-run.
NOTE: member3/src/m3_registry_seed.py rewrites the registry from scratch; run this script again after it.
Reads only files already written by earlier steps (run logs, fusion results, Dev-B predictions, test_score.txt).
Dev-B per-class metrics are recomputed from member5/results/fusion_dev_b_predictions.csv and the dev gold labels.

  python member5/src/m5_registry_append.py
"""
import json, os, re, sys

import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
from src.common import load_claims  # noqa: E402

REG = os.path.join(ROOT, "member3", "results", "experiment_registry.csv")
OUT = "outputs/neural_verification_final"
LBL = ["True", "False", "Conflicting"]
OWNER = "Durva Daga (Member 5, completing Members 2-5 plan)"
SPLIT = "grouped-splits-v1"
TRAIN_HP = "AdamW lr 2e-5, wd 0.01, warmup 10%, bs 8x4, unweighted CE, lowercased text, fresh 3-class head"


def log(run):
    return json.load(open(os.path.join(ROOT, OUT, run, "run_log.json")))


def per_class(y, p):
    P, R, F, _ = precision_recall_fscore_support(y, p, labels=LBL, zero_division=0)
    d = {}
    for i, c in enumerate(LBL):
        d[f"{c}_P"], d[f"{c}_R"], d[f"{c}_F1"] = round(P[i], 4), round(R[i], 4), round(F[i], 4)
    d["confusion_matrix_[True,False,Conflicting]"] = str(confusion_matrix(y, p, labels=LBL).tolist())
    d["macro_f1_recomputed"] = round(f1_score(y, p, labels=LBL, average="macro"), 4)
    return d


def main():
    reg = pd.read_csv(REG, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    rows = []

    for k, ml in [(3, 384), (0, 128)]:
        h = log(f"select_V2_k{k}_seed13_lc")["history"]
        rows.append({"tag": f"verifier_select_V2_k{k}_lc", "split_version": f"{SPLIT}: fit on train_fit, scored on train_holdout",
                     "retrieval": "R-A" if k else "none", "model": "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli (V2)",
                     "seed": 13, "top_k": k, "hyperparameters": f"2 ep, max_len {ml}, {TRAIN_HP}",
                     "notes": "epoch selection on train_holdout: " + ", ".join(
                         f"epoch {e['epoch']} holdout macro-F1 {e['holdout_macro_f1']:.4f}" for e in h)
                     + f"; best epoch {log(f'select_V2_k{k}_seed13_lc')['best_epoch']}. Kaggle T4."})
    for k, ml, seeds in [(3, 384, [1, 2]), (0, 128, [1, 2, 3])]:
        f1s = [log(f"final_V2_k{k}_seed{s}_lc")["dev_a_macro_f1_raw"] for s in seeds]
        note = "trained on ALL train (fit+holdout), fixed 2 epochs; Dev-A raw macro-F1 per seed " + \
               ", ".join(f"s{s} {f:.4f}" for s, f in zip(seeds, f1s)) + "; logits averaged over seeds as fusion input"
        if k == 3:
            c = log("final_V2_k3_seed1_lc")["controls_dev_macro_f1"]
            note += "; evidence controls (seed 1, official dev): " + ", ".join(f"{n} {v:.4f}" for n, v in c.items())
        rows.append({"tag": f"verifier_final_V2_k{k}_lc", "split_version": f"{SPLIT}: train = train_fit+train_holdout",
                     "retrieval": "R-A" if k else "none", "model": "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli (V2)",
                     "seed": "+".join(map(str, seeds)), "top_k": k, "hyperparameters": f"2 ep, max_len {ml}, {TRAIN_HP}",
                     "dev_macro_f1_raw_reported": round(sum(f1s) / len(f1s), 4), "notes": note + " (mean over seeds, Dev-A)",
                     "prediction_file": f"{OUT}/final_V2_k{k}_seed*_lc/{{dev,test}}_logits.csv"})

    abl = pd.read_csv(os.path.join(ROOT, "member5", "results", "fusion_ablation_results.csv"))
    preds = pd.read_csv(os.path.join(ROOT, "member5", "results", "fusion_dev_b_predictions.csv"))
    claims = load_claims(os.path.join(ROOT, "data"), "val")
    gold = {f"val_{i:05d}": c["label"] for i, c in enumerate(claims)}
    y = [gold[c] for c in preds.claim_id]
    for _, r in abl.iterrows():
        d = per_class(y, preds[r.config])
        rows.append({"tag": f"fusion_{r.config}", "split_version": f"{SPLIT}: fit + select on Dev-A (5-fold x3 grouped CV), scored ONCE on Dev-B (n=1080)",
                     "retrieval": "R-A", "model": f"multinomial LR on [{r.inputs}]", "seed": "n/a",
                     "top_k": 3, "hyperparameters": f"C={r.C}; offsets fitted on Dev-A OOF, kept if gain >= 0.005",
                     "dev_macro_f1_raw_reported": r.dev_b_macro_f1, "class_offsets_[Cf,F]": r.offsets,
                     "notes": f"Dev-A OOF macro-F1 {r.dev_a_oof_macro_f1}; dev columns = Dev-B" +
                              ("; CHOSEN, frozen (member5/results/fusion_frozen_model.pkl)" if r.chosen else
                               "; bootstrap vs F3 in member5/results/fusion_dev_b_bootstrap.json"),
                     "prediction_file": f"member5/results/fusion_dev_b_predictions.csv (column {r.config})", **d})

    no = pd.read_csv(os.path.join(ROOT, "member5", "results", "numeric_only_results.csv"))
    rows.append({"tag": "numeric_only_kill_or_keep", "split_version": f"{SPLIT}: fit on train_fit, scored on train_holdout",
                 "retrieval": "R-A", "model": "multinomial LR, class_weight balanced, on numerical features",
                 "seed": "n/a", "top_k": 3, "hyperparameters": "C by 5-fold grouped CV inside train_fit",
                 "notes": "holdout macro-F1: " + ", ".join(f"{s} {m:.4f}" for s, m in zip(no.system, no.macro_f1)) +
                          "; verdict NOT CLEARLY BETTER than claim-only numeric features (member5/results/numeric_only_results.json)"})

    txt = open(os.path.join(ROOT, "member5", "results", "test_score.txt")).read()
    d = {}
    for c in LBL:
        m = re.search(rf"^\s*{c}\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)", txt, re.M)
        d[f"{c}_P"], d[f"{c}_R"], d[f"{c}_F1"] = map(float, m.groups())
    nums = [int(x) for x in re.findall(r"\d+", re.search(r"\[\[(.*?)\]\]", txt, re.S).group(1))]
    d["confusion_matrix_[True,False,Conflicting]"] = str([nums[0:3], nums[3:6], nums[6:9]])
    d["macro_f1_recomputed"] = float(re.search(r"Macro-F1: ([\d.]+)", txt).group(1))
    rows.append({"tag": "final_test_F3", "split_version": "official test (n=3656), scored ONCE after freezing",
                 "retrieval": "R-A", "model": "F3 fusion: V2 claim-only (3 seeds) + V2 k=3 evidence (2 seeds), LR",
                 "seed": "n/a", "top_k": 3, "hyperparameters": "frozen F3: LR C=1", "class_offsets_[Cf,F]": "(0.2, 0.6)",
                 "notes": "official evaluate_t3.py output in member5/results/test_score.txt; lock file TEST_SCORED.lock; "
                          "baseline EXP-008 test 0.5365", "prediction_file": "predictions/test_predictions.csv", **d})

    have = set(reg.tag)
    nxt = max(int(x.split("-")[1]) for x in reg.experiment_id) + 1
    new = []
    for r in rows:
        if r["tag"] in have:
            continue
        r = {"experiment_id": f"EXP-{nxt:03d}", "owner": OWNER, **r}
        nxt += 1
        new.append(r)
    if not new:
        print("nothing to append")
        return
    out = pd.concat([reg, pd.DataFrame(new)], ignore_index=True)[reg.columns]
    out.to_csv(REG, index=False, encoding="utf-8")
    print(f"appended {len(new)} rows: " + ", ".join(f"{r['experiment_id']} {r['tag']}" for r in new))


if __name__ == "__main__":
    main()
