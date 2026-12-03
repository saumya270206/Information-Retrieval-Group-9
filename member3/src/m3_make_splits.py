"""Task 1+2: claim_ids, group_ids and deterministic grouped+stratified splits.
Train -> train_fit (86%) / train_holdout (14%);  val(dev) -> dev_a / dev_b.
Writes splits/*.csv (claim_id, split, row_index, group_id, label, taxonomy) and
splits/split_summary.json.  No url/doc/claim text is written."""
import argparse, json, os, sys
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
sys.path.insert(0, os.path.dirname(__file__))
from m3_common import load_claims, build_groups

SEED = 20261202

def frame(data_dir, split):
    c = load_claims(data_dir, split)
    g = build_groups(c, split)
    return pd.DataFrame({"claim_id": [x["claim_id"] for x in c], "split": split,
                         "row_index": [x["row_index"] for x in c], "group_id": g,
                         "label": [x.get("label") for x in c],
                         "taxonomy": [x.get("taxonomy") for x in c]})

def grouped_folds(df, n_splits):
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    fold = np.empty(len(df), dtype=int)
    for k, (_, te) in enumerate(sgkf.split(df, df["label"], df["group_id"])):
        fold[te] = k
    return fold

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out", default="splits"); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tr, va = frame(a.data_dir, "train"), frame(a.data_dir, "val")
    # train: 7 folds, fold 0 = holdout (~14.3%)
    f = grouped_folds(tr, 7)
    tr["subset"] = np.where(f == 0, "train_holdout", "train_fit")
    # dev: 20 folds, 7 folds = Dev-B (~35%, target ~1,084 claims)
    f = grouped_folds(va, 20)
    va["subset"] = np.where(f < 7, "dev_b", "dev_a")
    allf = pd.concat([tr, va], ignore_index=True)
    allf.to_csv(f"{a.out}/claim_groups.csv", index=False)
    for s, d in allf.groupby("subset"):
        d[["claim_id", "group_id", "label", "taxonomy"]].to_csv(f"{a.out}/{s}.csv", index=False)
    # checks
    summ = {"seed": SEED, "method": "StratifiedGroupKFold(label; groups=group_id)"}
    for s, d in allf.groupby("subset"):
        summ[s] = {"n_claims": len(d), "n_groups": int(d.group_id.nunique()),
                   "label_frac": d.label.value_counts(normalize=True).round(4).to_dict(),
                   "taxonomy_frac": d.taxonomy.value_counts(normalize=True).round(4).to_dict()}
    for whole, parts in (("train", ["train_fit", "train_holdout"]), ("val", ["dev_a", "dev_b"])):
        g = [set(allf[allf.subset == p].group_id) for p in parts]
        summ[f"group_leak_{parts[0]}_vs_{parts[1]}"] = len(g[0] & g[1])
    json.dump(summ, open(f"{a.out}/split_summary.json", "w"), indent=1)
    print(json.dumps({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk in ("n_claims", "n_groups", "label_frac")}) for k, v in summ.items()}, indent=1))
