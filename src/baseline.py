"""CPU baseline: TF-IDF + logistic regression (claim only, or claim + retrieved evidence)."""
import argparse, csv, os
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from src.common import L2I, load_claims, load_evidence, macro_f1

ap = argparse.ArgumentParser()
ap.add_argument("--data_dir", default="data"); ap.add_argument("--evid_dir", default="data/retrieved")
ap.add_argument("--evidence", default="none"); ap.add_argument("--top_k", type=int, default=5)
a = ap.parse_args()
tr, va = load_claims(a.data_dir, "train"), load_claims(a.data_dir, "val")


def txt(cl, split):
    ev = load_evidence(a.evid_dir, split, a.evidence, len(cl), a.top_k)
    return [c["claim"] + " || " + e for c, e in zip(cl, ev)]


vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
Xtr = vec.fit_transform(txt(tr, "train")); Xva = vec.transform(txt(va, "val"))
ytr = [L2I[x["label"]] for x in tr]; yva = np.array([L2I[x["label"]] for x in va])
clf = LogisticRegression(max_iter=2000, class_weight="balanced", C=2.0).fit(Xtr, ytr)
f1 = macro_f1(yva, clf.predict(Xva))
print(f"TF-IDF+LR [{a.evidence}] dev macro-F1 = {f1:.4f}")
os.makedirs("results", exist_ok=True)
new = not os.path.exists("results/results.csv")
with open("results/results.csv", "a", newline="") as f:
    w = csv.writer(f)
    if new:
        w.writerow(["tag", "evidence", "top_k", "dev_f1_raw", "dev_f1_tuned", "bias"])
    w.writerow([f"tfidf_lr_{a.evidence}", a.evidence, a.top_k, round(f1, 4), "", ""])
