"""Proxy retrieval metric (MRR@1, MRR@5, Recall@5).
No gold evidence labels exist, so a snippet is *proxy-relevant* to a claim if
  (a) it contains ALL numbers of the claim (after normalisation), and
  (b) it shares >= min_kw of the claim's content words.
Only claims that contain a number are scored.  CAVEAT: the numeric-boost variants optimise a
similar signal, so the proxy favours them; confirm with downstream macro-F1."""
import argparse, csv, json, os, re
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from src.common import load_claims
from src.numeric import extract_numbers


def content(t):
    return {w for w in re.findall(r"[a-z]{3,}", t.lower()) if w not in ENGLISH_STOP_WORDS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--evid_dir", default="data/retrieved")
    ap.add_argument("--split", default="val")
    ap.add_argument("--modes", nargs="+", default=["bm25", "hybrid", "rerank"])
    ap.add_argument("--min_kw", type=float, default=0.4)
    a = ap.parse_args()
    claims = load_claims(a.data_dir, a.split)
    os.makedirs("results", exist_ok=True)
    new = not os.path.exists("results/proxy_mrr.csv")
    print(f"{'mode':<22}{'MRR@1':>8}{'MRR@5':>8}{'Rec@5':>8}{'#claims':>9}")
    with open("results/proxy_mrr.csv", "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["split", "mode", "min_kw", "mrr1", "mrr5", "recall5", "n"])
        for mode in a.modes:
            recs = json.load(open(f"{a.evid_dir}/{a.split}_{mode}.json", encoding="utf-8"))
            r1 = r5 = rc = n = 0
            for c, r in zip(claims, recs):
                cn = extract_numbers(c["claim"])
                if not cn:
                    continue
                ck = content(c["claim"]); n += 1
                for j, e in enumerate(r[:5]):
                    if cn <= extract_numbers(e["text"]) and len(ck & content(e["text"])) / max(1, len(ck)) >= a.min_kw:
                        r5 += 1 / (j + 1); r1 += (j == 0); rc += 1
                        break
            row = (r1 / n, r5 / n, rc / n)
            print(f"{mode:<22}{row[0]:8.4f}{row[1]:8.4f}{row[2]:8.4f}{n:9d}")
            w.writerow([a.split, mode, a.min_kw, *[round(x, 4) for x in row], n])


if __name__ == "__main__":
    main()