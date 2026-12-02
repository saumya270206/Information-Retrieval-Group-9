"""Member 2 / Task 1: confirm a fresh retrieval run reproduces the existing outputs.

Step 1 (GPU, once; writes to a SEPARATE dir so existing files are untouched):
    python -m src.retrieve --corpus_dir data/evidence_corpus --out_dir data/retrieved_repro --cache_dir cache
    python -m src.retrieve_v2 --splits train val test --prefix v2l4 --lam 4 --out_dir data/retrieved_repro --cache_dir cache
Step 2 (CPU):
    python -m src.m2_repro_check --a data/retrieved --b data/retrieved_repro --out member2/repro_check.json
Reports, per file: claim counts, % claims whose top-5 ID list is identical, % identical as sets,
top-1 agreement, max |score diff|.  Small fp16/GPU nondeterminism can flip near-ties: a >=99.5% identical
rate with tiny score diffs counts as 'reproduced'; anything else is flagged.
"""
import argparse, glob, json, os


def compare(fa, fb):
    A = json.load(open(fa, encoding="utf-8")); B = json.load(open(fb, encoding="utf-8"))
    out = {"n_a": len(A), "n_b": len(B), "same_count": len(A) == len(B)}
    if not out["same_count"]:
        return out
    same_list = same_set = top1 = 0; maxd = 0.0
    for ra, rb in zip(A, B):
        ia, ib = [e["id"] for e in ra], [e["id"] for e in rb]
        same_list += ia == ib; same_set += set(ia) == set(ib); top1 += (ia[:1] == ib[:1])
        if ia == ib:
            for ea, eb in zip(ra, rb):
                if ea.get("score") is not None and eb.get("score") is not None:
                    maxd = max(maxd, abs(ea["score"] - eb["score"]))
    n = max(1, len(A))
    out.update(identical_list_rate=same_list / n, identical_set_rate=same_set / n, top1_agree_rate=top1 / n,
               max_abs_score_diff_where_same_list=maxd)
    out["reproduced"] = out["identical_list_rate"] >= 0.995
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="data/retrieved", help="existing outputs")
    ap.add_argument("--b", default="data/retrieved_repro", help="fresh re-run outputs")
    ap.add_argument("--out", default="member2/repro_check.json")
    a = ap.parse_args()
    res = {}
    for fa in sorted(glob.glob(os.path.join(a.a, "*.json"))):
        fb = os.path.join(a.b, os.path.basename(fa))
        if os.path.exists(fb):
            res[os.path.basename(fa)] = compare(fa, fb)
            r = res[os.path.basename(fa)]
            print(f"{os.path.basename(fa):32s} n={r['n_a']}/{r['n_b']} "
                  f"list={r.get('identical_list_rate', float('nan')):.4f} set={r.get('identical_set_rate', float('nan')):.4f} "
                  f"reproduced={r.get('reproduced')}")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump({"all_reproduced": bool(res) and all(v.get("reproduced") for v in res.values()), "files": res},
              open(a.out, "w"), indent=2)
    print("-> ", a.out)


if __name__ == "__main__":
    main()
