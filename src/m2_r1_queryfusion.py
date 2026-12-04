"""Member 2 / Task 3 - R1: query-group fusion with a FAIR weighting.  Needs a GPU (Kaggle/Colab).

Background: the earlier sub-question run (retrieve_v2 --decomp_dir, sub_w=0.5, max_sub=3) gave the sub-question
group a total weight of up to 1.5 against 1.0 for the claim. Here every variant has claim-group weight :
sub-group weight = 1 : 1, so any gain is not just "more weight on sub-questions".

Variants (all share the same candidate pool size fuse_k, the same cross-encoder, same lam/dedup):
  claim : claim query only (the baseline pipeline)
  w15   : old setting, claim 1.0 and each sub-question 0.5 (total up to 1.5)           [reference, not fair]
  eq    : RRF, sub-question lists share a total weight equal to the claim lists (1 : 1)
  best  : BEST-RANK aggregation: a passage's sub-question rank = its best (lowest) rank over the sub-questions
          (per modality); that best-rank list gets the same weight as the claim list (1 : 1)

Per variant it writes (all rows aligned with the claim file; claims not in --only_ids get []):
  {out_dir}/{split}_r1_{variant}_ce.json         cross-encoder only, top-5            (compare with RA = *_rerank.json)
  {out_dir}/{split}_r1_{variant}_numdedup.json   CE + lam*numeric + dedup, top-5      (compare with v2l4)
and prints how much each variant moves the top-5 relative to the claim-only variant.

Run (repo root, GPU), pilot claims only (fast):
  python -m src.m2_r1_queryfusion --split val --decomp_dir data/decomposed_questions_with_mapped_bm25_evidence \
      --only_ids member2/pilot/pilot_claim_ids.json --out_dir data/retrieved_r1 --cache_dir cache
Full split: drop --only_ids.
"""
import argparse, json, os
from collections import Counter
import numpy as np

VARIANTS = ["claim", "w15", "eq", "best"]


def rrf_w(lists_weights, k=60, top=50):
    sc = {}
    for rl, w in lists_weights:
        for r, d in enumerate(rl):
            d = int(d)
            sc[d] = sc.get(d, 0.0) + w / (k + r + 1)
    return [d for d, _ in sorted(sc.items(), key=lambda x: -x[1])[:top]]


def best_rank_list(lists, top=100):
    """Order passages by their best (lowest) rank over several ranked lists; ties -> appears in more lists."""
    best, cnt = {}, Counter()
    for rl in lists:
        for r, d in enumerate(rl):
            d = int(d); cnt[d] += 1
            if d not in best or r < best[d]:
                best[d] = r
    return [d for d, _ in sorted(best.items(), key=lambda x: (x[1], -cnt[x[0]]))[:top]]


def fuse(variant, bd_claim, dd_claim, bd_subs, dd_subs, fuse_k=50, sub_w=0.5):
    """bd_*/dd_* : ranked passage-index arrays for the claim and for each sub-question (may be empty list)."""
    n = len(bd_subs)
    if variant == "claim" or n == 0:
        return rrf_w([(bd_claim, 1.0), (dd_claim, 1.0)], top=fuse_k)
    if variant == "w15":
        lw = [(bd_claim, 1.0), (dd_claim, 1.0)] + [(b, sub_w) for b in bd_subs] + [(d, sub_w) for d in dd_subs]
        return rrf_w(lw, top=fuse_k)
    if variant == "eq":
        lw = [(bd_claim, 1.0), (dd_claim, 1.0)] + [(b, 1.0 / n) for b in bd_subs] + [(d, 1.0 / n) for d in dd_subs]
        return rrf_w(lw, top=fuse_k)
    if variant == "best":
        return rrf_w([(bd_claim, 1.0), (dd_claim, 1.0), (best_rank_list(bd_subs), 1.0), (best_rank_list(dd_subs), 1.0)],
                     top=fuse_k)
    raise ValueError(variant)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--corpus_dir", default="data/evidence_corpus")
    ap.add_argument("--decomp_dir", default="data/decomposed_questions_with_mapped_bm25_evidence")
    ap.add_argument("--split", default="val")
    ap.add_argument("--only_ids", default=None, help="json list of claim_ids (e.g. the 40 pilot claims)")
    ap.add_argument("--out_dir", default="data/retrieved_r1")
    ap.add_argument("--cache_dir", default="cache")
    ap.add_argument("--variants", nargs="+", default=VARIANTS)
    ap.add_argument("--bm25_k", type=int, default=100)
    ap.add_argument("--dense_k", type=int, default=100)
    ap.add_argument("--fuse_k", type=int, default=50)
    ap.add_argument("--final_k", type=int, default=5)
    ap.add_argument("--max_sub", type=int, default=3)
    ap.add_argument("--lam", type=float, default=4.0)
    ap.add_argument("--dedup_thr", type=float, default=0.8)
    ap.add_argument("--encoder", default="BAAI/bge-small-en-v1.5")
    ap.add_argument("--reranker", default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    a = ap.parse_args()

    import torch
    from sentence_transformers import CrossEncoder
    from src.common import load_claims, load_corpus
    from src.numeric import extract_numbers, numeric_overlap
    from src.retrieve import bm25_search, build_bm25, dense_index, dense_search
    from src.retrieve_v2 import dedup, load_decomp, norm_key
    os.makedirs(a.out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ids, texts = load_corpus(a.corpus_dir)
    bm, stem = build_bm25(texts)
    dmodel, demb = dense_index(texts, a.encoder, a.cache_dir, device)
    ce = CrossEncoder(a.reranker, max_length=192, device=device)

    claims = [c["claim"] for c in load_claims(a.data_dir, a.split)]
    decomp = load_decomp(a.decomp_dir, a.split)
    sel = list(range(len(claims)))
    if a.only_ids:
        keep = set(json.load(open(a.only_ids)))
        sel = [i for i in sel if f"{a.split}_{i:05d}" in keep]
    print(f"{a.split}: {len(sel)} claims | with sub-questions: {sum(norm_key(claims[i]) in decomp for i in sel)}")

    queries, starts = [], {}
    for i in sel:
        starts[i] = len(queries)
        queries.append(claims[i])
        queries += decomp.get(norm_key(claims[i]), [])[:a.max_sub]
    starts[None] = len(queries)
    order = sel + [None]
    bd = np.concatenate([bm25_search(bm, stem, queries[s:s + 512], a.bm25_k)[0] for s in range(0, len(queries), 512)])
    dd = dense_search(dmodel, demb, queries, a.dense_k, device)

    fused = {v: {} for v in a.variants}
    for k_, i in enumerate(sel):
        s, e = starts[i], starts[order[k_ + 1]]
        for v in a.variants:
            fused[v][i] = fuse(v, bd[s], dd[s], [bd[q] for q in range(s + 1, e)], [dd[q] for q in range(s + 1, e)], a.fuse_k)

    pairs = sorted({(i, d) for v in a.variants for i in sel for d in fused[v][i]})
    sc = ce.predict([(claims[i], texts[d]) for i, d in pairs], batch_size=256, show_progress_bar=True)
    ce_score = {p: float(s) for p, s in zip(pairs, sc)}

    results = {v: {"ce": [[] for _ in claims], "nd": [[] for _ in claims]} for v in a.variants}
    for i in sel:
        cn = extract_numbers(claims[i])
        for v in a.variants:
            cand = fused[v][i]
            base = np.array([ce_score[(i, d)] for d in cand])
            num = np.array([numeric_overlap(cn, extract_numbers(texts[d])) for d in cand])
            for key, s, thr in (("ce", base, 1.0), ("nd", base + a.lam * num, a.dedup_thr)):
                o = np.argsort(-s)
                kept = dedup([cand[j] for j in o], texts, thr)[:a.final_k]
                so = {cand[j]: s[j] for j in range(len(cand))}
                results[v][key][i] = [{"id": ids[d], "text": texts[d], "score": float(so[d])} for d in kept]
    for v in a.variants:
        for key, name in (("ce", "ce"), ("nd", "numdedup")):
            json.dump(results[v][key], open(f"{a.out_dir}/{a.split}_r1_{v}_{name}.json", "w"))

    print("\nmovement of the CE-only top-5 relative to the 'claim' variant:")
    for v in a.variants:
        if v == "claim" or "claim" not in a.variants:
            continue
        same = ov = 0
        for i in sel:
            x = [e["id"] for e in results["claim"]["ce"][i]]; y = [e["id"] for e in results[v]["ce"][i]]
            same += set(x) == set(y); ov += len(set(x) & set(y)) / max(1, len(x))
        print(f"  {v:5s} identical top-5 set: {same / len(sel):.1%} | mean overlap@5: {ov / len(sel):.2f}")
    print(f"-> {a.out_dir}/{a.split}_r1_<variant>_{{ce,numdedup}}.json")


if __name__ == "__main__":
    main()
