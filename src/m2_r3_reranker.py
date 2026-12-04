"""Member 2 / Task 3 - R3: reranker comparison, MiniLM vs BAAI/bge-reranker-base, N = 50 claims.  Needs a GPU.

Both rerankers score the SAME candidates: the claim-only fused top-fuse_k list (BM25 + dense, RRF) that the
existing pipeline reranks.  Only the reranker changes.  Output is cross-encoder-only top-5 (no numeric bonus,
no dedup), so it is compared with RA (= *_rerank.json).  The MiniLM run here must reproduce RA on these claims;
the script prints how many top-5 lists are identical as a check.

Per reranker it writes (rows aligned with the claim file; claims not selected get []):
  {out_dir}/{split}_r3_minilm_ce.json   {out_dir}/{split}_r3_bge_ce.json

Run on Kaggle (repo root, GPU), 50 claims taken from a claim-id list:
  python -m src.m2_r3_reranker --split val --only_ids member2/pilot_100_ids.json --n 50 \
      --out_dir member2/r3_results --cache_dir cache
--n keeps the first N ids of the list in sorted order (deterministic).
"""
import argparse, json, os
import numpy as np

from src.m2_r1_queryfusion import fuse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--corpus_dir", default="data/evidence_corpus")
    ap.add_argument("--split", default="val")
    ap.add_argument("--only_ids", required=True)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--out_dir", default="member2/r3_results")
    ap.add_argument("--cache_dir", default="cache")
    ap.add_argument("--bm25_k", type=int, default=100)
    ap.add_argument("--dense_k", type=int, default=100)
    ap.add_argument("--fuse_k", type=int, default=50)
    ap.add_argument("--final_k", type=int, default=5)
    ap.add_argument("--max_len", type=int, default=192, help="same truncation for both rerankers (fair)")
    ap.add_argument("--encoder", default="BAAI/bge-small-en-v1.5")
    ap.add_argument("--minilm", default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    ap.add_argument("--bge", default="BAAI/bge-reranker-base")
    a = ap.parse_args()

    import torch
    from sentence_transformers import CrossEncoder
    from src.common import load_claims, load_corpus
    from src.retrieve import bm25_search, build_bm25, dense_index, dense_search
    os.makedirs(a.out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ids, texts = load_corpus(a.corpus_dir)
    bm, stem = build_bm25(texts)
    dmodel, demb = dense_index(texts, a.encoder, a.cache_dir, device)
    claims = [c["claim"] for c in load_claims(a.data_dir, a.split)]
    keep = sorted(json.load(open(a.only_ids)))[:a.n]
    sel = [int(c.split("_")[1]) for c in keep]
    print(f"{a.split}: {len(sel)} claims")

    q = [claims[i] for i in sel]
    bd = np.concatenate([bm25_search(bm, stem, q[s:s + 512], a.bm25_k)[0] for s in range(0, len(q), 512)])
    dd = dense_search(dmodel, demb, q, a.dense_k, device)
    cands = {i: fuse("claim", bd[k], dd[k], [], [], a.fuse_k) for k, i in enumerate(sel)}
    pairs = [(claims[i], texts[d]) for i in sel for d in cands[i]]

    out = {}
    for name, model in (("minilm", a.minilm), ("bge", a.bge)):
        ce = CrossEncoder(model, max_length=a.max_len, device=device)
        sc = ce.predict(pairs, batch_size=128, show_progress_bar=True)
        res, p = [[] for _ in claims], 0
        for i in sel:
            s = np.array(sc[p:p + len(cands[i])]); p += len(cands[i])
            o = np.argsort(-s)[:a.final_k]
            res[i] = [{"id": ids[cands[i][j]], "text": texts[cands[i][j]], "score": float(s[j])} for j in o]
        json.dump(res, open(f"{a.out_dir}/{a.split}_r3_{name}_ce.json", "w"))
        out[name] = res
        del ce; torch.cuda.empty_cache()

    base = os.path.join(a.data_dir, "retrieved", f"{a.split}_rerank.json")
    if os.path.exists(base):
        ra = json.load(open(base, encoding="utf-8"))
        same = sum([e["id"] for e in ra[i]] == [e["id"] for e in out["minilm"][i]] for i in sel)
        print(f"MiniLM reproduces RA top-5 list on {same}/{len(sel)} claims")
    same = sum(set(e["id"] for e in out["minilm"][i]) == set(e["id"] for e in out["bge"][i]) for i in sel)
    ov = np.mean([len(set(e["id"] for e in out["minilm"][i]) & set(e["id"] for e in out["bge"][i])) / a.final_k for i in sel])
    print(f"bge vs MiniLM: identical top-5 set on {same}/{len(sel)} claims | mean overlap@5 {ov:.2f}")
    print(f"-> {a.out_dir}/{a.split}_r3_{{minilm,bge}}_ce.json")


if __name__ == "__main__":
    main()
