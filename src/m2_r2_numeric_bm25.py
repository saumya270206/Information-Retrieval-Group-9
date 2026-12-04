"""Member 2 / Task 3 - R2: numeric-aware BM25 (completed by Member 5).  Runs on CPU.

Canonical numeric tokens from Member 5's normaliser (src/numeric_reasoning.canonical_numeric_tokens:
'40,000' -> num_40000, '5 percent' -> pct_5, '$1.2bn' -> cur_dollar_1200000000, ...) are APPENDED to the BM25 text of
every corpus passage and every query.  Nothing else changes: same bm25s tokeniser/stemmer/stopwords as
src/retrieve.py, no relevance bonus, and the tokens are NOT given to the dense encoder or the reranker (plan, R2).

Two outputs per split (rows aligned with the claim file; claims not selected get []):
  {out_dir}/{split}_r2_bm25.json   numeric-aware BM25 top-5          (compare with BM25)
  {out_dir}/{split}_r2_ce.json     R2 BM25 + dense -> RRF top-50 -> MiniLM rerank top-5   (compare with RA)
The dense index is the cached one from src/m2_r3_reranker.py / src/retrieve.py (cache/dense_*.npy).

  python -m src.m2_r2_numeric_bm25 --split val --only_ids member2/pilot/pilot_claim_ids.json --n 40
"""
import argparse, json, os
from multiprocessing import Pool

import numpy as np


def _tok(text):
    from src.numeric_reasoning import canonical_numeric_tokens
    return " ".join(canonical_numeric_tokens(text, is_snippet=True))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--corpus_dir", default="data/evidence_corpus")
    ap.add_argument("--split", default="val")
    ap.add_argument("--only_ids", required=True)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--out_dir", default="member2/r2_results")
    ap.add_argument("--cache_dir", default="cache")
    ap.add_argument("--bm25_k", type=int, default=100)
    ap.add_argument("--dense_k", type=int, default=100)
    ap.add_argument("--fuse_k", type=int, default=50)
    ap.add_argument("--final_k", type=int, default=5)
    ap.add_argument("--encoder", default="BAAI/bge-small-en-v1.5")
    ap.add_argument("--reranker", default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = ap.parse_args()

    import torch
    from sentence_transformers import CrossEncoder
    from src.common import load_claims, load_corpus
    from src.m2_r1_queryfusion import fuse
    from src.numeric_reasoning import canonical_numeric_tokens
    from src.retrieve import bm25_search, build_bm25, dense_index, dense_search
    os.makedirs(a.out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ids, texts = load_corpus(a.corpus_dir)
    tok_cache = os.path.join(a.cache_dir, "r2_numeric_tokens.json")
    if os.path.exists(tok_cache):
        num = json.load(open(tok_cache))
    else:
        with Pool(a.workers) as p:
            num = p.map(_tok, texts, chunksize=512)
        os.makedirs(a.cache_dir, exist_ok=True)
        json.dump(num, open(tok_cache, "w"))
    print(f"corpus {len(texts)}; passages with numeric tokens: {sum(bool(x) for x in num)}")
    bm, stem = build_bm25([t + " " + n if n else t for t, n in zip(texts, num)])
    dmodel, demb = dense_index(texts, a.encoder, a.cache_dir, device)          # dense side unchanged (plain text)

    claims = [c["claim"] for c in load_claims(a.data_dir, a.split)]
    keep = sorted(json.load(open(a.only_ids)))[:a.n]
    sel = [int(c.split("_")[1]) for c in keep]
    q_bm = [claims[i] + " " + " ".join(canonical_numeric_tokens(claims[i])) for i in sel]
    q = [claims[i] for i in sel]
    bd, bs = bm25_search(bm, stem, q_bm, a.bm25_k)
    dd = dense_search(dmodel, demb, q, a.dense_k, device)
    pack = lambda d, s: {"id": ids[d], "text": texts[d], "score": None if s is None else float(s)}

    out_bm = [[] for _ in claims]
    for k, i in enumerate(sel):
        out_bm[i] = [pack(d, s) for d, s in zip(bd[k][:a.final_k], bs[k][:a.final_k])]
    json.dump(out_bm, open(os.path.join(a.out_dir, f"{a.split}_r2_bm25.json"), "w"))

    cands = {i: fuse("claim", bd[k], dd[k], [], [], a.fuse_k) for k, i in enumerate(sel)}
    ce = CrossEncoder(a.reranker, max_length=192, device=device)
    pairs = [(claims[i], texts[d]) for i in sel for d in cands[i]]                # reranker sees plain text
    sc = ce.predict(pairs, batch_size=128, show_progress_bar=True)
    out, p = [[] for _ in claims], 0
    for i in sel:
        s = np.array(sc[p:p + len(cands[i])]); p += len(cands[i])
        o = np.argsort(-s)[:a.final_k]
        out[i] = [pack(cands[i][j], s[j]) for j in o]
    json.dump(out, open(os.path.join(a.out_dir, f"{a.split}_r2_ce.json"), "w"))

    base = os.path.join(a.data_dir, "retrieved", f"{a.split}_rerank.json")
    if os.path.exists(base):
        ra = json.load(open(base, encoding="utf-8"))
        ov = np.mean([len({e["id"] for e in ra[i]} & {e["id"] for e in out[i]}) / a.final_k for i in sel])
        print(f"R2_ce vs RA: mean overlap@5 {ov:.2f} on {len(sel)} claims")
    print(f"-> {a.out_dir}/{a.split}_r2_{{bm25,ce}}.json")


if __name__ == "__main__":
    main()
