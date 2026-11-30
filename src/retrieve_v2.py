"""Person A: improved retrieval.
  1. numeric-aware rerank  : final = cross-encoder score + lam * (fraction of claim numbers found in snippet)
  2. near-duplicate removal: drop snippets with Jaccard >= dedup_thr to an already selected one
  3. optional sub-question queries (decomposed questions) fused with the claim query via weighted RRF
One run writes three files per split (cross-encoder scores are shared, so this is cheap):
  {split}_{prefix}_ce.json         cross-encoder only
  {split}_{prefix}_num.json        + numeric boost
  {split}_{prefix}_numdedup.json   + numeric boost + dedup
"""
import argparse, glob, json, os, re
import numpy as np
from tqdm import tqdm
from src.common import load_claims, load_corpus
from src.numeric import extract_numbers, numeric_overlap

ALIASES = {"train": ["train"], "val": ["val", "dev"], "test": ["test"]}
Q_KEYS = ("questions", "evidences", "decomposed_questions", "sub_questions", "subquestions", "decomposed", "queries")


def norm_key(s):
    return re.sub(r"\s+", " ", str(s).strip().lower())


# ------------------------------------------------- decomposed questions ----
def _qs(rec):
    """Question strings only. (train/dev records also hold 'top_k_doc' passages; those are never read.)"""
    for k in Q_KEYS:
        if k in rec:
            v = rec[k]
            items = [v] if isinstance(v, str) else v
            out = []
            for x in items:
                if isinstance(x, dict):
                    x = next((x[kk] for kk in ("questions", "question", "q", "text") if kk in x), None)
                if isinstance(x, str) and x.strip():
                    out.append(x.strip())
            return out
    return []


def _records(obj):
    if isinstance(obj, list):
        for r in obj:
            if isinstance(r, dict) and "claim" in r:
                yield r["claim"], _qs(r)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, dict):
                yield v.get("claim", k), _qs(v)
            elif isinstance(v, list):
                yield k, _qs({"questions": v})


def load_decomp(d, split):
    files = [p for p in glob.glob(os.path.join(d, "**", "*.json"), recursive=True)
             if any(a in os.path.basename(p).lower() for a in ALIASES[split])]
    out = {}
    for p in files:
        for claim, qs in _records(json.load(open(p, encoding="utf-8"))):
            if qs:
                out[norm_key(claim)] = qs
    if not out:
        raise RuntimeError(f"No sub-questions parsed for '{split}' from {d} (files tried: {files}). "
                           f"Run `python -m src.retrieve_v2 --peek_decomp {d}` and adapt _qs/_records.")
    return out


def peek(d):
    for p in sorted(glob.glob(os.path.join(d, "**", "*.json"), recursive=True)):
        obj = json.load(open(p, encoding="utf-8"))
        first = obj[0] if isinstance(obj, list) and obj else (next(iter(obj.items())) if isinstance(obj, dict) else obj)
        print(f"{p}\n   type={type(obj).__name__} len={len(obj)}\n   first={str(first)[:400]}\n")


# ------------------------------------------------------------ utilities ----
def rrf_w(lists_weights, k=60, top=50):
    sc = {}
    for rl, w in lists_weights:
        for r, d in enumerate(rl):
            d = int(d)
            sc[d] = sc.get(d, 0.0) + w / (k + r + 1)
    return [d for d, _ in sorted(sc.items(), key=lambda x: -x[1])[:top]]


def dedup(order, texts, thr):
    if thr >= 1.0:
        return list(order)
    kept, toks = [], []
    for d in order:
        t = set(re.findall(r"\w+", texts[d].lower()))
        if any(len(t & u) / max(1, len(t | u)) >= thr for u in toks):
            continue
        kept.append(d); toks.append(t)
    return kept


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--corpus_dir", default="data/evidence_corpus")
    ap.add_argument("--out_dir", default="data/retrieved")
    ap.add_argument("--cache_dir", default="cache")
    ap.add_argument("--splits", nargs="+", default=["val"])
    ap.add_argument("--prefix", default="v2")
    ap.add_argument("--bm25_k", type=int, default=100)
    ap.add_argument("--dense_k", type=int, default=100)
    ap.add_argument("--fuse_k", type=int, default=50)
    ap.add_argument("--final_k", type=int, default=5)
    ap.add_argument("--lam", type=float, default=2.0, help="weight of numeric overlap vs cross-encoder logit")
    ap.add_argument("--dedup_thr", type=float, default=0.8, help="Jaccard threshold; 1.0 disables dedup")
    ap.add_argument("--encoder", default="BAAI/bge-small-en-v1.5")
    ap.add_argument("--reranker", default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    ap.add_argument("--decomp_dir", default=None, help="enable sub-question queries")
    ap.add_argument("--max_sub", type=int, default=3)
    ap.add_argument("--sub_w", type=float, default=0.5, help="RRF weight of sub-question lists")
    ap.add_argument("--no_dense", action="store_true")
    ap.add_argument("--peek_decomp", default=None, help="print structure of the decomposed-question files and exit")
    a = ap.parse_args()
    if a.peek_decomp:
        return peek(a.peek_decomp)

    import torch
    from sentence_transformers import CrossEncoder
    from src.retrieve import bm25_search, build_bm25, dense_index, dense_search
    os.makedirs(a.out_dir, exist_ok=True); os.makedirs(a.cache_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ids, texts = load_corpus(a.corpus_dir)
    print(f"corpus: {len(texts)} snippets | device: {device}")
    bm, stem = build_bm25(texts)
    dmodel = demb = None
    if not a.no_dense:
        dmodel, demb = dense_index(texts, a.encoder, a.cache_dir, device)
    ce = CrossEncoder(a.reranker, max_length=192, device=device)
    num_cache = {}

    def snip_nums(d):
        if d not in num_cache:
            num_cache[d] = extract_numbers(texts[d])
        return num_cache[d]

    def pack(order, scores):
        return [{"id": ids[d], "text": texts[d], "score": float(s)} for d, s in zip(order, scores)]

    for split in a.splits:
        claims = [c["claim"] for c in load_claims(a.data_dir, split)]
        decomp = load_decomp(a.decomp_dir, split) if a.decomp_dir else {}
        if a.decomp_dir:
            hit = sum(norm_key(c) in decomp for c in claims)
            print(f"== {split}: sub-questions found for {hit}/{len(claims)} claims")
        queries, starts = [], []
        for c in claims:
            starts.append(len(queries))
            queries.append(c)
            queries += decomp.get(norm_key(c), [])[:a.max_sub]
        starts.append(len(queries))
        print(f"== {split}: {len(claims)} claims, {len(queries)} queries")

        bd = np.concatenate([bm25_search(bm, stem, queries[s:s + 512], a.bm25_k)[0]
                             for s in tqdm(range(0, len(queries), 512), desc="bm25")])
        dd = dense_search(dmodel, demb, queries, a.dense_k, device) if dmodel is not None else None

        fused = []
        for i in range(len(claims)):
            lw = []
            for q in range(starts[i], starts[i + 1]):
                w = 1.0 if q == starts[i] else a.sub_w
                lw.append((bd[q], w))
                if dd is not None:
                    lw.append((dd[q], w))
            fused.append(rrf_w(lw, top=a.fuse_k))

        pairs = [(claims[i], texts[d]) for i, f in enumerate(fused) for d in f]
        scores = np.asarray(ce.predict(pairs, batch_size=256, show_progress_bar=True))

        outs = {"ce": [], "num": [], "numdedup": []}
        pos, stats = 0, []
        for i, f in enumerate(fused):
            sc = scores[pos:pos + len(f)]; pos += len(f)
            cn = extract_numbers(claims[i])
            nm = np.array([numeric_overlap(cn, snip_nums(d)) for d in f])
            stats.append(nm.max() if len(nm) else 0.0)
            for name, s, dd_thr in (("ce", sc, 1.0), ("num", sc + a.lam * nm, 1.0),
                                    ("numdedup", sc + a.lam * nm, a.dedup_thr)):
                o = np.argsort(-s)
                ordered = dedup([f[j] for j in o], texts, dd_thr)[:a.final_k]
                score_of = {f[j]: s[j] for j in range(len(f))}
                outs[name].append(pack(ordered, [score_of[d] for d in ordered]))
        for name, recs in outs.items():
            json.dump(recs, open(f"{a.out_dir}/{split}_{a.prefix}_{name}.json", "w"))
        print(f"   saved {a.prefix}_ce / _num / _numdedup for {split}; "
              f"{np.mean(np.array(stats) > 0):.1%} of claims have a candidate sharing a number")


if __name__ == "__main__":
    main()