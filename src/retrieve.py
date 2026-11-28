"""Evidence retrieval: BM25 -> (+dense, RRF fusion) -> cross-encoder rerank.
Writes data/retrieved/{split}_{bm25,hybrid,rerank}.json  (top `final_k` per claim)."""
import argparse, json, os
import numpy as np
from tqdm import tqdm
from src.common import load_claims, load_corpus


def build_bm25(texts):
    import bm25s, Stemmer
    stem = Stemmer.Stemmer("english")
    tok = bm25s.tokenize(texts, stopwords="en", stemmer=stem, show_progress=True)
    r = bm25s.BM25(); r.index(tok)
    return r, stem


def bm25_search(r, stem, queries, k):
    import bm25s
    qt = bm25s.tokenize(queries, stopwords="en", stemmer=stem, show_progress=False)
    docs, scores = r.retrieve(qt, k=k, n_threads=4, show_progress=False)
    return np.asarray(docs), np.asarray(scores)


def dense_index(texts, name, cache, device):
    import torch
    from sentence_transformers import SentenceTransformer
    path = os.path.join(cache, f"dense_{name.replace('/', '_')}.npy")
    model = SentenceTransformer(name, device=device)
    model.max_seq_length = 128
    if device == "cuda":
        model.half()
    if os.path.exists(path):
        emb = np.load(path)
    else:
        emb = model.encode(texts, batch_size=256, normalize_embeddings=True,
                           convert_to_numpy=True, show_progress_bar=True).astype(np.float16)
        np.save(path, emb)
    t = torch.from_numpy(emb).to(device)
    return model, (t if device == "cuda" else t.float())


def dense_search(model, emb, queries, k, device):
    q = model.encode(["Represent this sentence for searching relevant passages: " + x for x in queries],
                     batch_size=256, normalize_embeddings=True, convert_to_tensor=True).to(device).to(emb.dtype)
    idx = []
    for s in range(0, len(q), 256):
        sc = q[s:s + 256] @ emb.T
        idx.append(sc.topk(k, dim=1).indices.cpu().numpy())
    return np.concatenate(idx)


def rrf(rank_lists, k=60, top=50):
    sc = {}
    for rl in rank_lists:
        for r, d in enumerate(rl):
            sc[d] = sc.get(d, 0.0) + 1.0 / (k + r + 1)
    return [d for d, _ in sorted(sc.items(), key=lambda x: -x[1])[:top]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--corpus_dir", default="data/evidence_corpus")
    ap.add_argument("--out_dir", default="data/retrieved")
    ap.add_argument("--cache_dir", default="cache")
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--bm25_k", type=int, default=100)
    ap.add_argument("--dense_k", type=int, default=100)
    ap.add_argument("--fuse_k", type=int, default=50, help="candidates passed to the reranker")
    ap.add_argument("--final_k", type=int, default=5)
    ap.add_argument("--encoder", default="BAAI/bge-small-en-v1.5")
    ap.add_argument("--reranker", default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    ap.add_argument("--no_dense", action="store_true")
    ap.add_argument("--no_rerank", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True); os.makedirs(a.cache_dir, exist_ok=True)

    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ids, texts = load_corpus(a.corpus_dir)
    print(f"corpus: {len(texts)} snippets | device: {device}")

    bm, stem = build_bm25(texts)
    dmodel = demb = None
    if not a.no_dense:
        dmodel, demb = dense_index(texts, a.encoder, a.cache_dir, device)
    ce = None
    if not a.no_rerank:
        from sentence_transformers import CrossEncoder
        ce = CrossEncoder(a.reranker, max_length=192, device=device)

    def pack(order, scores=None):
        scores = [None] * len(order) if scores is None else scores
        return [{"id": ids[d], "text": texts[d], "score": None if s is None else float(s)}
                for d, s in zip(order, scores)]

    for split in a.splits:
        claims = [c["claim"] for c in load_claims(a.data_dir, split)]
        print(f"== {split}: {len(claims)} claims")
        bdocs, bsc = [], []
        for s in tqdm(range(0, len(claims), 512), desc="bm25"):
            d, sc = bm25_search(bm, stem, claims[s:s + 512], a.bm25_k)
            bdocs.append(d); bsc.append(sc)
        bdocs, bsc = np.concatenate(bdocs), np.concatenate(bsc)
        ddocs = dense_search(dmodel, demb, claims, a.dense_k, device) if dmodel is not None else None

        out_bm25 = [pack(bdocs[i][:a.final_k], bsc[i][:a.final_k]) for i in range(len(claims))]
        fused = [rrf([list(bdocs[i])] + ([list(ddocs[i])] if ddocs is not None else []), top=a.fuse_k)
                 for i in range(len(claims))]
        out_hyb = [pack(f[:a.final_k]) for f in fused]
        json.dump(out_bm25, open(f"{a.out_dir}/{split}_bm25.json", "w"))
        json.dump(out_hyb, open(f"{a.out_dir}/{split}_hybrid.json", "w"))

        if ce is not None:
            pairs = [(claims[i], texts[d]) for i, f in enumerate(fused) for d in f]
            scores = ce.predict(pairs, batch_size=256, show_progress_bar=True)
            per, pos = [], 0
            for f in fused:
                sc = np.asarray(scores[pos:pos + len(f)]); pos += len(f)
                o = np.argsort(-sc)[:a.final_k]
                per.append(pack([f[j] for j in o], [sc[j] for j in o]))
            json.dump(per, open(f"{a.out_dir}/{split}_rerank.json", "w"))
        print(f"   saved to {a.out_dir}")


if __name__ == "__main__":
    main()
