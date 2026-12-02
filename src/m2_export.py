"""Member 2 / Task 1: evidence export + retrieval manifest (+ integrity checks).  CPU only, no retrieval.

Exports, per split, with claim_id, rank, score, passage_id (and snippet_date if the corpus has it):
    RA_top3, RA_top5  <- data/retrieved/{split}_rerank.json  (top-3 is a slice of top-5; no new retrieval)
    v2l4_top3, v2l4_top5 <- data/retrieved/{split}_v2l4_numdedup.json
    (extra systems via --systems NAME=file_suffix, e.g. BM25=bm25 HYBRID=hybrid)
Writes (out_dir, default member2/evidence_export):
    evidence_{split}_{SYS}.csv    long format, NO text (small)       claim_id,split,row_index,system,k,rank,score,passage_id,snippet_date
    evidence_{split}_{SYS}.json   with text, one record per claim    [{claim_id,row_index,claim,evidence:[{rank,score,passage_id,snippet_date,text}]}]
    retrieval_manifest.json       fingerprints, models, k, cache, files, integrity results
Claim text is the original claim; label/url/doc are NEVER exported.

Run from repo root:
    python -m src.m2_export --data_dir data --corpus_dir data/evidence_corpus --evid_dir data/retrieved \
        --cache_dir cache --out_dir member2/evidence_export
"""
import argparse, csv, datetime, json, os, platform, sys
from src.common import load_claims
from src.m2_common import (assert_same_as_loader, claim_id, corpus_files, corpus_fingerprint,
                           load_corpus_full, ordered_id_fingerprint, score_stats, sha256_file)

DEFAULT_SYSTEMS = {"RA": "rerank", "v2l4": "v2l4_numdedup"}
KS = {"RA": (3, 5), "v2l4": (3, 5)}
EXPECTED = {"corpus": 426740, "val": 3084, "test": 3656}   # val/test derived from README confusion-matrix sums
DEFAULT_MODELS = {"encoder": "BAAI/bge-small-en-v1.5", "encoder_max_seq_len": 128,
                  "reranker": "cross-encoder/ms-marco-MiniLM-L-6-v2", "reranker_max_len": 192,
                  "bm25": "bm25s + english stopwords + PyStemmer(english)", "fusion": "RRF k=60",
                  "bm25_k": 100, "dense_k": 100, "fuse_k": 50, "final_k": 5,
                  "v2l4": {"lam": 4.0, "dedup_jaccard": 0.8, "numeric": "src/numeric.py fraction of claim numbers in snippet"}}


def validate(recs, split, system, k_max, corpus_text, n_claims):
    """Integrity checks on one retrieved file. Returns dict of counts (all problems should be 0)."""
    p = {"n_records": len(recs), "n_claims_expected": n_claims, "count_ok": len(recs) == n_claims,
         "empty_lists": 0, "longer_than_k": 0, "dup_ids_in_list": 0, "id_not_in_corpus": 0,
         "text_mismatch": 0, "score_not_sorted": 0, "short_lists_lt_k": 0}
    for r in recs:
        if not r: p["empty_lists"] += 1
        if len(r) > k_max: p["longer_than_k"] += 1
        if 0 < len(r) < k_max: p["short_lists_lt_k"] += 1
        ids = [e["id"] for e in r]
        if len(set(ids)) != len(ids): p["dup_ids_in_list"] += 1
        sc = [e["score"] for e in r if e.get("score") is not None]
        if system in ("rerank", "v2l4_numdedup") and any(a < b - 1e-6 for a, b in zip(sc, sc[1:])):
            p["score_not_sorted"] += 1
        for e in r:
            t = corpus_text.get(str(e["id"]))
            if t is None: p["id_not_in_corpus"] += 1
            elif t.strip() != str(e["text"]).strip(): p["text_mismatch"] += 1
    p["ok"] = p["count_ok"] and all(p[x] == 0 for x in ("longer_than_k", "dup_ids_in_list", "id_not_in_corpus", "text_mismatch", "score_not_sorted"))
    return p


def export_one(claims, recs, split, name, suffix, k, out_dir, date_of):
    rows, js = [], []
    for i, (c, r) in enumerate(zip(claims, recs)):
        cid = claim_id(split, i)
        ev = []
        for rank, e in enumerate(r[:k], 1):
            pid = str(e["id"]); d = date_of.get(pid)
            rows.append([cid, split, i, name, k, rank, e.get("score"), pid, d or ""])
            ev.append({"rank": rank, "score": e.get("score"), "passage_id": pid, "snippet_date": d, "text": e["text"]})
        js.append({"claim_id": cid, "row_index": i, "claim": c["claim"], "evidence": ev})
    base = os.path.join(out_dir, f"evidence_{split}_{name}_top{k}")
    with open(base + ".csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["claim_id", "split", "row_index", "system", "k", "rank", "score", "passage_id", "snippet_date"])
        w.writerows(rows)
    json.dump(js, open(base + ".json", "w", encoding="utf-8"))
    return base


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--corpus_dir", default="data/evidence_corpus")
    ap.add_argument("--evid_dir", default="data/retrieved")
    ap.add_argument("--cache_dir", default="cache")
    ap.add_argument("--out_dir", default="member2/evidence_export")
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--systems", nargs="*", default=[], help="extra NAME=suffix, e.g. BM25=bm25 HYBRID=hybrid")
    ap.add_argument("--expect_corpus", type=int, default=EXPECTED["corpus"])
    ap.add_argument("--skip_cache_hash", action="store_true", help="skip hashing the (large) dense cache")
    ap.add_argument("--allow_mismatch", action="store_true", help="do not exit non-zero on failed integrity checks")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    systems = dict(DEFAULT_SYSTEMS)
    for s in a.systems:
        n, suf = s.split("="); systems[n] = suf; KS.setdefault(n, (5,))

    print("loading corpus (keeps snippet_date)...")
    full = load_corpus_full(a.corpus_dir)
    ids, texts, dates = full["ids"], full["texts"], full["dates"]
    assert_same_as_loader(a.corpus_dir, full)
    n = len(ids)
    print(f"corpus: {n} passages (expected {a.expect_corpus}) | records seen {full['n_records_seen']} | "
          f"snippet_date present on {sum(d is not None for d in dates)} | date keys {full['date_key_counts']}")
    corpus_text = dict(zip(ids, texts))
    date_of = {i: d for i, d in zip(ids, dates) if d}

    manifest = {"created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "python": sys.version.split()[0],
                "platform": platform.platform(), "libs": {}, "models": DEFAULT_MODELS, "systems": systems,
                "k_values": {"exported": {k: list(v) for k, v in KS.items() if k in systems},
                             "retrieval_final_k": 5, "fuse_k": 50, "bm25_k": 100, "dense_k": 100}}
    for lib in ("torch", "transformers", "sentence_transformers", "bm25s", "numpy", "sklearn"):
        try: manifest["libs"][lib] = __import__(lib).__version__
        except Exception: manifest["libs"][lib] = None

    cache_info = {"dir": a.cache_dir, "files": []}
    if os.path.isdir(a.cache_dir):
        for fn in sorted(os.listdir(a.cache_dir)):
            if fn.endswith(".npy"):
                fp = os.path.join(a.cache_dir, fn)
                info = {"file": fn, "bytes": os.path.getsize(fp)}
                try:
                    import numpy as np
                    arr = np.load(fp, mmap_mode="r"); info.update(shape=list(arr.shape), dtype=str(arr.dtype),
                                                                  rows_match_corpus=(arr.shape[0] == n))
                except Exception as ex:
                    info["error"] = str(ex)
                info["sha256"] = None if a.skip_cache_hash else sha256_file(fp)
                cache_info["files"].append(info)
    manifest["cache"] = cache_info

    manifest["corpus"] = {"dir": a.corpus_dir, "n_passages": n, "expected_n_passages": a.expect_corpus,
                          "n_ok": n == a.expect_corpus, "n_records_seen_before_dedup": full["n_records_seen"],
                          "corpus_fingerprint_sha256": corpus_fingerprint(ids, texts),
                          "ordered_id_fingerprint_sha256": ordered_id_fingerprint(ids),
                          "files": [{"path": p, "bytes": os.path.getsize(p), "sha256": sha256_file(p)} for p in corpus_files(a.corpus_dir)],
                          "fields_seen_in_records": full["field_counts"], "date_key_counts": full["date_key_counts"],
                          "has_snippet_date": bool(full["date_key_counts"].get("snippet_date")),
                          "n_with_date": len(date_of)}

    files, all_ok = [], n == a.expect_corpus
    for split in a.splits:
        claims = load_claims(a.data_dir, split)
        exp = EXPECTED.get(split)
        if exp is not None and len(claims) != exp:
            print(f"!! {split}: claim file has {len(claims)} rows, README-derived expectation {exp}")
        for name, suf in systems.items():
            fp = os.path.join(a.evid_dir, f"{split}_{suf}.json")
            if not os.path.exists(fp):
                print(f"-- skip {split}/{name}: {fp} missing"); continue
            recs = json.load(open(fp, encoding="utf-8"))
            chk = validate(recs, split, suf, 5, corpus_text, len(claims))
            all_ok &= chk["ok"]
            files.append({"split": split, "system": name, "file": fp, "sha256": sha256_file(fp), "integrity": chk,
                          "score_stats": score_stats(recs), "claim_count_in_claim_file": len(claims),
                          "expected_claims_from_readme": exp})
            for k in KS.get(name, (5,)):
                export_one(claims, recs, split, name, suf, k, a.out_dir, date_of)
            print(f"{split:5s} {name:5s} claims={len(recs):6d} ok={chk['ok']} {score_stats(recs)}")
    manifest["retrieved_files"] = files
    manifest["all_integrity_checks_ok"] = bool(all_ok)
    json.dump(manifest, open(os.path.join(a.out_dir, "retrieval_manifest.json"), "w", encoding="utf-8"), indent=2)
    print(f"\nmanifest -> {a.out_dir}/retrieval_manifest.json | ALL OK = {all_ok}")
    if not all_ok and not a.allow_mismatch:
        sys.exit(1)


if __name__ == "__main__":
    main()
