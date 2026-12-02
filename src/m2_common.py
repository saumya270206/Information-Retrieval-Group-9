"""Member 2 shared helpers: claim_id, fingerprints, full corpus loader (keeps snippet_date).

load_corpus_full() mirrors src.common.load_corpus (same file order, same ID/text keys, same
first-ID-wins de-duplication) so that ids/texts are IDENTICAL to what retrieval used; it additionally
keeps date-like fields. `assert_same_as_loader` proves the equivalence on real data.
"""
import glob, hashlib, json, os
from collections import Counter
from src.common import ID_KEYS, TXT_KEYS, _iter_file  # reuse the exact original parsing helpers

DATE_KEYS = ("snippet_date", "date", "snippet_dates", "published_date", "publish_date", "publication_date")


# ------------------------------------------------------------------ ids ----
def claim_id(split, row_index):
    """Shared convention (Member 3): {split}_{row_index:05d}, row index in the ORIGINAL claim file."""
    return f"{split}_{row_index:05d}"


# ---------------------------------------------------------- fingerprints ----
def sha256_file(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def ordered_id_fingerprint(ids):
    """Hash of passage IDs in load order == row order of the dense-embedding cache."""
    h = hashlib.sha256()
    for i in ids:
        h.update(str(i).encode("utf-8")); h.update(b"\n")
    return h.hexdigest()


def corpus_fingerprint(ids, texts):
    """Order-INDEPENDENT content hash: sha256 over sorted lines 'id<TAB>sha256(text)'."""
    lines = sorted(f"{i}\t{hashlib.sha256(t.encode('utf-8')).hexdigest()}" for i, t in zip(ids, texts))
    h = hashlib.sha256()
    for l in lines:
        h.update(l.encode("utf-8")); h.update(b"\n")
    return h.hexdigest()


# ------------------------------------------------------------ full corpus ---
def _recs_full(obj):
    """Like src.common._iter_obj but also yields the raw record dict (or None)."""
    from src.common import _rec
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, (str, list)):
                yield k, v, None
            elif isinstance(v, dict):
                i, t = _rec(v)
                yield (k if i is None else i), t, v
    elif isinstance(obj, list):
        for r in obj:
            i, t = _rec(r)
            yield i, t, (r if isinstance(r, dict) else None)


def _iter_file_full(path):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".json":
        yield from _recs_full(json.load(open(path, encoding="utf-8")))
    elif ext == ".jsonl":
        for line in open(path, encoding="utf-8"):
            line = line.strip()
            if line:
                yield from _recs_full([json.loads(line)])
    else:  # csv/tsv/txt carry only (id, text)
        for i, t in _iter_file(path):
            yield i, t, None


def corpus_files(corpus_dir):
    return sorted(p for p in glob.glob(os.path.join(corpus_dir, "**", "*"), recursive=True) if os.path.isfile(p))


def load_corpus_full(corpus_dir):
    """Returns dict(ids, texts, dates, date_key_counts, field_counts, n_records_seen).
    dates[i] is the snippet_date string for ids[i] or None.  ids/texts == src.common.load_corpus output."""
    seen, ids, texts, dates = set(), [], [], []
    date_keys, fields, n_seen = Counter(), Counter(), 0
    for p in corpus_files(corpus_dir):
        for i, t, rec in _iter_file_full(p):
            n_seen += 1
            if rec is not None:
                fields.update(rec.keys())
                for k in DATE_KEYS:
                    if rec.get(k) not in (None, ""):
                        date_keys[k] += 1
            if isinstance(t, list):
                t = " ".join(map(str, t))
            if i is None or not t or str(i) in seen:
                continue
            seen.add(str(i)); ids.append(str(i)); texts.append(str(t).strip())
            d = None
            if rec is not None:
                d = next((str(rec[k]) for k in DATE_KEYS if rec.get(k) not in (None, "")), None)
            dates.append(d)
    return {"ids": ids, "texts": texts, "dates": dates, "date_key_counts": dict(date_keys),
            "field_counts": dict(fields), "n_records_seen": n_seen}


def assert_same_as_loader(corpus_dir, full):
    from src.common import load_corpus
    ids, texts = load_corpus(corpus_dir)
    assert ids == full["ids"] and texts == full["texts"], "load_corpus_full diverged from src.common.load_corpus"
    return True


# --------------------------------------------------------------- misc ------
def read_claims_raw_count(data_dir, split):
    from src.common import load_claims
    return len(load_claims(data_dir, split))


def score_stats(recs):
    xs = [e["score"] for r in recs for e in r if e.get("score") is not None]
    if not xs:
        return {"n_scored": 0}
    return {"n_scored": len(xs), "min": min(xs), "max": max(xs), "mean": sum(xs) / len(xs)}
