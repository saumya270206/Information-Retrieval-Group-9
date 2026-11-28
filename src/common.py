"""Shared helpers: data loading, label handling, evidence loading."""
import csv, glob, json, os
import numpy as np
from sklearn.metrics import f1_score

LABELS = ["True", "Conflicting", "False"]          # canonical order used everywhere
L2I = {l: i for i, l in enumerate(LABELS)}
SPLIT_FILES = {
    "train": "train_claims_quantemp.json",
    "val": "val_claims_quantemp.json",
    "test": "test_set_english_claim.json",
}
NO_EVIDENCE = "no evidence found"


def norm_label(x):
    x = str(x).strip().lower()
    if x in {"conflicting", "half true/false", "half true", "half-true"}:
        return "Conflicting"
    return x.capitalize()


def find_file(root, name):
    hits = glob.glob(os.path.join(root, "**", name), recursive=True)
    if not hits:
        raise FileNotFoundError(f"{name} not found under {root}")
    return hits[0]


def load_claims(data_dir, split):
    """Returns list of {claim, label?, taxonomy?}.  The 'doc' and 'url' fields
    (the fact-checkers' own article) are deliberately DROPPED here so that
    nothing downstream can ever use them as evidence."""
    raw = json.load(open(find_file(data_dir, SPLIT_FILES[split]), encoding="utf-8"))
    out = []
    for r in raw:
        d = {"claim": str(r["claim"]).strip()}
        if "label" in r:
            d["label"] = norm_label(r["label"])
        if "taxonomy_label" in r:
            d["taxonomy"] = r["taxonomy_label"]
        out.append(d)
    return out


# ---------------------------------------------------------------- corpus ----
ID_KEYS = ("doc_id", "id", "document_id", "docid", "_id", "pid")
TXT_KEYS = ("text", "snippet", "passage", "content", "evidence", "body", "contents")


def _rec(r):
    if isinstance(r, dict):
        i = next((r[k] for k in ID_KEYS if k in r), None)
        t = next((r[k] for k in TXT_KEYS if k in r), None)
        return i, t
    if isinstance(r, (list, tuple)) and len(r) >= 2:
        return r[0], r[1]
    return None, None


def _iter_obj(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, (str, list)):
                yield k, v
            elif isinstance(v, dict):
                i, t = _rec(v)
                yield (k if i is None else i), t
    elif isinstance(obj, list):
        for r in obj:
            yield _rec(r)


def _iter_file(path):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".json":
        yield from _iter_obj(json.load(open(path, encoding="utf-8")))
    elif ext == ".jsonl":
        for line in open(path, encoding="utf-8"):
            line = line.strip()
            if line:
                yield from _iter_obj([json.loads(line)])
    elif ext in (".tsv", ".csv", ".txt"):
        delim = "," if ext == ".csv" else "\t"
        with open(path, encoding="utf-8", newline="") as f:
            for row in csv.reader(f, delimiter=delim):
                if len(row) >= 2:
                    yield row[0], row[1]


def load_corpus(corpus_dir):
    """Returns (ids, texts) for the ~420k evidence snippets."""
    files = sorted(p for p in glob.glob(os.path.join(corpus_dir, "**", "*"), recursive=True)
                   if os.path.isfile(p))
    seen, ids, texts = set(), [], []
    for p in files:
        for i, t in _iter_file(p):
            if isinstance(t, list):
                t = " ".join(map(str, t))
            if i is None or not t or str(i) in seen:
                continue
            seen.add(str(i)); ids.append(str(i)); texts.append(str(t).strip())
    if not texts:
        raise RuntimeError(f"No (id, text) pairs parsed from {corpus_dir}. "
                           f"Run `python -m src.common --corpus {corpus_dir}` and adapt _rec/_iter_obj.")
    return ids, texts


# -------------------------------------------------------------- evidence ----
def load_evidence(evid_dir, split, mode, n, top_k):
    """One evidence string per claim. mode in {none, bm25, hybrid, rerank}."""
    if mode == "none":
        return [NO_EVIDENCE] * n
    recs = json.load(open(os.path.join(evid_dir, f"{split}_{mode}.json"), encoding="utf-8"))
    assert len(recs) == n, f"{split}_{mode}.json has {len(recs)} rows, expected {n}"
    return [" | ".join(e["text"] for e in r[:top_k]) or NO_EVIDENCE for r in recs]


def get_label_map(label2id):
    """Map our labels onto an NLI head if it has entailment/neutral/contradiction."""
    m = {}
    for name, i in label2id.items():
        n = name.lower()
        if "entail" in n: m["True"] = i
        elif "neutral" in n: m["Conflicting"] = i
        elif "contra" in n: m["False"] = i
    return m if len(m) == 3 else dict(L2I)


def macro_f1(y_true, y_pred):
    return f1_score(y_true, y_pred, labels=[0, 1, 2], average="macro", zero_division=0)


if __name__ == "__main__":   # quick sanity check of the corpus parser
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--corpus", required=True)
    a = ap.parse_args()
    ids, texts = load_corpus(a.corpus)
    print(f"parsed {len(ids)} snippets")
    for i in range(min(3, len(ids))):
        print(ids[i], "->", texts[i][:150])
