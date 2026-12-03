"""Member 3 shared helpers: claim_id, normalize_text, group_id.

Raw claim files are read ONLY to build ids/groups. `url` and `doc` are never
returned as evidence and are not written to any split file.
"""
import json, os, re, unicodedata
from collections import Counter

LABELS = ["True", "False", "Conflicting"]  # report order of evaluate_t3.py
SPLIT_FILES = {"train": "train_claims_quantemp.json",
               "val": "val_claims_quantemp.json",
               "test": "test_set_english_claim.json"}


def claim_id(split, row_index):
    """claim_id = {split}_{row_index:05d}; row_index = position in the ORIGINAL file."""
    return f"{split}_{row_index:05d}"


def norm_label(x):
    """Same rule as evaluate_t3.norm / common.norm_label."""
    x = str(x).strip()
    return "Conflicting" if x.lower() in {"conflicting", "half true/false", "half true", "half-true"} else x.capitalize()


def norm_taxonomy(x):
    """Strips the stray whitespace ('temporal   ') seen on a handful of claims."""
    return str(x).strip().lower()


def normalize_text(text, lowercase=False):
    """Shared text normaliser (Unicode NFKC, unify quotes/dashes, collapse whitespace).
    `lowercase` is left False until the Task-5 casing check fixes the rule;
    then flip the default here, in ONE place."""
    t = unicodedata.normalize("NFKC", str(text))
    t = (t.replace("\u2018", "'").replace("\u2019", "'")
          .replace("\u201c", '"').replace("\u201d", '"')
          .replace("\u2013", "-").replace("\u2014", "-"))
    t = re.sub(r"\s+", " ", t).strip()
    return t.lower() if lowercase else t


def group_key_text(text):
    """Key used ONLY for duplicate-claim grouping: always case-folded."""
    return normalize_text(text, lowercase=True)


def load_claims(data_dir, split):
    """Returns list of dicts with claim_id, claim, label?, taxonomy?, (_url kept
    private, prefixed with underscore, for build_groups only)."""
    path = os.path.join(data_dir, SPLIT_FILES[split])
    raw = json.load(open(path, encoding="utf-8"))
    out = []
    for i, r in enumerate(raw):
        d = {"claim_id": claim_id(split, i), "row_index": i,
             "claim": str(r["claim"]).strip(), "_url": r.get("url")}
        if "label" in r:
            d["label"] = norm_label(r["label"])
        if "taxonomy_label" in r:
            d["taxonomy"] = norm_taxonomy(r["taxonomy_label"])
        out.append(d)
    return out


class _DSU:
    def __init__(self, n): self.p = list(range(n))
    def find(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]; a = self.p[a]
        return a
    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb: self.p[max(ra, rb)] = min(ra, rb)


def build_groups(claims, prefix):
    """group_id = connected components over shared url OR duplicate normalised claim.
    Returns list of group ids aligned with `claims`: '{prefix}_g00000', numbered
    by first appearance (deterministic)."""
    n = len(claims); dsu = _DSU(n)
    first_url, first_txt = {}, {}
    for i, c in enumerate(claims):
        u = (c.get("_url") or "").strip()
        if u:
            if u in first_url: dsu.union(i, first_url[u])
            else: first_url[u] = i
        t = group_key_text(c["claim"])
        if t in first_txt: dsu.union(i, first_txt[t])
        else: first_txt[t] = i
    roots, ids = {}, []
    for i in range(n):
        r = dsu.find(i)
        if r not in roots: roots[r] = f"{prefix}_g{len(roots):05d}"
        ids.append(roots[r])
    return ids
