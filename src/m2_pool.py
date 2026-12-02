"""Member 2 / Task 2 (step 1): build the blind pilot annotation pool.  CPU only, no retrieval.

Samples N claims from one split (default val), stratified by gold label (True / False / Conflicting),
pools the top-K passages of BM25, HYBRID, RA (rerank) and v2l4 (all EXISTING files), de-duplicates
passages (same passage id OR identical normalised text), shuffles them per claim with system identity
hidden, and writes:

  member2/pilot/annotation_sheet_A.csv   <- give to annotator A (no system, no gold label, no score)
  member2/pilot/annotation_sheet_B.csv   <- double-annotation subset (--double_frac of claims) for annotator B
  member2/pilot/pool_key.json            <- PRIVATE: gold label, systems/ranks per pooled passage. Do NOT share with annotators.
  member2/pilot/ANNOTATION_GUIDE.md      <- labels and rules (same as Member 3's protocol)

Run from repo root:
    python -m src.m2_pool --data_dir data --evid_dir data/retrieved --split val --n 40 --seed 13
"""
import argparse, csv, json, os, random, re
from src.common import load_claims

DEFAULT_SYSTEMS = ["BM25=bm25", "HYBRID=hybrid", "RA=rerank", "v2l4=v2l4_numdedup"]
GUIDE = """# Annotation guide (retrieval pilot)

For each row, read the CLAIM and the PASSAGE and fill the `label` column with exactly one of:

| label | meaning |
|---|---|
| SUPPORTS | The passage gives information that makes the claim (incl. its numbers) correct. |
| REFUTES | The passage gives information that makes the claim wrong. A passage that quotes the claim's number but says it is wrong = REFUTES. |
| RELATED | On the same topic / repeats the claim without a verdict, or is relevant but does not decide it. |
| IRRELEVANT | Not about the claim. |

Rules
* Judge the passage on its own. You do not know which system retrieved it, and you must not look up the gold verdict.
* Do not use outside knowledge about whether the claim is really true; use only what the passage says.
* If a passage only partly supports/refutes (e.g. right topic, different year), choose RELATED.
* Leave `notes` for doubts. Do not edit any other column.
"""


def norm(t):
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", str(t).lower())).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--evid_dir", default="data/retrieved")
    ap.add_argument("--split", default="val")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--systems", nargs="*", default=DEFAULT_SYSTEMS, help="NAME=file_suffix")
    ap.add_argument("--double_frac", type=float, default=0.25)
    ap.add_argument("--out_dir", default="member2/pilot")
    ap.add_argument("--exclude", default=None, help="json list of claim_ids to skip (for the expansion round)")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    rng = random.Random(a.seed)

    claims = load_claims(a.data_dir, a.split)
    systems = dict(s.split("=") for s in a.systems)
    recs = {}
    for name, suf in systems.items():
        r = json.load(open(os.path.join(a.evid_dir, f"{a.split}_{suf}.json"), encoding="utf-8"))
        assert len(r) == len(claims), f"{name}: {len(r)} rows vs {len(claims)} claims"
        recs[name] = r

    # ---- stratified sample by gold label (balanced across True/False/Conflicting)
    skip = set(json.load(open(a.exclude))) if a.exclude else set()
    by_label = {}
    for i, c in enumerate(claims):
        if f"{a.split}_{i:05d}" in skip:
            continue
        by_label.setdefault(c["label"], []).append(i)
    labels = sorted(by_label)
    base, extra = divmod(a.n, len(labels))
    chosen = []
    for j, l in enumerate(labels):
        take = base + (1 if j < extra else 0)
        chosen += rng.sample(by_label[l], min(take, len(by_label[l])))
    chosen.sort()

    # ---- pool, de-duplicate, shuffle
    key = {"split": a.split, "seed": a.seed, "k": a.k, "systems": systems, "claims": {}}
    rows = []
    for i in chosen:
        cid = f"{a.split}_{i:05d}"
        items = {}  # normalised text -> item
        for name in systems:
            for rank, e in enumerate(recs[name][i][:a.k], 1):
                t = norm(e["text"])
                it = items.setdefault(t, {"text": e["text"], "passage_ids": [], "hits": []})
                if str(e["id"]) not in it["passage_ids"]:
                    it["passage_ids"].append(str(e["id"]))
                it["hits"].append({"system": name, "rank": rank})
        pool = list(items.values())
        rng.shuffle(pool)
        for n_, it in enumerate(pool, 1):
            it["pid_key"] = f"{cid}|P{n_:02d}"
        key["claims"][cid] = {"row_index": i, "claim": claims[i]["claim"], "gold_label": claims[i]["label"],
                              "taxonomy": claims[i].get("taxonomy"),
                              "pool": [{"pid_key": it["pid_key"], "passage_ids": it["passage_ids"], "hits": it["hits"]} for it in pool]}
        for it in pool:
            rows.append([cid, claims[i]["claim"], it["pid_key"], it["text"], "", ""])

    hdr = ["claim_id", "claim", "pid_key", "passage", "label", "notes"]
    def write(path, rs):
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f); w.writerow(hdr); w.writerows(rs)
    write(os.path.join(a.out_dir, "annotation_sheet_A.csv"), rows)
    dbl = set(rng.sample([f"{a.split}_{i:05d}" for i in chosen], max(1, round(a.double_frac * len(chosen)))))
    rows_b = [r for r in rows if r[0] in dbl]
    rng.shuffle(rows_b)   # different order for the second annotator
    write(os.path.join(a.out_dir, "annotation_sheet_B.csv"), rows_b)
    key["double_annotated_claims"] = sorted(dbl)
    json.dump(key, open(os.path.join(a.out_dir, "pool_key.json"), "w", encoding="utf-8"), indent=1)
    open(os.path.join(a.out_dir, "ANNOTATION_GUIDE.md"), "w").write(GUIDE)

    gold = {l: sum(key["claims"][f"{a.split}_{i:05d}"]["gold_label"] == l for i in chosen) for l in labels}
    sizes = [len(v["pool"]) for v in key["claims"].values()]
    print(f"claims={len(chosen)} {gold} | pooled passages={len(rows)} (avg {sum(sizes)/len(sizes):.1f}/claim, "
          f"max {max(sizes)} of {a.k*len(systems)}) | double-annotated claims={len(dbl)} ({len(rows_b)} rows)")
    print(f"-> {a.out_dir}/annotation_sheet_A.csv , annotation_sheet_B.csv , pool_key.json , ANNOTATION_GUIDE.md")


if __name__ == "__main__":
    main()
