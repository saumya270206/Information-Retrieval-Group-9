"""Member 2 / Task 3 helper: add NEW systems (e.g. R1 variants, R2, R3) to the existing judged pilot pool.  CPU only.

Only passages that were NOT judged before are written to a new blind sheet, so already-labelled passages are reused
(same normalised text = same judgement). Afterwards judge the new sheet, then run src.m2_judged_metrics with
--sheet_a <old labelled sheet> --more <new labelled sheet>.

    python -m src.m2_extend_pool --key member2/pilot/pool_key.json --sheet member2/pilot/annotation_sheet_A.csv \
        --systems R1best_ce=data/retrieved_r1/val_r1_best_ce.json R1best_nd=data/retrieved_r1/val_r1_best_numdedup.json \
        --out_dir member2/pilot_r1

Writes in out_dir: pool_key.json (extended copy; the original is untouched), annotation_sheet_new.csv (unjudged only).
Claims whose list is empty in a file (not run) are skipped.
"""
import argparse, csv, json, os, random, re


def norm(t):
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", str(t).lower())).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", default="member2/pilot/pool_key.json")
    ap.add_argument("--sheet", default="member2/pilot/annotation_sheet_A.csv", help="sheet holding the passage text per pid_key")
    ap.add_argument("--more", nargs="*", default=[], help="further sheets with passage text already added by earlier extensions")
    ap.add_argument("--systems", nargs="+", required=True, help="NAME=path_to_retrieved_json")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--out_dir", default="member2/pilot_ext")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    rng = random.Random(a.seed)
    key = json.load(open(a.key, encoding="utf-8"))

    text_of = {}
    for p in [a.sheet] + a.more:
        for r in csv.DictReader(open(p, encoding="utf-8-sig")):
            text_of[r["pid_key"]] = r["passage"]
    index = {}  # (claim_id, normalised text) -> pool item
    for cid, c in key["claims"].items():
        for it in c["pool"]:
            if it["pid_key"] in text_of:
                index[(cid, norm(text_of[it["pid_key"]]))] = it

    new_rows = []
    for spec in a.systems:
        name, path = spec.split("=", 1)
        recs = json.load(open(path, encoding="utf-8"))
        key["systems"][name] = os.path.basename(path)
        for cid, c in key["claims"].items():
            r = recs[c["row_index"]]
            if not r:
                continue
            for rank, e in enumerate(r[:a.k], 1):
                t = norm(e["text"])
                it = index.get((cid, t))
                if it is None:
                    n = len(c["pool"]) + 1
                    it = {"pid_key": f"{cid}|P{n:02d}", "passage_ids": [], "hits": []}
                    c["pool"].append(it); index[(cid, t)] = it
                    new_rows.append([cid, c["claim"], it["pid_key"], e["text"], "", ""])
                if str(e["id"]) not in it["passage_ids"]:
                    it["passage_ids"].append(str(e["id"]))
                it["hits"].append({"system": name, "rank": rank})
    rng.shuffle(new_rows)
    json.dump(key, open(os.path.join(a.out_dir, "pool_key.json"), "w", encoding="utf-8"), indent=1)
    with open(os.path.join(a.out_dir, "annotation_sheet_new.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(["claim_id", "claim", "pid_key", "passage", "label", "notes"]); w.writerows(new_rows)
    print(f"added systems {[s.split('=')[0] for s in a.systems]} | NEW unjudged passages: {len(new_rows)} "
          f"-> {a.out_dir}/annotation_sheet_new.csv ; extended key -> {a.out_dir}/pool_key.json")


if __name__ == "__main__":
    main()
