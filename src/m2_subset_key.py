import argparse, json

ap = argparse.ArgumentParser()
ap.add_argument("--key", required=True)
ap.add_argument("--run", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
key = json.load(open(a.key, encoding="utf-8"))
recs = json.load(open(a.run, encoding="utf-8"))
key["claims"] = {cid: c for cid, c in key["claims"].items() if recs[c["row_index"]]}
if "double_annotated_claims" in key:
    key["double_annotated_claims"] = [c for c in key["double_annotated_claims"] if c in key["claims"]]
json.dump(key, open(a.out, "w", encoding="utf-8"), indent=1)
print(f"claims kept: {len(key['claims'])} -> {a.out}")
