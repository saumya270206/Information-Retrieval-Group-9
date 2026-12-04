"""Build the Kaggle upload bundle for member4/kaggle/run_all.sh (run from the repo root).

Contents: claim files SLIMMED to claim/label/taxonomy (the fact-checkers' `doc` article and `url` are dropped, so
they cannot leak into training), test claims (claim text only), R-A evidence (data/retrieved/{split}_rerank.json),
Member 3's splits + m3_common.py, Member 4's train_verifier.py and the wrapper.  The test GOLD labels are NOT included.

  python member4/kaggle/make_bundle.py      # -> member4/kaggle/ir_g9_verifier_bundle.zip
"""
import json, os, zipfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(ROOT, "member4", "kaggle", "ir_g9_verifier_bundle.zip")
KEEP = ("claim", "label", "taxonomy_label")
FILES = ["data/retrieved/train_rerank.json", "data/retrieved/val_rerank.json", "data/retrieved/test_rerank.json",
         "data/test_set_english_claim.json", "member3/src/m3_common.py", "src/train_verifier.py",
         "member4/src/m4_final_runs.py", "member4/kaggle/run_all.sh", "member4/kaggle/run_v2.sh"] + \
        [f"member3/splits/{f}" for f in os.listdir(os.path.join(ROOT, "member3", "splits"))]

with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
    for split in ("train", "val"):
        name = f"data/{split}_claims_quantemp.json"
        raw = json.load(open(os.path.join(ROOT, name), encoding="utf-8"))
        z.writestr(name, json.dumps([{k: r[k] for k in KEEP if k in r} for r in raw]))
    for f in FILES:
        assert "gold" not in f
        z.write(os.path.join(ROOT, f), f)
names = zipfile.ZipFile(OUT).namelist()
assert not any("gold" in n for n in names)
print(f"wrote {OUT} ({os.path.getsize(OUT) / 1e6:.1f} MB, {len(names)} files)")
