"""Convert the two labelled Excel sheets to CSV and run the agreement script.

Put these in member3/annotations/ :
    annotation_A_labelled.xlsx
    annotation_B_labeled.xlsx
Run from the REPO ROOT:
    python run_agreement.py
Outputs (member3/results/annotation/):
    annotation_agreement.json, adjudication_sheet.csv
and CSV copies in member3/annotations/.
"""
import os, subprocess, sys
import pandas as pd

ANN = "member3/annotations"
OUT = "member3/results/annotation"
FILES = {"A": "annotation_A_labelled.xlsx", "B": "annotation_B_labeled.xlsx"}
OK = {"SUPPORTS", "REFUTES", "RELATED", "IRRELEVANT"}

os.makedirs(OUT, exist_ok=True)
paths = {}
for k, f in FILES.items():
    p = os.path.join(ANN, f)
    if not os.path.isfile(p):
        sys.exit(f"ERROR: {p} not found. Put the labelled xlsx files in {ANN}/")
    d = pd.read_excel(p, sheet_name="Label")
    d["label"] = d["label"].astype(str).str.strip().str.upper()
    bad = d[~d["label"].isin(OK)]
    if len(bad):
        sys.exit(f"ERROR: sheet {k} has {len(bad)} invalid/blank labels, e.g. rows {list(bad.index[:5] + 2)}")
    paths[k] = os.path.join(ANN, f"annotation_{k}_labelled.csv")
    d.to_csv(paths[k], index=False)
    print(f"sheet {k}: {len(d)} rows, labels {d['label'].value_counts().to_dict()}")

subprocess.check_call([sys.executable, "member3/src/m3_annotation_agreement.py",
                       "--sheet_a", paths["A"], "--sheet_b", paths["B"], "--out_dir", OUT])
print(f"\nDone. See {OUT}/annotation_agreement.json and adjudication_sheet.csv")
