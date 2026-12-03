"""Build the full adjudicated.csv (426 rows) from sheet A + the 8 resolved disagreements.

Run from the REPO ROOT after you filled `final_label` in
member3/results/annotation/adjudication_sheet.csv (save it as CSV again):
    python make_adjudicated.py
Output: member3/annotations/adjudicated.csv  (columns: pid_key, claim_id, label, ...)
"""
import sys
import pandas as pd

A = "member3/annotations/annotation_A_labelled.csv"
ADJ = "member3/results/annotation/adjudication_sheet.csv"
OUT = "member3/annotations/adjudicated.csv"
OK = {"SUPPORTS", "REFUTES", "RELATED", "IRRELEVANT"}

a = pd.read_csv(A)
j = pd.read_csv(ADJ)
j["final_label"] = j["final_label"].astype(str).str.strip().str.upper()
bad = j[~j["final_label"].isin(OK)]
if len(bad):
    sys.exit(f"ERROR: {len(bad)} rows in the adjudication sheet have a blank/invalid final_label: {list(bad.pid_key)}")
if not j.pid_key.isin(a.pid_key).all():
    sys.exit("ERROR: some adjudication pid_keys are not in sheet A")

fin = dict(zip(j.pid_key, j.final_label))
changed = sum(a.set_index("pid_key").loc[k, "label"] != v for k, v in fin.items())
a["label"] = [fin.get(k, l) for k, l in zip(a.pid_key, a.label)]
a.to_csv(OUT, index=False)
print(f"Wrote {OUT}: {len(a)} rows; {len(fin)} adjudicated, {changed} differ from sheet A")
