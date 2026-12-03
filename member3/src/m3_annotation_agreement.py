"""Task 6: inter-annotator agreement + adjudication sheet.

  python member3/src/m3_annotation_agreement.py --sheet_a member2/pilot/annotation_sheet_A.csv \
      --sheet_b member2/pilot/annotation_sheet_B.csv --out_dir member3/results

Sheet B must be a subset of A's rows (matched on pid_key). Writes annotation_agreement.json and
adjudication_sheet.csv (disagreements only; fill `final_label`, save as adjudicated.csv in member2/pilot,
then run m2_judged_metrics.py --final). Also checks coverage: unlabelled rows and invalid labels are reported.
"""
import argparse, csv, json, os
from collections import Counter

MAP = {"SUPPORTS": "SUPPORTS", "SUPPORT": "SUPPORTS", "S": "SUPPORTS", "REFUTES": "REFUTES", "REFUTE": "REFUTES",
       "R": "REFUTES", "RELATED": "RELATED", "REL": "RELATED", "IRRELEVANT": "IRRELEVANT", "IRR": "IRRELEVANT", "I": "IRRELEVANT"}
CLASSES = ["SUPPORTS", "REFUTES", "RELATED", "IRRELEVANT"]


def read(path):
    rows = list(csv.DictReader(open(path, encoding="utf-8-sig", newline="")))
    lab, bad, empty = {}, [], 0
    for r in rows:
        v = str(r.get("label", "")).strip()
        if not v: empty += 1; continue
        m = MAP.get(v.upper())
        if m: lab[r["pid_key"]] = m
        else: bad.append((r["pid_key"], v))
    return rows, lab, bad, empty


def kappa(a, b, keys):
    n = len(keys)
    if n == 0: return None
    po = sum(a[k] == b[k] for k in keys) / n
    ca, cb = Counter(a[k] for k in keys), Counter(b[k] for k in keys)
    pe = sum(ca[c] * cb[c] for c in CLASSES) / (n * n)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheet_a", required=True); ap.add_argument("--sheet_b", required=True)
    ap.add_argument("--out_dir", default="member3/results"); a = ap.parse_args()
    ra, la, bad_a, empty_a = read(a.sheet_a); rb, lb, bad_b, empty_b = read(a.sheet_b)
    pa = {r["pid_key"]: r for r in ra}
    not_in_a = [r["pid_key"] for r in rb if r["pid_key"] not in pa]
    keys = sorted(set(la) & set(lb))
    k4 = kappa(la, lb, keys)
    # collapsed view: does the pair agree on the verdict-bearing class (SUPPORTS|REFUTES) vs not?
    col = lambda d: {k: ("VERDICT" if v in ("SUPPORTS", "REFUTES") else "OTHER") for k, v in d.items()}
    ca, cb = col(la), col(lb)
    def k2():
        n = len(keys); po = sum(ca[k] == cb[k] for k in keys) / n
        A, B = Counter(ca[k] for k in keys), Counter(cb[k] for k in keys)
        pe = sum(A[c] * B[c] for c in ("VERDICT", "OTHER")) / (n * n)
        return 1.0 if pe == 1 else (po - pe) / (1 - pe)
    k_col = k2() if keys else None
    conf = {x: {y: sum(la[k] == x and lb[k] == y for k in keys) for y in CLASSES} for x in CLASSES}
    dis = [k for k in keys if la[k] != lb[k]]
    claims_in_b = len({pa[k]["claim_id"] for k in keys})
    res = {"n_double_annotated": len(keys), "n_claims_double_annotated": claims_in_b,
           "share_of_sheet_A": round(len(keys) / max(1, len(ra)), 3),
           "percent_agreement": round(1 - len(dis) / len(keys), 4) if keys else None,
           "cohen_kappa_4class": None if k4 is None else round(k4, 4),
           "cohen_kappa_verdict_vs_other": None if k_col is None else round(k_col, 4),
           "confusion_A_rows_B_cols": conf, "n_disagreements": len(dis),
           "unlabelled_A": empty_a, "unlabelled_B": empty_b, "invalid_A": bad_a, "invalid_B": bad_b,
           "B_rows_not_in_A": not_in_a,
           "interpretation": ("kappa >= 0.6: acceptable (substantial); proceed to adjudicate and expand" if (k4 or 0) >= 0.6
                              else "kappa < 0.6: revise guideline rules 3/6, re-annotate disagreements before expanding")}
    os.makedirs(a.out_dir, exist_ok=True)
    json.dump(res, open(os.path.join(a.out_dir, "annotation_agreement.json"), "w"), indent=1)
    with open(os.path.join(a.out_dir, "adjudication_sheet.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["claim_id", "claim", "pid_key", "passage", "label_A", "label_B", "final_label", "adjudication_note"])
        for k in dis:
            r = pa[k]; w.writerow([r["claim_id"], r["claim"], k, r["passage"], la[k], lb[k], "", ""])
    print(json.dumps({k: res[k] for k in ("n_double_annotated", "percent_agreement", "cohen_kappa_4class",
                                          "cohen_kappa_verdict_vs_other", "n_disagreements", "interpretation")}, indent=1))
    print(f"wrote adjudication_sheet.csv with {len(dis)} disagreements")


if __name__ == "__main__":
    main()
