"""Member 2 helper: human spot-check of the LLM-assisted labels.  CPU only.

export : writes a BLIND check sheet = every SUPPORTS/REFUTES row of the labelled sheet + an equal number of random
         RELATED/IRRELEVANT rows, shuffled, WITHOUT the existing labels (so the checker is not primed).
compare: reads the human-filled check sheet, reports agreement + Cohen's kappa vs the existing labels, and writes
         adjudicated.csv = the full sheet with the human label wherever the human gave one.
    python -m src.m2_spotcheck export  --sheet member2/pilot/annotation_sheet_A.csv --out_dir member2/pilot
    # human fills `label` in member2/pilot/spotcheck_sheet.csv
    python -m src.m2_spotcheck compare --sheet member2/pilot/annotation_sheet_A.csv --done member2/pilot/spotcheck_sheet.csv
Then: python -m src.m2_judged_metrics --final member2/pilot/adjudicated.csv
"""
import argparse, csv, os, random
from collections import Counter
from src.m2_judged_metrics import MAP, cohen_kappa


def rd(p):
    return list(csv.DictReader(open(p, encoding="utf-8-sig")))


def wr(p, rows, fields):
    with open(p, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore"); w.writeheader(); w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["export", "compare"])
    ap.add_argument("--sheet", default="member2/pilot/annotation_sheet_A.csv")
    ap.add_argument("--done", default="member2/pilot/spotcheck_sheet.csv")
    ap.add_argument("--out_dir", default="member2/pilot")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    rows = rd(a.sheet)
    if a.mode == "export":
        rng = random.Random(a.seed)
        sr = [r for r in rows if MAP.get(r["label"].strip().upper()) in ("SUPPORTS", "REFUTES")]
        other = [r for r in rows if r not in sr]
        pick = sr + rng.sample(other, min(len(sr), len(other)))
        rng.shuffle(pick)
        out = [{"claim_id": r["claim_id"], "claim": r["claim"], "pid_key": r["pid_key"], "passage": r["passage"], "label": "", "notes": ""} for r in pick]
        wr(os.path.join(a.out_dir, "spotcheck_sheet.csv"), out, ["claim_id", "claim", "pid_key", "passage", "label", "notes"])
        print(f"spot-check sheet: {len(out)} rows ({len(sr)} that were S/R + {len(out) - len(sr)} random others)")
    else:
        mine = {r["pid_key"]: MAP.get(r["label"].strip().upper()) for r in rows}
        human = {r["pid_key"]: MAP.get(r["label"].strip().upper()) for r in rd(a.done)}
        human = {k: v for k, v in human.items() if v}
        kap, n = cohen_kappa({k: mine[k] for k in human}, human)
        agree = sum(mine[k] == human[k] for k in human) / max(1, len(human))
        sr_keys = [k for k in human if mine[k] in ("SUPPORTS", "REFUTES")]
        sr_ok = sum(human[k] == mine[k] for k in sr_keys) / max(1, len(sr_keys))
        print(f"human-checked {n} rows | raw agreement {agree:.2%} | kappa {kap if kap is None else round(kap, 3)} | "
              f"my S/R rows confirmed {sr_ok:.2%} ({len(sr_keys)} rows)")
        print("disagreements (mine -> human):", dict(Counter(f"{mine[k]}->{human[k]}" for k in human if mine[k] != human[k])))
        for r in rows:
            if r["pid_key"] in human:
                r["label"] = human[r["pid_key"]]
        wr(os.path.join(os.path.dirname(a.sheet) or ".", "adjudicated.csv"), rows, list(rows[0].keys()))
        print("-> adjudicated.csv written next to the sheet")


if __name__ == "__main__":
    main()
