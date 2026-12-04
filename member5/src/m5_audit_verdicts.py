"""Member 5, Task 5: system verdicts for Member 3's numerical alignment audit.

Input:  member3/results/audit_pairs_for_member5.csv
        (pair_id, claim_id, claim, claim_quantity, claim_start, passage_id, passage_quantity, passage_start, verdict)
        Offsets index the raw claim text and the corpus passage text, which is the 'text' field of
        data/retrieved/{split}_rerank.json, identical to src.common.load_corpus.
Output: member5/results/member5_verdicts.csv
        pair_id, verdict (MATCH/CONFLICT/UNKNOWN), plus diagnostic columns that Member 3's scorer ignores.

For each pair, the quantity covering each offset is found with src/numeric_reasoning.py and the two are
aligned with align().  The verdict is about that specific quantity pair, which is what the annotators label.
If the parser does not treat a span as a quantity at all (a scrape date, 'covid-19', a time, ...), the verdict
is UNKNOWN with reason not_a_quantity:<side>.

The gold labels are never read here.  Score with Member 3's scorer:
  python member3/src/m3_alignment_audit.py score --audit <labelled numeric_alignment_audit.csv> \
         --system member5/results/member5_verdicts.csv --key member3/results/audit_key.csv \
         --out member5/results/numeric_alignment_audit_scores.json

  python member5/src/m5_audit_verdicts.py            # defaults below; run from the repo root
"""
import argparse, collections, csv, json, os, sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
from src.numeric_reasoning import __version__, align, parse_quantities, quantity_at, UNKNOWN  # noqa: E402

COLS = ["pair_id", "verdict", "reason", "claim_quantity_parsed", "claim_unit", "claim_value", "claim_period",
        "passage_quantity_parsed", "passage_unit", "passage_value", "passage_period", "shared_context",
        "offset_check", "parser_version"]


def _val(q):
    if q is None:
        return ""
    return str(q.value) if q.value is not None else f"[{q.low},{q.high}]"


def passage_texts(path):
    """passage_id -> text from a retrieved file (list per claim of {id, text, score})."""
    out = {}
    for recs in json.load(open(path, encoding="utf-8")):
        for e in recs:
            out[str(e["id"])] = e["text"]
    return out


def verdict_for(claim, c_start, passage, p_start, **kw):
    cqs = parse_quantities(claim)
    pqs = parse_quantities(passage, is_snippet=True)
    cq, pq = quantity_at(cqs, c_start), quantity_at(pqs, p_start)
    if cq is None or pq is None:
        side = "claim" if cq is None else "passage"
        if cq is None and pq is None:
            side = "both"
        return cq, pq, UNKNOWN, f"not_a_quantity:{side}", ()
    a = align(cq, pq, **kw)
    return cq, pq, a.label, a.reason, a.shared_context


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default=os.path.join(ROOT, "member3", "results", "audit_pairs_for_member5.csv"))
    ap.add_argument("--evid", default=os.path.join(ROOT, "data", "retrieved", "val_rerank.json"),
                    help="retrieved file holding the audited passages' text (R-A = rerank)")
    ap.add_argument("--out", default=os.path.join(ROOT, "member5", "results", "member5_verdicts.csv"))
    ap.add_argument("--min_shared_conflict", type=int, default=2)
    ap.add_argument("--lenient_period", action="store_true", help="allow CONFLICT when only one side has a period")
    a = ap.parse_args()

    texts = passage_texts(a.evid)
    pairs = list(csv.DictReader(open(a.pairs, encoding="utf-8-sig")))
    kw = dict(min_shared_conflict=a.min_shared_conflict, strict_period=not a.lenient_period)
    rows, stats, reasons, offset_bad = [], collections.Counter(), collections.Counter(), 0
    for r in pairs:
        claim, pid = r["claim"], str(r["passage_id"])
        if pid not in texts:
            raise SystemExit(f"passage {pid} (pair {r['pair_id']}) not found in {a.evid}")
        passage = texts[pid]
        cs, ps = int(r["claim_start"]), int(r["passage_start"])
        # the sampler's offsets must point at the quantity strings it reported
        ok = claim[cs:].lstrip().startswith(r["claim_quantity"].strip()[:3]) and \
            passage[ps:].lstrip().startswith(r["passage_quantity"].strip()[:3])
        offset_bad += not ok
        cq, pq, label, reason, shared = verdict_for(claim, cs, passage, ps, **kw)
        stats[label] += 1
        reasons[reason.split(":")[0]] += 1
        rows.append({"pair_id": r["pair_id"], "verdict": label, "reason": reason,
                     "claim_quantity_parsed": cq.text if cq else "", "claim_unit": cq.unit if cq else "",
                     "claim_value": _val(cq), "claim_period": cq.period if cq and cq.period else "",
                     "passage_quantity_parsed": pq.text if pq else "", "passage_unit": pq.unit if pq else "",
                     "passage_value": _val(pq), "passage_period": pq.period if pq and pq.period else "",
                     "shared_context": " ".join(shared), "offset_check": "ok" if ok else "MISMATCH",
                     "parser_version": __version__})
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} verdicts to {a.out}  (parser {__version__}, settings {kw})")
    print("verdicts:", dict(stats))
    print("reasons :", dict(reasons.most_common()))
    print("offset mismatches:", offset_bad)


if __name__ == "__main__":
    main()
