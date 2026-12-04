"""Member 5, Task 3: numerical features per claim over the R-A top-3 evidence (src/numeric_reasoning.py).

One row per claim, keyed by claim_id = {split}_{row:05d} (Member 3's ID).  Labels are never read.

Feature groups (used by the kill-or-keep ablations, m5_numeric_only.py):
  claim   (claim-only numeric baseline)  c_n_quantities, c_has_quantity, c_has_year, c_has_scale_word,
                                         c_has_bound, c_has_approx, c_has_change, c_has_percent, c_has_currency
  overlap (raw number overlap baseline)  raw_number_overlap, raw_number_overlap_top1
  match                                  frac_match, any_match, match_top1, partial_match, comparator_agree
  conflict                               frac_conflict, any_conflict, frac_conflict_lenient, pct_pp_mismatch,
                                         conflict_with_debunk_cue, match_with_debunk_cue
                                         (a passage that quotes the claim's number in a sentence calling it false /
                                         fake / misleading: REFUTES under Member 3's annotation guidelines)
  error                                  min_rel_err, has_aligned_pair
  time                                   year_found, min_year_gap, has_year_gap, period_unknown_frac
  other                                  frac_unknown, n_evidence
'match' / 'conflict' are passage-level verdicts per claim quantity (claim_quantity_verdicts) aggregated over the
top-k passages: a claim quantity counts as matched if any passage matches it, conflicted if some passage conflicts
and none matches.  Fractions are over the claim's non-year quantities (0 when it has none; c_has_quantity tells
the model which case it is in).

  python member5/src/m5_features.py --split train
  python member5/src/m5_features.py --split val
  python member5/src/m5_features.py --split test --allow_test     # only once the system is frozen
"""
import argparse, csv, json, math, os, re, sys, time
from multiprocessing import Pool

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
from src.numeric_reasoning import (__version__, align, claim_quantity_verdicts, parse_quantities,  # noqa: E402
                                   CONFLICT, MATCH)

GROUPS = {
    "claim": ["c_n_quantities", "c_has_quantity", "c_has_year", "c_has_scale_word", "c_has_bound", "c_has_approx",
              "c_has_change", "c_has_percent", "c_has_currency"],
    "overlap": ["raw_number_overlap", "raw_number_overlap_top1"],
    "match": ["frac_match", "any_match", "match_top1", "partial_match", "comparator_agree"],
    "conflict": ["frac_conflict", "any_conflict", "frac_conflict_lenient", "pct_pp_mismatch",
                 "conflict_with_debunk_cue", "match_with_debunk_cue"],
    "error": ["min_rel_err", "has_aligned_pair"],
    "time": ["year_found", "min_year_gap", "has_year_gap", "period_unknown_frac"],
    "other": ["frac_unknown", "n_evidence"],
}
FEATURES = [f for g in GROUPS.values() for f in g]
YEAR_GAP_CAP = 10
_DIGITS = re.compile(r"\d[\d,.]*\d|\d")


def _numstrs(text):
    return {s.replace(",", "") for s in _DIGITS.findall(text)}


def features_for(claim, passages):
    cqs_all = parse_quantities(claim)
    cqs = [q for q in cqs_all if q.unit != "year"]
    cyears = [q for q in cqs_all if q.unit == "year"]
    pqs = [parse_quantities(p, is_snippet=True) for p in passages]
    f = dict.fromkeys(FEATURES, 0.0)
    n = len(cqs)
    # ---- claim-only
    f["c_n_quantities"] = min(n, 5)
    f["c_has_quantity"] = float(n > 0)
    f["c_has_year"] = float(bool(cyears))
    f["c_has_scale_word"] = float(any(q.scale_word for q in cqs))
    f["c_has_bound"] = float(any(q.comparator in ("gt", "ge", "lt", "le") for q in cqs))
    f["c_has_approx"] = float(any(q.approximate for q in cqs))
    f["c_has_change"] = float(any(q.change for q in cqs))
    f["c_has_percent"] = float(any(q.unit in ("percent", "pp") for q in cqs))
    f["c_has_currency"] = float(any(q.unit == "currency" for q in cqs))
    f["n_evidence"] = len(passages)
    # ---- raw number overlap (literal digit strings, no parsing): baseline
    cn = _numstrs(claim)
    if cn and passages:
        f["raw_number_overlap"] = len(cn & set().union(*(_numstrs(p) for p in passages))) / len(cn)
        f["raw_number_overlap_top1"] = len(cn & _numstrs(passages[0])) / len(cn)
    # ---- years
    pyears = [q for qs in pqs for q in qs if q.unit == "year"]
    if cyears and pyears:
        gaps = []
        for c in cyears:
            for p in pyears:
                gap = 0 if (c.period[0] <= p.period[1] and p.period[0] <= c.period[1]) else \
                    min(abs(c.period[0] - p.period[1]), abs(p.period[0] - c.period[1]))
                gaps.append(gap)
        g = min(gaps)
        f["year_found"] = float(g == 0)
        f["min_year_gap"] = min(g, YEAR_GAP_CAP) / YEAR_GAP_CAP
        f["has_year_gap"] = 1.0
    if not n or not passages:
        return f
    # ---- per claim quantity, passage-level verdicts over the top-k
    matched, conflicted, conflicted_len, debunk, comp_ok, period_unk = (set() for _ in range(6))
    for rank, ps in enumerate(pqs):
        for i, (cq, lab, pq, al) in enumerate(claim_quantity_verdicts(cqs, ps)):
            if lab == MATCH:
                matched.add(i)
                if rank == 0:
                    f["match_top1"] = 1.0
                if cq.comparator in ("gt", "ge", "lt", "le"):
                    comp_ok.add(i)
                if pq.debunk_cue:
                    f["match_with_debunk_cue"] = 1.0
            elif lab == CONFLICT:
                conflicted.add(i)
                if pq.debunk_cue:
                    debunk.add(i)
        for i, (cq, lab, pq, al) in enumerate(claim_quantity_verdicts(cqs, ps, strict_period=False)):
            if lab == CONFLICT:
                conflicted_len.add(i)
    rels = []
    for i, cq in enumerate(cqs):
        for ps in pqs:
            for pq in ps:
                a = align(cq, pq)
                if a.reason in ("value_equal", "value_different", "value_gray", "period_unknown_for_conflict"):
                    if a.rel_diff is not None:
                        rels.append(a.rel_diff)
                    if a.reason == "period_unknown_for_conflict":
                        period_unk.add(i)
                if cq.unit == "percent" and pq.unit == "pp" or cq.unit == "pp" and pq.unit == "percent":
                    if set(cq.context) & set(pq.context):
                        f["pct_pp_mismatch"] = 1.0
    conflicted -= matched
    conflicted_len -= matched
    f["frac_match"] = len(matched) / n
    f["any_match"] = float(bool(matched))
    f["partial_match"] = float(0 < len(matched) < n)
    f["comparator_agree"] = float(bool(comp_ok))
    f["frac_conflict"] = len(conflicted) / n
    f["any_conflict"] = float(bool(conflicted))
    f["frac_conflict_lenient"] = len(conflicted_len) / n
    f["conflict_with_debunk_cue"] = float(bool(debunk - matched))
    f["frac_unknown"] = 1 - len(matched | conflicted) / n
    f["period_unknown_frac"] = len(period_unk - matched) / n
    if rels:
        f["has_aligned_pair"] = 1.0
        f["min_rel_err"] = min(1.0, math.log1p(min(rels)) / math.log(2))      # 0 = equal, 1 = >= 100% apart
    else:
        f["min_rel_err"] = 1.0
    return f


def _work(args):
    cid, claim, passages = args
    return cid, features_for(claim, passages)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "val", "test"], required=True)
    ap.add_argument("--allow_test", action="store_true")
    ap.add_argument("--evid", default=None, help="retrieved file (default data/retrieved/{split}_rerank.json = R-A)")
    ap.add_argument("--top_k", type=int, default=3)
    ap.add_argument("--out_dir", default=os.path.join(ROOT, "member5", "features"))
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = ap.parse_args()
    if a.split == "test" and not a.allow_test:
        raise SystemExit("test features are computed only once the system is frozen: pass --allow_test")
    from src.common import load_claims
    claims = load_claims(os.path.join(ROOT, "data"), a.split)        # label is loaded by the helper but never used
    evid_path = a.evid or os.path.join(ROOT, "data", "retrieved", f"{a.split}_rerank.json")
    evid = json.load(open(evid_path, encoding="utf-8"))
    assert len(evid) == len(claims), (len(evid), len(claims))
    jobs = [(f"{a.split}_{i:05d}", c["claim"], [e["text"] for e in evid[i][:a.top_k]]) for i, c in enumerate(claims)]
    t0 = time.time()
    with Pool(a.workers) as pool:
        rows = pool.map(_work, jobs, chunksize=64)
    os.makedirs(a.out_dir, exist_ok=True)
    out = os.path.join(a.out_dir, f"numeric_features_{a.split}_RA_top{a.top_k}.csv")
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["claim_id"] + FEATURES)
        for cid, f in rows:
            w.writerow([cid] + [round(f[k], 6) for k in FEATURES])
    meta = {"parser_version": __version__, "split": a.split, "evidence": os.path.relpath(evid_path, ROOT),
            "top_k": a.top_k, "n_claims": len(rows), "groups": GROUPS, "seconds": round(time.time() - t0, 1)}
    json.dump(meta, open(out.replace(".csv", ".json"), "w"), indent=2)
    print(f"wrote {out} ({len(rows)} claims, {len(FEATURES)} features, {meta['seconds']}s)")


if __name__ == "__main__":
    main()
