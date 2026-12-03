"""Task 9 (with Member 5): numerical alignment audit of ~100 claim-evidence quantity pairs.

Three steps.  The annotator never sees the system verdict.

 1. sample : build candidate (claim quantity, passage quantity) pairs from R-A top-3 evidence, stratify, draw ~100
             -> numeric_alignment_audit.csv   (annotator file: spans + context, EMPTY gold_alignment)
             -> audit_pairs_for_member5.csv   (same pair_ids; Member 5 adds `verdict` MATCH/CONFLICT/UNKNOWN from src/numeric_reasoning.py)
 2. (annotator fills gold_alignment; Member 5 fills system verdicts in a SEPARATE file: pair_id,verdict)
 3. score  : precision/recall of MATCH and CONFLICT, confusion matrix, FALSE-CONFLICT rate (the costly error), error types.

The quantity regex here is ONLY for drawing a diverse sample.  It is deliberately crude and is NOT the parser under test
(Member 5's src/numeric_reasoning.py is); do not reuse src/numeric.py either.

Gold labels (annotator):  MATCH    same property, unit type AND time period, compatible value
                          CONFLICT same property, unit type AND time period, incompatible value
                          UNKNOWN  property, unit type or period differ / cannot tell  (5% vs 5 percentage points -> UNKNOWN)
Optional `error_type_hint` for the annotator on tricky pairs; the scorer also assigns automatic error types.

  python member3/src/m3_alignment_audit.py sample --corpus_dir data/evidence_corpus --evid_dir member2/evidence_export \
        --data_dir data --split val --n 100 --out_dir member3/results
  python member3/src/m3_alignment_audit.py score --audit member3/results/numeric_alignment_audit.csv \
        --key member3/results/audit_key.csv --system member3/results/member5_verdicts.csv
"""
import argparse, csv, json, os, random, re, sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))

WORDS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
SCALE = {"thousand": 1e3, "k": 1e3, "lakh": 1e5, "lakhs": 1e5, "million": 1e6, "mn": 1e6, "billion": 1e9, "bn": 1e9, "crore": 1e7, "crores": 1e7, "trillion": 1e12}
NUM = re.compile(r"(?<![\w.])(?P<cur>[$€£₹])?\s?(?P<num>\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|\d+(?:\.\d+)?)\s?(?P<unit>%|percent|per cent|percentage points?|pp\b|"
                 r"thousand|lakhs?|crores?|million|billion|trillion|mn\b|bn\b)?", re.I)
YEARISH = re.compile(r"^(1[5-9]|20)\d\d$")
STOP = set("the a an of in on at to for and or by with from as is are was were be been that this it its their his her which than more less".split())


def quantities(text):
    """crude: [(start, end, span_text, value, kind)]  kind in year/percent/currency/count"""
    out = []
    for m in NUM.finditer(text):
        raw = m.group("num"); v = float(raw.replace(",", ""))
        u = (m.group("unit") or "").lower().strip()
        kind = "percent" if u in ("%", "percent", "per cent") else "pp" if u.startswith(("percentage", "pp")) else \
               "currency" if m.group("cur") else "year" if (YEARISH.match(raw) and not u) else "count"
        if u in SCALE: v *= SCALE[u]
        out.append((m.start(), m.end(), text[m.start():m.end()].strip(), v, kind))
    return out


def ctx_words(text, s, e, w=5):
    left = re.findall(r"[a-z]+", text[:s].lower())[-w * 2:]; right = re.findall(r"[a-z]+", text[e:].lower())[:w * 2]
    f = lambda xs: [x for x in xs if x not in STOP and len(x) > 2]
    return f(left)[-w:], f(right)[:w]


def window(text, s, e, w=12):
    a = text[:s].split()[-w:]; b = text[e:].split()[:w]
    return " ".join(a) + " [[" + text[s:e].strip() + "]] " + " ".join(b)


def candidates(claim, passage):
    out = []
    for cs, ce, cspan, cv, ck in quantities(claim):
        cl, cr = ctx_words(claim, cs, ce)
        for ps, pe, pspan, pv, pk in quantities(passage):
            pl, pr = ctx_words(passage, ps, pe)
            overlap = len((set(cl) | set(cr)) & (set(pl) | set(pr)))
            if overlap == 0 and ck == pk and cv != pv: stratum = "diffval_noctx"
            elif overlap == 0: continue
            elif cv == pv and ck == pk: stratum = "sameval_ctx"
            elif ck != pk: stratum = "unit_mismatch_ctx"
            elif ck == "year": stratum = "year_ctx"
            else: stratum = "diffval_ctx"
            out.append(dict(claim_quantity=cspan, claim_ctx=window(claim, cs, ce), passage_quantity=pspan,
                            passage_ctx=window(passage, ps, pe), claim_start=cs, passage_start=ps, stratum=stratum, overlap=overlap))
    return out


def build_source(a):
    import pandas as pd
    from src.common import load_corpus
    from m3_common import load_claims
    ids, texts = load_corpus(a.corpus_dir); corpus = dict(zip(ids, texts))
    claims = {c["claim_id"]: c["claim"] for c in load_claims(a.data_dir, a.split)}
    ev = pd.read_csv(os.path.join(a.evid_dir, f"evidence_{a.split}_RA_top3.csv"), dtype={"passage_id": str})
    return [(r.claim_id, claims[r.claim_id], r.passage_id, corpus[r.passage_id]) for r in ev.itertuples()]


def sample(a):
    if a.source_csv:     # claim_id,claim,passage_id,passage (testing / offline)
        src = [(r["claim_id"], r["claim"], r.get("passage_id") or r["pid_key"], r["passage"]) for r in csv.DictReader(open(a.source_csv, encoding="utf-8-sig"))]
    else:
        src = build_source(a)
    rng = random.Random(a.seed)
    # drop the passage's leading scrape-date prefix from consideration? keep text as-is: dates are part of what the parser must reject
    pool = defaultdict(list)
    for cid, claim, pid, passage in src:
        cands = candidates(claim, passage)
        cands.sort(key=lambda d: -d["overlap"])
        for j, d in enumerate(cands[:3]):             # at most 3 pairs per claim-passage to avoid one pair dominating
            d.update(claim_id=cid, claim=claim, passage_id=pid, pair_id=f"{cid}|{pid}|{j}"); pool[d["stratum"]].append(d)
    strata = sorted(pool); per = a.n // len(strata); chosen = []
    for s in strata:
        chosen += rng.sample(pool[s], min(per, len(pool[s])))
    rest = [d for s in strata for d in pool[s] if d not in chosen]; rng.shuffle(rest)
    chosen += rest[: a.n - len(chosen)]
    # one pair per claim first -> avoid near-duplicates; then the leftover quota
    seen, uniq, dup = set(), [], []
    for d in chosen: (dup if d["claim_id"] in seen else uniq).append(d); seen.add(d["claim_id"])
    chosen = (uniq + dup)[: a.n]; rng.shuffle(chosen)
    os.makedirs(a.out_dir, exist_ok=True)
    cols = ["pair_id", "claim_id", "claim", "claim_quantity", "claim_ctx", "passage_id", "passage_quantity", "passage_ctx", "gold_alignment", "error_type_hint", "notes"]
    with open(os.path.join(a.out_dir, "numeric_alignment_audit.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore"); w.writeheader()
        for d in chosen: w.writerow(d)
    with open(os.path.join(a.out_dir, "audit_pairs_for_member5.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["pair_id", "claim_id", "claim", "claim_quantity", "claim_start", "passage_id", "passage_quantity", "passage_start", "verdict"],
                           extrasaction="ignore"); w.writeheader()
        for d in chosen: w.writerow(d)
    with open(os.path.join(a.out_dir, "audit_key.csv"), "w", newline="", encoding="utf-8") as f:    # private: stratum
        w = csv.writer(f); w.writerow(["pair_id", "stratum"]); [w.writerow([d["pair_id"], d["stratum"]]) for d in chosen]
    print(f"sampled {len(chosen)} pairs from {len(pool)} strata:", {s: len(pool[s]) for s in strata})
    print("pairs per stratum drawn:", dict(Counter(d["stratum"] for d in chosen)))


def score(a):
    gold = {r["pair_id"]: r for r in csv.DictReader(open(a.audit, encoding="utf-8-sig"))}
    sysv = {r["pair_id"]: r["verdict"].strip().upper() for r in csv.DictReader(open(a.system, encoding="utf-8-sig"))}
    key = {r["pair_id"]: r["stratum"] for r in csv.DictReader(open(a.key, encoding="utf-8-sig"))} if a.key else {}
    C = ["MATCH", "CONFLICT", "UNKNOWN"]; rows, bad = [], []
    for pid, r in gold.items():
        g = r["gold_alignment"].strip().upper()
        if g not in C: bad.append(pid); continue
        if pid not in sysv or sysv[pid] not in C: bad.append(pid); continue
        rows.append((pid, g, sysv[pid]))
    conf = {g: {s: sum(1 for _, gg, ss in rows if gg == g and ss == s) for s in C} for g in C}
    res = {"n_pairs_scored": len(rows), "n_unscored": len(bad), "confusion_gold_rows_system_cols": conf}
    for c in ("MATCH", "CONFLICT"):
        tp = conf[c][c]; pred = sum(conf[g][c] for g in C); act = sum(conf[c].values())
        res[f"{c}_precision"] = round(tp / pred, 4) if pred else None; res[f"{c}_recall"] = round(tp / act, 4) if act else None
        res[f"n_system_{c}"] = pred
    # false conflict = system CONFLICT where gold is not CONFLICT   (costliest error; plan: be conservative)
    fc = [(pid, g) for pid, g, s in rows if s == "CONFLICT" and g != "CONFLICT"]
    res["false_conflicts"] = len(fc); res["false_conflict_share_of_system_conflicts"] = round(len(fc) / res["n_system_CONFLICT"], 4) if res["n_system_CONFLICT"] else None
    names = {"MATCH": {"CONFLICT": "match_called_conflict", "UNKNOWN": "missed_match"},
             "CONFLICT": {"MATCH": "conflict_called_match", "UNKNOWN": "missed_conflict"},
             "UNKNOWN": {"MATCH": "false_match", "CONFLICT": "false_conflict"}}
    et = Counter(names[g][s] for _, g, s in rows if g != s)
    res["error_types"] = dict(et)
    hints = Counter(gold[pid]["error_type_hint"].strip().lower() for pid, g, s in rows if g != s and gold[pid]["error_type_hint"].strip())
    res["annotator_error_type_hints_on_errors"] = dict(hints)
    if key:
        st = defaultdict(lambda: [0, 0])
        for pid, g, s in rows: st[key.get(pid, "?")][0] += 1; st[key.get(pid, "?")][1] += int(g == s)
        res["agreement_by_stratum"] = {k: {"n": n, "agree": round(c / n, 3)} for k, (n, c) in st.items()}
    res["error_pair_ids"] = {"false_conflicts": [p for p, _ in fc], "other_errors": [p for p, g, s in rows if g != s and not (s == "CONFLICT" and g != "CONFLICT")]}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True); json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "error_pair_ids"}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample"); s.add_argument("--corpus_dir", default="data/evidence_corpus"); s.add_argument("--evid_dir", default="member2/evidence_export")
    s.add_argument("--data_dir", default="data"); s.add_argument("--split", default="val"); s.add_argument("--n", type=int, default=100)
    s.add_argument("--seed", type=int, default=20261202); s.add_argument("--out_dir", default=os.path.join(HERE, "..", "results"))
    s.add_argument("--source_csv", default=None, help="offline: CSV with claim_id,claim,passage_id|pid_key,passage")
    t = sub.add_parser("score"); t.add_argument("--audit", required=True); t.add_argument("--system", required=True)
    t.add_argument("--key", default=None); t.add_argument("--out", default=os.path.join(HERE, "..", "results", "numeric_alignment_audit_scores.json"))
    a = ap.parse_args(); sample(a) if a.cmd == "sample" else score(a)
