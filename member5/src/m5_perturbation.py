"""Member 5, Task 7: perturbation test.  Does the fused model react to the claim's NUMBER?

Qualifying claims: gold-True dev claims with a high-confidence aligned MATCH in their top-3 evidence
(a claim quantity whose alignment is value_equal with >= 2 shared context words).
For each qualifying claim:
  * perturbed:  the matched claim number x 10 (text edited in place, e.g. '40,000' -> '400,000')
  * control A:  an UNRELATED claim number (one that has no match) x 10, when the claim has one
  * control B:  one non-numeric content word deleted (outside the matched quantity's context window)
Evidence is kept fixed (no re-retrieval).  Numerical features are recomputed from the edited claim; the neural
logits are held fixed (they are not recomputed for edited text: option (a) of the plan, agreed with the user),
so the measured change isolates what the NUMERICAL module contributes.
Reports the mean change in P(True) under the frozen fusion models (member5/results/fusion_frozen_model.pkl), for
every config that uses numerical features, separately for Dev-A (fusion fitting data) and Dev-B (held out).

  python member5/src/m5_perturbation.py      # -> member5/results/numeric_perturbation_results.csv / _summary.json
"""
import argparse, json, os, pickle, random, re, sys
from decimal import Decimal

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "member5", "src"))
from src.common import load_claims  # noqa: E402
from src.numeric_reasoning import STOP, align, parse_quantities, MATCH  # noqa: E402
from m5_features import FEATURES, features_for  # noqa: E402
from train_fusion import LABELS, load_inputs, proba_ordered  # noqa: E402

_NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")


def times10(span: str):
    """'40,000' -> '400,000'; '3.5%' -> '35%'; 'five million' -> '50 million' style rendering."""
    m = _NUM.search(span)
    if m:
        raw = m.group().replace(",", "")
        v = Decimal(raw) * 10
        s = f"{v:,.{max(0, -v.normalize().as_tuple().exponent)}f}" if "," in m.group() else \
            format(v.normalize(), "f")
        return span[:m.start()] + s + span[m.end():]
    return None                                           # word numbers are skipped (no safe rendering)


def edit(text, start, end, new):
    return text[:start] + new + text[end:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top_k", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(ROOT, "member5", "results", "numeric_perturbation_results"))
    a = ap.parse_args()
    rnd = random.Random(a.seed)
    frozen = pickle.load(open(os.path.join(ROOT, "member5", "results", "fusion_frozen_model.pkl"), "rb"))
    blocks, _ = load_inputs("val")
    claims = load_claims(os.path.join(ROOT, "data"), "val")
    evid = json.load(open(os.path.join(ROOT, "data", "retrieved", "val_rerank.json"), encoding="utf-8"))
    subset = {}
    for f, name in [("dev_a.csv", "dev_a"), ("dev_b.csv", "dev_b")]:
        for cid in pd.read_csv(os.path.join(ROOT, "member3", "splits", f)).claim_id:
            subset[cid] = name
    configs = {c: v for c, v in frozen["models"].items() if "numeric" in v[2]}

    rows, n_true = [], 0
    for i, c in enumerate(claims):
        cid = f"val_{i:05d}"
        if c.get("label") != "True" or cid not in subset:
            continue
        n_true += 1
        text, passages = c["claim"], [e["text"] for e in evid[i][:a.top_k]]
        cqs = [q for q in parse_quantities(text) if q.unit != "year"]
        pqs = [q for p in passages for q in parse_quantities(p, is_snippet=True)]
        matched = [q for q in cqs if any((al := align(q, p)).label == MATCH and al.reason == "value_equal"
                                         and len(al.shared_context) >= 2 for p in pqs)]
        if not matched:
            continue
        q = matched[0]
        pert_span = times10(q.text)
        if pert_span is None:
            continue
        variants = {"perturbed": edit(text, q.start, q.end, pert_span)}
        unrelated = [u for u in cqs if u not in matched and times10(u.text)]
        if unrelated:
            u = unrelated[0]
            variants["control_unrelated_number"] = edit(text, u.start, u.end, times10(u.text))
        ctx = set(q.context)
        words = [m for m in re.finditer(r"[A-Za-z]{4,}", text)
                 if m.group().lower() not in STOP and not (q.start - 40 <= m.start() <= q.end + 40)]
        if words:
            w = rnd.choice(words)
            variants["control_word_deleted"] = re.sub(r"\s{2,}", " ", edit(text, w.start(), w.end(), ""))
        base_f = features_for(text, passages)
        for cfg, (model, off, inputs) in configs.items():
            def p_true(feats):
                parts = []
                for b in inputs:
                    if b == "numeric":
                        parts.append(np.array([feats[k] for k in blocks["numeric"].columns], dtype=float))
                    else:
                        parts.append(blocks[b].loc[cid].values.astype(float))
                x = np.concatenate(parts)[None, :]
                lp = np.log(np.clip(proba_ordered(model, x), 1e-9, 1)) + np.array([0.0, off[0], off[1]])
                p = np.exp(lp - lp.max()); p /= p.sum()
                return float(p[0, 0])
            p0 = p_true(base_f)
            for vname, vtext in variants.items():
                p1 = p_true(features_for(vtext, passages))
                rows.append({"claim_id": cid, "subset": subset[cid], "config": cfg, "variant": vname,
                             "quantity": q.text, "edited_claim": vtext, "p_true_orig": p0, "p_true_edit": p1,
                             "delta_p_true": p1 - p0})
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    df.to_csv(a.out + ".csv", index=False)
    summ = {"n_true_dev_claims": n_true, "n_qualifying": int(df.claim_id.nunique()) if len(df) else 0,
            "by": (df.groupby(["config", "subset", "variant"]).delta_p_true
                   .agg(["count", "mean", "median", lambda s: float((s < 0).mean())])
                   .rename(columns={"<lambda_0>": "frac_decrease"}).round(4).reset_index().to_dict("records")
                   if len(df) else [])}
    json.dump(summ, open(a.out + "_summary.json", "w"), indent=2)
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
