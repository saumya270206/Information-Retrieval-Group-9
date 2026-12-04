"""Task 5: casing check.

Runs the EXISTING baseline checkpoint (the one behind README's `final` / `v2l4` rows) on the
official dev claims twice -- original casing vs. lowercased claims -- with identical evidence,
and reports the macro-F1 change with a group-resampled paired bootstrap CI.  Then fixes the
normalize_text() rule:

    |delta| inside the CI half-width -> no measurable effect -> keep lowercase=False
                                        (DeBERTa-v3 is cased; fewer surprises downstream)
    lowercase significantly WORSE      -> keep lowercase=False
    lowercase significantly BETTER     -> set lowercase=True

Needs: torch, transformers, the real data (not LFS pointers), a checkpoint dir with label_map.json.
Run from the repo root, e.g.

  python member3/src/m3_casing_check.py --model_dir checkpoints/v2l4 --evidence v2l4_numdedup \
      --data_dir data --evid_dir data/retrieved --top_k 5

Raw (offset-free) logits are used, plus the frozen offsets if --offsets is given, so the
result is not tangled with dev-tuned calibration.  Writes member3/results/casing_check.json
and member3/results/casing_dev_{orig,lower}.csv.  `--apply` edits the default in m3_common.py.
"""
import argparse, json, os, re, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))   # repo root for `src.*`

from m3_common import LABELS as M3_LABELS, load_claims, normalize_text
from bootstrap import paired_bootstrap


def run_model(model_dir, claims, evid, max_len, bs):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from src.common import LABELS as CANON            # [True, Conflicting, False] = column order of predict_logits
    from src.nli import predict_logits
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).float().to(dev)
    lmap = json.load(open(os.path.join(model_dir, "label_map.json")))
    order = [lmap[l] for l in CANON]
    return predict_logits(model, tok, evid, claims, order, max_len, bs, dev), CANON


def decide(delta, half_width, ci):
    if ci[0] <= 0 <= ci[1]:
        return False, f"lowercasing changes macro-F1 by {delta:+.4f}, inside the paired-bootstrap CI " \
                      f"(half-width {half_width:.4f}): no measurable effect -> keep original casing (lowercase=False)"
    if delta > 0:
        return True, f"lowercasing improves macro-F1 by {delta:+.4f} (CI excludes 0) -> lowercase=True"
    return False, f"lowercasing hurts macro-F1 by {delta:+.4f} (CI excludes 0) -> keep original casing (lowercase=False)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--evid_dir", default="data/retrieved")
    ap.add_argument("--evidence", default="rerank")
    ap.add_argument("--top_k", type=int, default=5)
    ap.add_argument("--max_len", type=int, default=384)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--offsets", default=None, help="optional 'Conflicting,False' frozen offsets, e.g. 0.0,0.3")
    ap.add_argument("--groups", default=os.path.join(HERE, "..", "splits", "claim_groups.csv"))
    ap.add_argument("--out_dir", default=os.path.join(HERE, "..", "results"))
    ap.add_argument("--apply", action="store_true", help="edit the default of normalize_text() in m3_common.py")
    a = ap.parse_args()

    from src.common import load_evidence
    claims = load_claims(a.data_dir, "val")
    ids = [c["claim_id"] for c in claims]
    y = [c["label"] for c in claims]
    texts = [c["claim"] for c in claims]
    evid = load_evidence(a.evid_dir, "val", a.evidence, len(claims), a.top_k)

    variants = {"orig": texts, "lower": [t.lower() for t in texts]}   # lowercase claims only; evidence untouched
    preds = {}
    for name, tx in variants.items():
        lg, canon = run_model(a.model_dir, tx, evid, a.max_len, a.bs)
        if a.offsets:                                      # canon = [True, Conflicting, False]
            c_off, f_off = (float(v) for v in a.offsets.split(","))
            lg = lg + np.array([0.0, c_off, f_off])
        p = [canon[i] for i in lg.argmax(1)]
        preds[name] = p
        pd.DataFrame({"claim_id": ids, "claim": tx, "verdict": p}).to_csv(
            os.path.join(a.out_dir, f"casing_dev_{name}.csv"), index=False)

    g = pd.read_csv(a.groups)[["claim_id", "group_id"]].set_index("claim_id").loc[ids, "group_id"].values
    r = paired_bootstrap(y, preds["lower"], preds["orig"], g)        # A = lowercased, B = original
    changed = int(np.sum(np.array(preds["lower"]) != np.array(preds["orig"])))
    use_lower, why = decide(r["diff_A_minus_B"], r["half_width"], r["ci95"])
    n_lower_claims = sum(t != t.lower() for t in texts)
    out = {"model_dir": a.model_dir, "evidence": a.evidence, "top_k": a.top_k, "offsets": a.offsets,
           "n_claims": len(ids), "claims_with_uppercase": n_lower_claims,
           "macroF1_original": r["macroF1_B"], "macroF1_lowercased_claims": r["macroF1_A"],
           "delta_lower_minus_orig": r["diff_A_minus_B"], "ci95": r["ci95"], "half_width": r["half_width"],
           "predictions_changed": changed, "bootstrap": r,
           "decision_lowercase": use_lower, "reason": why}
    os.makedirs(a.out_dir, exist_ok=True)
    json.dump(out, open(os.path.join(a.out_dir, "casing_check.json"), "w"), indent=1)
    print(json.dumps({k: out[k] for k in ("macroF1_original", "macroF1_lowercased_claims", "delta_lower_minus_orig",
                                          "ci95", "predictions_changed", "decision_lowercase", "reason")}, indent=1))

    if a.apply:
        p = os.path.join(HERE, "m3_common.py")
        s = open(p, encoding="utf-8").read()
        s2 = re.sub(r"def normalize_text\(text, lowercase=\w+\)", f"def normalize_text(text, lowercase={use_lower})", s)
        open(p, "w", encoding="utf-8").write(s2)
        print(f"m3_common.normalize_text default set to lowercase={use_lower}" if s != s2 else "m3_common.py already has this default")


if __name__ == "__main__":
    main()
