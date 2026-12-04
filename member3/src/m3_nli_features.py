"""Task 8: frozen NLI features over R-A top-3 evidence (inference only, NO training, NO fine-tuning).

For every claim: score each of its R-A top-3 passages with one frozen NLI checkpoint (premise = passage, hypothesis = claim),
take softmax probabilities, and aggregate per claim: max and mean of entailment, contradiction (and neutral, for completeness).
The label order is read from the model config's id2label -- never hard-coded -- and checked to contain exactly
entailment / neutral / contradiction.  Output is keyed by claim_id for Member 5's fusion.

  python member3/src/m3_nli_features.py --corpus_dir data/evidence_corpus \
      --evid_dir member2/evidence_export --splits train val --out_dir member3/nli_features

Test claims are only scored with --splits ... test AND --allow_test (final inference must be authorised).
Passage text is used exactly as stored in the corpus; claim text as returned by load_claims (no case change).
Claims with fewer than 3 passages use what exists; a claim with none gets NaN features + n_passages=0.
"""
import argparse, hashlib, json, os, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))

DEFAULT_MODEL = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
FEATS = ["ent_max", "ent_mean", "con_max", "con_mean", "neu_max", "neu_mean"]


def resolve_labels(id2label):
    """id2label (from model config) -> {'ent': idx, 'neu': idx, 'con': idx}; fails loudly otherwise."""
    m = {}
    for i, name in id2label.items():
        n = str(name).lower()
        key = "ent" if "entail" in n else "con" if "contra" in n else "neu" if "neutral" in n else None
        if key is None or key in m:
            raise ValueError(f"cannot map id2label={id2label}: expected exactly entailment/neutral/contradiction")
        m[key] = int(i)
    if set(m) != {"ent", "neu", "con"}:
        raise ValueError(f"id2label={id2label} lacks one of entailment/neutral/contradiction")
    return m


def aggregate(pairs_cid, probs, lab, all_cids):
    """pairs_cid: claim_id per scored pair; probs: (N,3) softmax; returns DataFrame indexed by claim_id (all_cids order)."""
    df = pd.DataFrame({"claim_id": pairs_cid, "ent": probs[:, lab["ent"]], "neu": probs[:, lab["neu"]], "con": probs[:, lab["con"]]})
    g = df.groupby("claim_id")
    out = pd.concat({"ent_max": g.ent.max(), "ent_mean": g.ent.mean(), "con_max": g.con.max(), "con_mean": g.con.mean(),
                     "neu_max": g.neu.max(), "neu_mean": g.neu.mean(), "n_passages": g.size()}, axis=1)
    out = out.reindex(all_cids)
    out["n_passages"] = out["n_passages"].fillna(0).astype(int)
    out.index.name = "claim_id"
    return out.reset_index().rename(columns={c: f"nli_{c}" for c in FEATS})


def score_pairs(model_name, premises, hypotheses, max_len, bs):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name).to(dev).eval()
    lab = resolve_labels(model.config.id2label)
    order = np.argsort([len(p) + len(h) for p, h in zip(premises, hypotheses)])
    out = np.zeros((len(premises), model.config.num_labels), dtype=np.float32)
    for s in range(0, len(order), bs):
        b = order[s:s + bs]
        enc = tok([premises[i] for i in b], [hypotheses[i] for i in b], truncation="only_first",
                  max_length=max_len, padding=True, return_tensors="pt").to(dev)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
            lg = model(**enc).logits.float()
        out[b] = torch.softmax(lg, -1).cpu().numpy()
    return out, lab, dict(model.config.id2label)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--corpus_dir", default="data/evidence_corpus")
    ap.add_argument("--evid_dir", default="member2/evidence_export")
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--system", default="RA"); ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--splits", nargs="+", default=["train", "val"])
    ap.add_argument("--allow_test", action="store_true")
    ap.add_argument("--max_len", type=int, default=256); ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--out_dir", default=os.path.join(HERE, "..", "nli_features"))
    a = ap.parse_args()
    if "test" in a.splits and not a.allow_test:
        raise SystemExit("test split requested without --allow_test (final inference must be authorised)")
    from src.common import load_corpus
    from m3_common import load_claims
    ids, texts = load_corpus(a.corpus_dir); corpus = dict(zip(ids, texts))
    os.makedirs(a.out_dir, exist_ok=True)
    mpath = os.path.join(a.out_dir, "nli_features_manifest.json")
    manifest = {"model": a.model, "system": a.system, "k": a.k, "max_len": a.max_len, "splits": {}}
    if os.path.exists(mpath):   # merge, don't overwrite: train and val may be run in separate sessions
        old = json.load(open(mpath))
        same = all(old.get(k) == manifest[k] for k in ("model", "system", "k", "max_len"))
        if same: manifest["splits"] = old.get("splits", {}); manifest["id2label_from_config"] = old.get("id2label_from_config")
        else: print("WARNING: existing manifest has different model/system/k/max_len; starting a fresh manifest")
    for sp in a.splits:
        claims = load_claims(a.data_dir, sp); text = {c["claim_id"]: c["claim"] for c in claims}
        ev = pd.read_csv(os.path.join(a.evid_dir, f"evidence_{sp}_{a.system}_top{a.k}.csv"), dtype={"passage_id": str})
        ev = ev[ev["rank"] <= a.k]
        missing = [p for p in ev.passage_id.unique() if p not in corpus]
        if missing: raise SystemExit(f"{sp}: {len(missing)} passage_ids not in corpus, e.g. {missing[:3]}")
        probs, lab, id2label = score_pairs(a.model, [corpus[p] for p in ev.passage_id], [text[c] for c in ev.claim_id], a.max_len, a.bs)
        feats = aggregate(ev.claim_id.tolist(), probs, lab, [c["claim_id"] for c in claims])
        path = os.path.join(a.out_dir, f"nli_features_{sp}_{a.system}_top{a.k}.csv"); feats.to_csv(path, index=False)
        manifest["splits"][sp] = {"file": os.path.basename(path), "n_claims": len(feats), "n_pairs": int(len(ev)),
                                  "claims_without_evidence": int((feats.n_passages == 0).sum())}
        manifest["id2label_from_config"] = {str(k): v for k, v in id2label.items()}
        print(sp, manifest["splits"][sp])
    json.dump(manifest, open(mpath, "w"), indent=1)


if __name__ == "__main__":
    main()
