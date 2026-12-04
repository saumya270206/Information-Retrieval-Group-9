"""Member 4 (completed by Member 5): downscaled verifier runs for Kaggle, reusing src/train_verifier.py unchanged.

Member 4's train_verifier.py trains on train_fit and saves only holdout logits.  This wrapper imports its model,
input-building and prediction code (initialize_model, make_collate, predict) and adds what the plan still needs:

  --mode select   train on train_fit for --epochs, score train_holdout after EVERY epoch (epoch selection on the
                  holdout only, as the plan requires); writes holdout logits per epoch + history.
  --mode final    train on ALL train claims (train_fit + train_holdout) for a fixed --epochs (chosen in select
                  mode), then write logits for the full official dev set and the test set, and (optionally) the
                  evidence-use controls on dev.  Test logits are only written, never scored here.

Downscaled schedule (about 2 T4 GPU hours instead of 6-8): see member4/kaggle/run_all.sh.

Options beyond Member 4's script: any k (0..5), --lowercase (applied after the shared normalize_text to claims and
passages alike; decided by Member 3's casing check), --max_len per run.  Labels for test are never available here:
the Kaggle bundle does not contain english_test_gold_labels.json.

  python member4/src/m4_final_runs.py --mode select --model V2 --k 3 --seed 13 --epochs 2
  python member4/src/m4_final_runs.py --mode final  --model V2 --k 3 --seed 1 --epochs 1 --controls
"""
import argparse, json, os, random, re, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)                                              # train_verifier.py resolves member3/src relative to cwd
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "member3" / "src"))
import train_verifier as tv                                 # noqa: E402  (Member 4's code, unchanged)
from m3_common import load_claims, normalize_text           # noqa: E402

LABELS, LABEL2ID = tv.LABELS, tv.LABEL2ID                   # [True, Conflicting, False]
tv.MODELS["V2L"] = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"   # large NLI model (v2 runs)

_SAYS = re.compile(r"^\W*says?\s*,?\s*(?:that\s+)?", re.I)


def style_norm(claim):
    """Claim-style normalisation (v2).  Train/dev claims carry PolitiFact house style that the test claims lack:
    a leading 'Says ...' (train 9.9 %, dev 10.7 %, test 1.9 %) and double quotes (22 % / 22 % / 7 %), and 'Says'
    claims are 38 % Conflicting in train vs 22 % otherwise.  Decided from the claim TEXT only (no test labels),
    like the casing rule: remove double quotes and a leading 'says'/'say (that)'.  Applied to claims of every
    split; passages are not touched."""
    t = _SAYS.sub("", claim.replace('"', " ").strip())
    return re.sub(r"\s+", " ", t).strip()


def records_for(split, k, evid_dir, data_dir, lowercase, ids=None, style=False):
    """Records in file order (optionally restricted to claim_ids).  label = -1 when the split has no labels."""
    claims = load_claims(data_dir, split)
    evid = json.load(open(os.path.join(evid_dir, f"{split}_rerank.json"), encoding="utf-8"))
    assert len(evid) == len(claims), (split, len(evid), len(claims))
    norm = (lambda t: normalize_text(t).lower()) if lowercase else normalize_text
    keep = set(ids) if ids is not None else None
    out = []
    for c in claims:
        if keep is not None and c["claim_id"] not in keep:
            continue
        out.append({"claim_id": c["claim_id"], "claim": style_norm(norm(c["claim"])) if style else norm(c["claim"]),
                    "passages": [norm(p["text"]) for p in evid[c["row_index"]][:k]] if k > 0 else [],
                    "label": LABEL2ID[c["label"]] if "label" in c else -1})
    return out


def train(model, tok, records, k, a, device):
    loader = DataLoader(records, batch_size=a.batch_size, shuffle=True, collate_fn=tv.make_collate(tok, k, a.max_len))
    updates = (len(loader) + a.accum - 1) // a.accum
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * updates * a.epochs), updates * a.epochs)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    for epoch in range(1, a.epochs + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        run, t0 = 0.0, time.time()
        for step, (enc, labels) in enumerate(loader):          # same loop as train_verifier.py (incl. last group)
            enc = {kk: v.to(device) for kk, v in enc.items()}
            labels = labels.to(device)
            gsize = min(a.accum, len(loader) - (step // a.accum) * a.accum)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                loss = nn.functional.cross_entropy(model(**enc).logits.float(), labels)
            scaler.scale(loss / gsize).backward()
            run += loss.item()
            if (step + 1) % a.accum == 0 or step + 1 == len(loader):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
            if (step + 1) % 200 == 0:
                print(f"epoch {epoch} step {step + 1}/{len(loader)} loss {run / (step + 1):.4f}", flush=True)
        yield epoch, run / len(loader), time.time() - t0


def write_logits(records, logits, path):
    df = pd.DataFrame({"claim_id": [r["claim_id"] for r in records], "logit_True": logits[:, 0],
                       "logit_Conflicting": logits[:, 1], "logit_False": logits[:, 2]})
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)


def macro(records, logits):
    y = np.array([r["label"] for r in records])
    return float(f1_score(y, logits.argmax(1), labels=[0, 1, 2], average="macro", zero_division=0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["select", "final"], required=True)
    ap.add_argument("--model", choices=["V1", "V2", "V2L"], default="V2")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--max_len", type=int, default=384)
    ap.add_argument("--lowercase", action="store_true")
    ap.add_argument("--controls", action="store_true", help="final mode: evidence-use controls on dev")
    ap.add_argument("--style_norm", action="store_true", help="v2: claim-style normalisation for train/dev/test")
    ap.add_argument("--styled_dev", action="store_true",
                    help="final mode, diagnostic: also predict dev with style-normalised claims (test-like dev)")
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--evid_dir", default="data/retrieved")
    ap.add_argument("--split_dir", default="member3/splits")
    ap.add_argument("--out_dir", default="outputs/neural_verification_final")
    ap.add_argument("--model_path", default=None, help="debug: local model dir instead of the hub name")
    ap.add_argument("--limit", type=int, default=None, help="debug: use only the first N records of every split")
    a = ap.parse_args()
    if a.model_path:
        tv.MODELS[a.model] = a.model_path

    tv.set_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device", device, torch.cuda.get_device_name(0) if device.type == "cuda" else "")
    name = f"{a.mode}_{a.model}_k{a.k}_seed{a.seed}" + ("_lc" if a.lowercase else "") + ("_sn" if a.style_norm else "")
    run_dir = os.path.join(a.out_dir, name)
    os.makedirs(run_dir, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(tv.MODELS[a.model])
    model = tv.initialize_model(tv.MODELS[a.model], device)
    ids = lambda f: pd.read_csv(os.path.join(a.split_dir, f)).claim_id.tolist()
    rec = lambda split, idlist=None, k=a.k, style=a.style_norm:         records_for(split, k, a.evid_dir, a.data_dir, a.lowercase, idlist, style)[:a.limit]
    log = {"args": vars(a), "history": []}

    if a.mode == "select":
        tr, ho = rec("train", ids("train_fit.csv")), rec("train", ids("train_holdout.csv"))
        print("train_fit", len(tr), "holdout", len(ho))
        for epoch, loss, secs in train(model, tok, tr, a.k, a, device):
            lg = tv.predict(model, tok, ho, a.k, a.max_len, 32, device)
            f1 = macro(ho, lg)
            write_logits(ho, lg, os.path.join(run_dir, f"holdout_logits_epoch{epoch}.csv"))
            log["history"].append({"epoch": epoch, "train_loss": loss, "holdout_macro_f1": f1, "seconds": secs})
            print(f"epoch {epoch}: loss {loss:.4f}  holdout macro-F1 {f1:.4f}  ({secs:.0f}s)", flush=True)
        log["best_epoch"] = max(log["history"], key=lambda h: h["holdout_macro_f1"])["epoch"]
    else:
        tr = rec("train")                                      # train_fit + train_holdout = all 9,935 claims
        print("train (all)", len(tr))
        for epoch, loss, secs in train(model, tok, tr, a.k, a, device):
            log["history"].append({"epoch": epoch, "train_loss": loss, "seconds": secs})
            print(f"epoch {epoch}: loss {loss:.4f} ({secs:.0f}s)", flush=True)
        dev = rec("val")
        lg = tv.predict(model, tok, dev, a.k, a.max_len, 32, device)
        write_logits(dev, lg, os.path.join(run_dir, "dev_logits.csv"))
        log["dev_a_macro_f1_raw"] = macro([r for r in dev if r["claim_id"] in set(ids("dev_a.csv"))],
                                          lg[[r["claim_id"] in set(ids("dev_a.csv")) for r in dev]])
        if a.styled_dev and not a.style_norm:
            sdev = rec("val", style=True)
            slg = tv.predict(model, tok, sdev, a.k, a.max_len, 32, device)
            write_logits(sdev, slg, os.path.join(run_dir, "dev_logits_styled.csv"))
            in_a = [r["claim_id"] in set(ids("dev_a.csv")) for r in sdev]
            log["dev_a_macro_f1_raw_styled"] = macro([r for r, m in zip(sdev, in_a) if m], slg[in_a])
        test = rec("test")
        write_logits(test, tv.predict(model, tok, test, a.k, a.max_len, 32, device),
                     os.path.join(run_dir, "test_logits.csv"))
        if a.controls and a.k > 0:
            rng = random.Random(a.seed)
            # (1) random evidence from another claim, same structure (derangement)
            perm = list(range(len(dev)))
            while any(i == p for i, p in enumerate(perm)):
                rng.shuffle(perm)
            ctrl = {"random_other_claim": [dict(r, passages=dev[p]["passages"]) for r, p in zip(dev, perm)],
                    # (2) evidence removed at inference (out-of-distribution, interpret cautiously)
                    "evidence_removed": [dict(r, passages=["" for _ in r["passages"]]) for r in dev]}
            # (3) same-label shuffle: evidence of another dev claim WITH THE SAME GOLD LABEL (diagnostic, dev only)
            by = {}
            for i, r in enumerate(dev):
                by.setdefault(r["label"], []).append(i)
            sl = list(range(len(dev)))
            for lab, idx in by.items():
                sh = idx[:]
                rng.shuffle(sh)
                for i, j in zip(idx, sh):
                    sl[i] = j
            ctrl["same_label_shuffle"] = [dict(r, passages=dev[j]["passages"]) for r, j in zip(dev, sl)]
            log["controls_dev_macro_f1"] = {"real_evidence": macro(dev, lg)}
            for cname, recs in ctrl.items():
                cl = tv.predict(model, tok, recs, a.k, a.max_len, 32, device)
                write_logits(recs, cl, os.path.join(run_dir, f"dev_logits_control_{cname}.csv"))
                log["controls_dev_macro_f1"][cname] = macro(recs, cl)
            print("controls (dev macro-F1):", log["controls_dev_macro_f1"], flush=True)
    json.dump(log, open(os.path.join(run_dir, "run_log.json"), "w"), indent=2)
    print("done:", run_dir)


if __name__ == "__main__":
    main()
