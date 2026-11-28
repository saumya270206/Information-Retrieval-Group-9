"""Fine-tune an NLI cross-encoder: (evidence, claim) -> True / Conflicting / False."""
import argparse, json, os, random
import numpy as np, torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
from src.common import L2I, LABELS, get_label_map, load_claims, load_evidence, macro_f1
from src.nli import predict_logits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--evid_dir", default="data/retrieved")
    ap.add_argument("--evidence", default="rerank", choices=["none", "bm25", "hybrid", "rerank"])
    ap.add_argument("--top_k", type=int, default=5)
    ap.add_argument("--model", default="MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli")
    ap.add_argument("--out", default=None)
    ap.add_argument("--max_len", type=int, default=384)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    out = a.out or f"checkpoints/{a.evidence}_k{a.top_k}"
    os.makedirs(out, exist_ok=True)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tr, va = load_claims(a.data_dir, "train"), load_claims(a.data_dir, "val")
    tr_ev = load_evidence(a.evid_dir, "train", a.evidence, len(tr), a.top_k)
    va_ev = load_evidence(a.evid_dir, "val", a.evidence, len(va), a.top_k)
    tr_c, va_c = [x["claim"] for x in tr], [x["claim"] for x in va]
    y_tr = np.array([L2I[x["label"]] for x in tr]); y_va = np.array([L2I[x["label"]] for x in va])

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        a.model, num_labels=3, ignore_mismatched_sizes=True).to(device)
    lmap = get_label_map(model.config.label2id)       # our label -> head column
    order = [lmap[l] for l in LABELS]                  # head columns in canonical order
    print("label map:", lmap)

    # class-weighted CE (sqrt inverse frequency) for the 58% / 18% / 24% imbalance
    cnt = np.bincount(y_tr, minlength=3)
    w = (len(y_tr) / (3 * cnt)) ** 0.5
    wcol = torch.zeros(3, device=device)
    for ci, col in enumerate(order):
        wcol[col] = float(w[ci])
    lossf = torch.nn.CrossEntropyLoss(weight=wcol)

    def collate(batch):
        e, c, y = zip(*batch)
        enc = tok(list(e), list(c), truncation="only_first", max_length=a.max_len,
                  padding=True, return_tensors="pt")
        return enc, torch.tensor([order[i] for i in y])

    loader = DataLoader(list(zip(tr_ev, tr_c, y_tr)), batch_size=a.bs, shuffle=True, collate_fn=collate)
    steps = (len(loader) // a.accum) * a.epochs
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    sch = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")

    best = -1
    for ep in range(a.epochs):
        model.train(); run = 0.0
        for i, (enc, y) in enumerate(loader):
            enc, y = enc.to(device), y.to(device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                lg = model(**enc).logits
            loss = lossf(lg.float(), y) / a.accum
            scaler.scale(loss).backward(); run += loss.item() * a.accum
            if (i + 1) % a.accum == 0:
                scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt); scaler.update(); opt.zero_grad(); sch.step()
            if (i + 1) % 200 == 0:
                print(f"ep{ep+1} step {i+1}/{len(loader)} loss {run/(i+1):.4f}", flush=True)
        lg = predict_logits(model, tok, va_ev, va_c, order, a.max_len, 32, device)
        f1 = macro_f1(y_va, lg.argmax(1))
        print(f"== epoch {ep+1}: dev macro-F1 = {f1:.4f}", flush=True)
        if f1 > best:
            best = f1
            model.save_pretrained(out); tok.save_pretrained(out)
            json.dump(lmap, open(f"{out}/label_map.json", "w"))
    print(f"best dev macro-F1: {best:.4f}  (checkpoint in {out})")


if __name__ == "__main__":
    main()
