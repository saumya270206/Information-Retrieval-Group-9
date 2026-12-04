import argparse
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

# Member 3's shared normalizer
sys.path.insert(0, str(Path("member3/src").resolve()))
from m3_common import load_claims, normalize_text


MODELS = {
    "V1": "microsoft/deberta-v3-base",
    "V2": "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
}

LABELS = ["True", "Conflicting", "False"]
LABEL2ID = {label: i for i, label in enumerate(LABELS)}
ID2LABEL = {i: label for i, label in enumerate(LABELS)}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_split(data_dir, evidence_dir, split_name, csv_path, k):
    """Load claims/evidence by original row index, using Member 3's claim IDs."""
    split_df = pd.read_csv(csv_path)
    claims_all = load_claims(data_dir, split_name)

    claim_by_id = {item["claim_id"]: item for item in claims_all}

    with open(
        os.path.join(evidence_dir, f"{split_name}_rerank.json"),
        encoding="utf-8",
    ) as f:
        evidence_all = json.load(f)

    if len(evidence_all) != len(claims_all):
        raise ValueError(
            f"{split_name}: claims={len(claims_all)}, "
            f"evidence={len(evidence_all)}"
        )

    records = []

    for row in split_df.itertuples(index=False):
        claim_id = row.claim_id

        if claim_id not in claim_by_id:
            raise ValueError(f"Unknown claim_id: {claim_id}")

        claim_info = claim_by_id[claim_id]
        row_index = int(claim_info["row_index"])

        claim = normalize_text(claim_info["claim"])

        if "label" not in claim_info:
            raise ValueError(f"Missing label for {claim_id}")

        label = claim_info["label"]
        if label not in LABEL2ID:
            raise ValueError(f"Unexpected label {label!r} for {claim_id}")

        passages = [
            normalize_text(p["text"])
            for p in evidence_all[row_index][:k]
        ] if k > 0 else []

        records.append({
            "claim_id": claim_id,
            "claim": claim,
            "passages": passages,
            "label": LABEL2ID[label],
        })

    return records


def initialize_model(model_name, device):
    config = AutoConfig.from_pretrained(model_name)

    config.num_labels = 3
    config.id2label = ID2LABEL
    config.label2id = LABEL2ID
    config.hidden_dropout_prob = 0.1
    config.cls_dropout = 0.1
    config.pooler_dropout = 0.1

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        config=config,
        ignore_mismatched_sizes=True,
    )

    # Explicitly initialize the same fresh 3-class head for both V1 and V2.
    std = config.initializer_range

    for layer in [model.pooler.dense, model.classifier]:
        nn.init.normal_(layer.weight, mean=0.0, std=std)
        if layer.bias is not None:
            nn.init.zeros_(layer.bias)

    model = model.float().to(device)

    assert model.classifier.out_features == 3
    assert model.config.label2id == LABEL2ID

    print("Model:", model_name)
    print("Label order:", LABELS)
    print("Fresh pooler and classifier initialized.")

    return model


def make_evidence_text(passages, claim, tokenizer, max_len):
    """
    Give each passage its own token budget before concatenation.
    The claim is the second sequence and is never truncated.
    """
    claim_tokens = tokenizer(
        claim,
        add_special_tokens=False,
        truncation=False,
    )["input_ids"]

    # A pair requires three special tokens for this tokenizer.
    available = max_len - len(claim_tokens) - 3

    if available <= 0:
        raise ValueError(
            f"Claim is too long for max_len={max_len}: "
            f"{len(claim_tokens)} claim tokens"
        )

    k = len(passages)
    if k == 0:
        return ""

    # Reserve room for passage markers.
    marker_ids = [
        tokenizer(
            f"[PASSAGE {i + 1}]",
            add_special_tokens=False,
        )["input_ids"]
        for i in range(k)
    ]

    marker_total = sum(len(x) for x in marker_ids)
    remaining = available - marker_total

    if remaining < k:
        raise ValueError("Not enough token space for all passage markers.")

    # Equal passage budget: later passages do not lose their entire content
    # simply because earlier passages were longer.
    per_passage_budget = max(1, remaining // k)

    pieces = []

    for i, passage in enumerate(passages):
        passage_ids = tokenizer(
            passage,
            add_special_tokens=False,
            truncation=True,
            max_length=per_passage_budget,
        )["input_ids"]

        passage_text = tokenizer.decode(
            passage_ids,
            skip_special_tokens=True,
        )

        pieces.append(f"[PASSAGE {i + 1}] {passage_text}")

    return " ".join(pieces)


def make_collate(tokenizer, k, max_len):
    def collate(batch):
        claims = [x["claim"] for x in batch]
        labels = torch.tensor(
            [x["label"] for x in batch],
            dtype=torch.long,
        )

        if k == 0:
            # Genuine claim-only input: a single sequence.
            enc = tokenizer(
                claims,
                truncation=True,
                max_length=max_len,
                padding=True,
                return_tensors="pt",
            )
        else:
            evidence_texts = [
                make_evidence_text(
                    x["passages"], x["claim"], tokenizer, max_len
                )
                for x in batch
            ]

            # Evidence is sequence 1; claim is sequence 2.
            # only_first preserves the claim if any further truncation is needed.
            enc = tokenizer(
                evidence_texts,
                claims,
                truncation="only_first",
                max_length=max_len,
                padding=True,
                return_tensors="pt",
            )

        return enc, labels

    return collate


def predict(model, tokenizer, records, k, max_len, batch_size, device):
    model.eval()
    all_logits = []

    loader = DataLoader(
        records,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=make_collate(tokenizer, k, max_len),
    )

    with torch.no_grad():
        for enc, _ in loader:
            enc = {key: value.to(device) for key, value in enc.items()}

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=(device.type == "cuda"),
            ):
                logits = model(**enc).logits

            all_logits.append(logits.float().cpu().numpy())

    return np.concatenate(all_logits, axis=0)


def save_logits(records, logits, output_path):
    predictions = logits.argmax(axis=1)

    df = pd.DataFrame({
        "claim_id": [x["claim_id"] for x in records],
        "logit_True": logits[:, 0],
        "logit_Conflicting": logits[:, 1],
        "logit_False": logits[:, 2],
        "gold_label": [LABELS[x["label"]] for x in records],
        "pred": [LABELS[x] for x in predictions],
    })

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--data_dir", default="data")
    parser.add_argument("--evidence_dir", default="data/retrieved")
    parser.add_argument("--split_dir", default="member3/splits")
    parser.add_argument("--model", choices=["V1", "V2"], required=True)
    parser.add_argument("--k", type=int, choices=[0, 3], required=True)
    parser.add_argument("--seed", type=int, required=True)

    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--accum", type=int, default=4)
    parser.add_argument("--max_len", type=int, default=384)

    parser.add_argument(
        "--output_dir",
        default="outputs/neural_verification",
    )

    args = parser.parse_args()

    set_seed(args.seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print("Device:", device)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    model_name = MODELS[args.model]

    train_records = load_split(
        args.data_dir,
        args.evidence_dir,
        "train",
        os.path.join(args.split_dir, "train_fit.csv"),
        args.k,
    )

    holdout_records = load_split(
        args.data_dir,
        args.evidence_dir,
        "train",
        os.path.join(args.split_dir, "train_holdout.csv"),
        args.k,
    )

    print("Training claims:", len(train_records))
    print("Holdout claims:", len(holdout_records))
    print("Evidence passages per claim:", args.k)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = initialize_model(model_name, device)

    train_loader = DataLoader(
        train_records,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=make_collate(tokenizer, args.k, args.max_len),
    )

    updates_per_epoch = (
        len(train_loader) + args.accum - 1
    ) // args.accum

    total_steps = updates_per_epoch * args.epochs
    warmup_steps = int(0.1 * total_steps)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=0.01,
    )

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        warmup_steps,
        total_steps,
    )

    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    run_name = f"{args.model}_k{args.k}_seed{args.seed}"
    run_dir = os.path.join(args.output_dir, run_name)
    checkpoint_dir = os.path.join(run_dir, "best_checkpoint")
    os.makedirs(run_dir, exist_ok=True)

    best_f1 = -1.0
    best_epoch = None
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)

        running_loss = 0.0

        for step, (enc, labels) in enumerate(train_loader):
            enc = {
                key: value.to(device)
                for key, value in enc.items()
            }
            labels = labels.to(device)

            # Correct scaling for a final, incomplete accumulation group.
            group_start = (step // args.accum) * args.accum
            group_size = min(
                args.accum,
                len(train_loader) - group_start,
            )

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=use_amp,
            ):
                logits = model(**enc).logits
                loss = nn.functional.cross_entropy(
                    logits.float(),
                    labels,
                )
                scaled_loss = loss / group_size

            scaler.scale(scaled_loss).backward()
            running_loss += loss.item()

            is_accumulation_step = (
                (step + 1) % args.accum == 0
            )
            is_last_batch = (
                step + 1 == len(train_loader)
            )

            if is_accumulation_step or is_last_batch:
                scaler.unscale_(optimizer)

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=1.0,
                )

                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

            if (step + 1) % 200 == 0:
                print(
                    f"Epoch {epoch} | "
                    f"step {step + 1}/{len(train_loader)} | "
                    f"loss {running_loss / (step + 1):.4f}",
                    flush=True,
                )

        # Epoch selection uses train_holdout only.
        holdout_logits = predict(
            model,
            tokenizer,
            holdout_records,
            args.k,
            args.max_len,
            batch_size=32,
            device=device,
        )

        gold = np.array([x["label"] for x in holdout_records])
        pred = holdout_logits.argmax(axis=1)

        holdout_f1 = f1_score(
            gold,
            pred,
            labels=[0, 1, 2],
            average="macro",
            zero_division=0,
        )

        epoch_loss = running_loss / len(train_loader)

        print(
            f"\nEpoch {epoch}/{args.epochs} "
            f"| train loss={epoch_loss:.4f} "
            f"| train-holdout macro-F1={holdout_f1:.4f}",
            flush=True,
        )

        history.append({
            "epoch": epoch,
            "train_loss": epoch_loss,
            "train_holdout_macro_f1": float(holdout_f1),
        })

        if holdout_f1 > best_f1:
            best_f1 = holdout_f1
            best_epoch = epoch

            model.save_pretrained(checkpoint_dir)
            tokenizer.save_pretrained(checkpoint_dir)

            save_logits(
                holdout_records,
                holdout_logits,
                os.path.join(run_dir, "holdout_logits.csv"),
            )

            print("Saved new best checkpoint.")

        with open(
            os.path.join(run_dir, "history.json"),
            "w",
            encoding="utf-8",
        ) as f:
            json.dump(history, f, indent=2)

    summary = {
        "model": args.model,
        "model_name": model_name,
        "k": args.k,
        "seed": args.seed,
        "best_epoch": best_epoch,
        "best_train_holdout_macro_f1": float(best_f1),
        "train_fit_size": len(train_records),
        "train_holdout_size": len(holdout_records),
        "label_order": LABELS,
    }

    with open(
        os.path.join(run_dir, "summary.json"),
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(summary, f, indent=2)

    print("\nTraining complete.")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
