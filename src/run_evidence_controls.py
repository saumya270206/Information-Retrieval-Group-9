
import os
import json
import random
import argparse
import numpy as np
import pandas as pd
import torch

from sklearn.metrics import f1_score, accuracy_score
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from train_verifier import load_split, predict


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--data_dir", default="data")
    parser.add_argument("--evidence_dir", default="data/retrieved")
    parser.add_argument(
        "--checkpoint",
        default="outputs/neural_verification/V2_k3_seed42/best_checkpoint"
    )
    parser.add_argument(
        "--split_csv",
        default="member3/splits/train_holdout.csv"
    )
    parser.add_argument(
        "--output_dir",
        default="outputs/neural_verification/evidence_controls"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_len", type=int, default=384)
    parser.add_argument("--batch_size", type=int, default=8)

    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.checkpoint
    ).to(device)

    records = load_split(
        args.data_dir,
        args.evidence_dir,
        "train",
        args.split_csv,
        3
    )

    print("Holdout claims:", len(records))

    # Original evidence
    original_logits = predict(
        model, tokenizer, records, 3,
        args.max_len, args.batch_size, device
    )

    # Shuffle complete evidence sets between claims.
    shuffled_records = [dict(r) for r in records]

    evidence_sets = [r["passages"] for r in records]

    # Sattolo's algorithm: guarantees no fixed points.
    permutation = list(range(len(records)))

    for i in range(len(permutation) - 1, 0, -1):
        j = random.randrange(i)
        permutation[i], permutation[j] = permutation[j], permutation[i]

    assert all(i != permutation[i] for i in range(len(permutation)))


    for i, record in enumerate(shuffled_records):
        record["passages"] = evidence_sets[permutation[i]]

    shuffled_logits = predict(
        model, tokenizer, shuffled_records, 3,
        args.max_len, args.batch_size, device
    )

    y_true = np.array([r["label"] for r in records])

    original_pred = np.argmax(original_logits, axis=1)
    shuffled_pred = np.argmax(shuffled_logits, axis=1)

    results = {
        "original_evidence": {
            "macro_f1": float(f1_score(
                y_true, original_pred,
                labels=[0, 1, 2],
                average="macro",
                zero_division=0
            )),
            "accuracy": float(accuracy_score(y_true, original_pred))
        },
        "shuffled_evidence": {
            "macro_f1": float(f1_score(
                y_true, shuffled_pred,
                labels=[0, 1, 2],
                average="macro",
                zero_division=0
            )),
            "accuracy": float(accuracy_score(y_true, shuffled_pred))
        }
    }

    os.makedirs(args.output_dir, exist_ok=True)

    with open(
        os.path.join(args.output_dir, "shuffle_summary.json"), "w"
    ) as f:
        json.dump(results, f, indent=2)

    pd.DataFrame({
        "claim_id": [r["claim_id"] for r in records],
        "gold_label": y_true,
        "original_pred": original_pred,
        "shuffled_pred": shuffled_pred
    }).to_csv(
        os.path.join(args.output_dir, "shuffle_predictions.csv"),
        index=False
    )

    print("\nEvidence control results:")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
