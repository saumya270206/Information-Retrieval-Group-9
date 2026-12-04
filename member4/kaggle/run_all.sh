#!/usr/bin/env bash
# Downscaled Member 4 schedule (~2 T4 GPU hours).  Run from the unpacked bundle root on Kaggle:
#   bash member4/kaggle/run_all.sh [--lowercase]
# Pass --lowercase only if Member 3's casing check says so (member3/results/casing_check.json / member4/kaggle/README).
set -euo pipefail
LC="${1:-}"
OUT=outputs/neural_verification_final
R="python member4/src/m4_final_runs.py --model V2 --out_dir $OUT $LC"
SUF=$([ -n "$LC" ] && echo "_lc" || echo "")
best() { python -c "import json;print(json.load(open('$OUT/$1$SUF/run_log.json'))['best_epoch'])"; }

# 1) epoch selection on train_holdout (train_fit only); doubles as the 2nd seed for k=3 and k=0
$R --mode select --k 3 --seed 13 --epochs 2
$R --mode select --k 0 --seed 13 --epochs 2 --max_len 128
E3=$(best select_V2_k3_seed13); E0=$(best select_V2_k0_seed13)
echo "best epochs: k3=$E3 k0=$E0"

# 2) final models on ALL train claims: evidence model 2 seeds (controls on seed 1), claim-only 3 seeds
$R --mode final --k 3 --seed 1 --epochs "$E3" --controls
$R --mode final --k 3 --seed 2 --epochs "$E3"
for s in 1 2 3; do $R --mode final --k 0 --seed $s --epochs "$E0" --max_len 128; done

# 3) package logits/logs (no checkpoints, to keep the download small)
cd "$OUT" && zip -r /kaggle/working/neural_verification_final.zip . -x "*.safetensors" && echo "packed"
