#!/usr/bin/env bash
# v2 improvement runs (about 3.5-4 T4 hours in total).  Run from the unpacked bundle root on Kaggle:
#   bash member4/kaggle/run_v2.sh [diag|base|large|all]        (default: all; stages can run in separate sessions)
# Every run lowercases (test claims are lowercase).  _sn runs also apply claim-style normalisation (style_norm in
# member4/src/m4_final_runs.py): decided from claim text only, never from test labels.
#   diag  : current recipe (no style norm), 1 seed each, also scored on a test-styled copy of dev  (~20 min)
#   base  : DeBERTa-v3-base NLI (V2)  + style norm: epoch selection on holdout, then final models   (~1 h)
#   large : DeBERTa-v3-large NLI (V2L) + style norm: epoch selection on holdout, then final models  (~2.5 h)
set -euo pipefail
STAGE="${1:-all}"
OUT=outputs/neural_verification_v2
best() { python -c "import json;print(json.load(open('$OUT/$1/run_log.json'))['best_epoch'])"; }
pack() { (cd "$OUT" && zip -qr "/kaggle/working/neural_verification_v2_$1.zip" . -x "*.safetensors") && echo "packed $1"; }

if [[ $STAGE == diag || $STAGE == all ]]; then
  R="python member4/src/m4_final_runs.py --model V2 --out_dir $OUT --lowercase --styled_dev --epochs 2"
  $R --mode final --k 0 --seed 1 --max_len 128
  $R --mode final --k 3 --seed 1
  pack diag
fi

run_family() {   # $1 = model, $2 = extra args (lr / batch)
  local M=$1; shift
  local R="python member4/src/m4_final_runs.py --model $M --out_dir $OUT --lowercase --style_norm $*"
  $R --mode select --k 3 --seed 13 --epochs 2
  $R --mode select --k 0 --seed 13 --epochs 2 --max_len 128
  local E3 E0; E3=$(best select_${M}_k3_seed13_lc_sn); E0=$(best select_${M}_k0_seed13_lc_sn)
  echo "$M best epochs: k3=$E3 k0=$E0"
  for s in 1 2; do $R --mode final --k 3 --seed $s --epochs "$E3"; done
  for s in 1 2 3; do $R --mode final --k 0 --seed $s --epochs "$E0" --max_len 128; done
}

if [[ $STAGE == base || $STAGE == all ]]; then run_family V2; pack base; fi
if [[ $STAGE == large || $STAGE == all ]]; then run_family V2L --lr 1e-5 --batch_size 4 --accum 8; pack large; fi
