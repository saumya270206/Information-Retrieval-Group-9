#!/usr/bin/env bash
# v2 verifier runs, about 1h45 on one T4, ordered by importance.  Run from the unpacked bundle root on Kaggle:
#   bash member4/kaggle/run_v2.sh
# After EVERY run the outputs are zipped to /kaggle/working/neural_verification_v2.zip, so a session that stops early
# still leaves everything finished so far.  Every run lowercases claims and passages (test claims are lowercase).
# _sn runs also apply claim-style normalisation (style_norm in member4/src/m4_final_runs.py), decided from claim
# text only, never from test labels.  Epochs are fixed at 2 (the holdout selection of the v1 runs chose 2 for both
# base models); there is no time for a separate selection run in this budget.
set -euo pipefail
OUT=outputs/neural_verification_v2
W=/kaggle/working
[ -d "$W" ] || W=.
pack() { (cd "$OUT" && zip -qr "$W/neural_verification_v2.zip" . -x "*.safetensors") && echo "== packed after $1 ($(date +%H:%M))"; }
F="python member4/src/m4_final_runs.py --mode final --out_dir $OUT --lowercase --epochs 2"
LARGE="--model V2L --lr 1e-5 --batch_size 4 --accum 8 --style_norm"

# 1-2) main candidate: DeBERTa-v3-large NLI + style normalisation, claim-only and evidence (k=3) models
$F $LARGE --k 0 --seed 1 --max_len 128;   pack large_k0_s1
$F $LARGE --k 3 --seed 1;                 pack large_k3_s1
# 3) diagnostic: current recipe (base, no style norm), also scored on a test-styled copy of dev
$F --model V2 --k 0 --seed 1 --max_len 128 --styled_dev;  pack diag_k0
$F --model V2 --k 3 --seed 1 --styled_dev;                pack diag_k3
# 4) ablation: base + style normalisation (separates the style fix from the model size)
$F --model V2 --style_norm --k 0 --seed 1 --max_len 128;  pack base_sn_k0
$F --model V2 --style_norm --k 3 --seed 1;                pack base_sn_k3
# 5) if time is left: second seed of the large claim-only model
$F $LARGE --k 0 --seed 2 --max_len 128;   pack large_k0_s2
echo ALL_DONE
