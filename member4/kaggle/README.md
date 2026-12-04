# Kaggle run: verifier logits (downscaled Member 4 schedule)

About 2 GPU hours on one T4 (or P100), in a single session.

## Steps
1. Locally, run `python member4/kaggle/make_bundle.py`. This writes `member4/kaggle/ir_g9_verifier_bundle.zip`, about 11 MB. Test gold labels are not in it.
2. On Kaggle, go to **Datasets → New dataset** and upload the zip. Keep the dataset private.
3. Create a **New notebook**:
   - Add the dataset.
   - Under **Settings**, set **Accelerator = GPU T4 x1** (or P100) and turn **Internet on**. The models download from Hugging Face.
4. Run one cell (replace `<dataset-folder>` with your dataset's name):
   ```bash
   !cp -r /kaggle/input/<dataset-folder>/* /kaggle/working/ 2>/dev/null || true
   %cd /kaggle/working
   !ls; [ -f ir_g9_verifier_bundle.zip ] && unzip -oq ir_g9_verifier_bundle.zip || true
   !bash member4/kaggle/run_all.sh --lowercase      # drop --lowercase if the casing decision says so
   ```
   If Kaggle unzipped the dataset automatically, the files are already there, and the `unzip` step does nothing.
5. Download `/kaggle/working/neural_verification_final.zip` from the notebook's **Output** panel. Unzip it into `outputs/neural_verification_final/` in the repo.

## What runs
| Step | Run | Data | Purpose |
|---|---|---|---|
| 1 | V2 k=3, seed 13, 2 epochs | train_fit → holdout | epoch selection, 2nd seed |
| 2 | V2 k=0 (claim-only), seed 13, 2 epochs, max_len 128 | train_fit → holdout | epoch selection, 2nd seed |
| 3 | V2 k=3, seeds 1 and 2, best epoch | all train → dev + test logits | final evidence model; evidence controls on dev (seed 1) |
| 4 | V2 k=0, seeds 1, 2 and 3, best epoch | all train → dev + test logits | final claim-only model |

Logits are written for the whole official dev set (Dev-A and Dev-B), but fusion uses Dev-B only once. Test logits are written and never scored.

## Cuts from the original plan (to be disclosed in the README)
- **V1 second seed:** V2 beat V1 by +0.115 macro-F1 on the holdout, against a bootstrap half-width of 0.030 (`member3/results/verifier_rule_k3.json`).
- **k=1 / k=5 sweep.**
- **Third seed for the evidence model.**

## v2 verifier runs (`run_v2.sh`, about 1h45 on one T4)
Rebuild and re-upload the bundle first (`python member4/kaggle/make_bundle.py`), then run one cell:
```bash
!bash member4/kaggle/run_v2.sh
```
Download `/kaggle/working/neural_verification_v2.zip` (rewritten after every run, so it is usable even if the session
stops early) and unzip it into `outputs/neural_verification_v2/`.

| Order | Run | Purpose |
|---|---|---|
| 1-2 | DeBERTa-v3-large NLI (`V2L`, lr 1e-5, batch 4 x 8) + style normalisation, k=0 and k=3, seed 1 | main candidate |
| 3 | current recipe (V2 base, no style norm), k=0 and k=3, seed 1; also scored on test-styled dev | how much the style cue costs on test-like claims |
| 4 | V2 base + style normalisation, k=0 and k=3, seed 1 | separates the style fix from the model size |
| 5 | large k=0, seed 2 | only if time is left |

All runs: lowercase, 2 epochs, trained on all train claims, dev and test logits written (test never scored here).
If the large k=3 run runs out of GPU memory, change its line to add `--max_len 320`.
