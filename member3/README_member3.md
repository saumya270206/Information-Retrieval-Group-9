# Member 3 - Evaluation, validation, governance (done so far)

Run from this folder. `DATA` = folder with the REAL train/val claim JSONs (not LFS pointers).

| Task | File | Status |
|---|---|---|
| T1 claim_id / normalize_text / group_id | `src/m3_common.py` | done (`normalize_text(lowercase=False)` until T5 casing check) |
| T2 grouped splits | `src/m3_make_splits.py` -> `splits/*.csv`, `split_summary.json` | done |
| T3 registry | `src/m3_registry_seed.py` -> `results/experiment_registry.csv` | seeded (EXP-001..008) |
| T4 evaluate / bootstrap | `src/evaluate.py`, `src/bootstrap.py` | done, reproduces README numbers |
| T5 casing check | needs GPU + checkpoint | pending |
| T6 annotation protocol | needs annotated sheets A/B | pending |
| T7 verifier rule | uses bootstrap.py half-width on holdout | pending (needs V1/V2 logits) |
| T8 frozen NLI features | needs corpus text + GPU | pending |
| T9 numeric audit | with Member 5 | pending |

```bash
python src/m3_make_splits.py --data_dir DATA --out splits
python src/evaluate.py  --data_dir DATA --pred predictions/dev_predictions.csv --subset splits/dev_a.csv
python src/bootstrap.py --data_dir DATA --pred_a predictions/dev_v2l4.csv --pred_b predictions/dev_predictions.csv
python src/m3_registry_seed.py REPO_ROOT DATA
```
Splits hold claim_id, group_id, label, taxonomy only (no url/doc/claim text).
