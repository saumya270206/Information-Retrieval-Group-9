# Member 3 - Evaluation, validation, governance (done so far)

Run from this folder. `DATA` = folder with the REAL train/val claim JSONs (not LFS pointers).

| Task | File | Status |
|---|---|---|
| T1 claim_id / normalize_text / group_id | `src/m3_common.py` | done (`normalize_text(lowercase=False)` until T5 casing check) |
| T2 grouped splits | `src/m3_make_splits.py` -> `splits/*.csv`, `split_summary.json` | done |
| T3 registry | `src/m3_registry_seed.py` -> `results/experiment_registry.csv` | seeded (EXP-001..008) |
| T4 evaluate / bootstrap | `src/evaluate.py`, `src/bootstrap.py` | done, reproduces README numbers |
| T5 casing check | `src/m3_casing_check.py` -> `results/casing_check.json` | **code ready, needs GPU + checkpoint** (`--apply` fixes the `normalize_text` default) |
| T6 annotation protocol | `ANNOTATION_GUIDELINES.md`, `src/m3_annotation_agreement.py` | **guidelines + kappa/adjudication done; sheets A/B still unlabelled** |
| T7 verifier rule | `src/m3_verifier_rule.py` | **code ready, waiting for Member 4 holdout logits** |
| T8 frozen NLI features | `src/m3_nli_features.py` -> `nli_features/` | **code ready, needs corpus text + GPU** |
| T9 numeric audit | `src/m3_alignment_audit.py` (sample / score) | **sampler + scorer ready; needs real corpus, labelling, Member 5 verdicts** |

```bash
python src/m3_make_splits.py --data_dir DATA --out splits
python src/evaluate.py  --data_dir DATA --pred predictions/dev_predictions.csv --subset splits/dev_a.csv
python src/bootstrap.py --data_dir DATA --pred_a predictions/dev_v2l4.csv --pred_b predictions/dev_predictions.csv
python src/m3_registry_seed.py REPO_ROOT DATA
```
Splits hold claim_id, group_id, label, taxonomy only (no url/doc/claim text).

## Tasks 5-9 commands
```bash
# T5 (GPU): original vs lowercased dev claims, frozen offsets optional
python member3/src/m3_casing_check.py --model_dir checkpoints/v2l4 --evidence v2l4_numdedup --offsets 0.0,0.3 [--apply]
# T6: after both annotators finish
python member3/src/m3_annotation_agreement.py --sheet_a member2/pilot/annotation_sheet_A.csv --sheet_b member2/pilot/annotation_sheet_B.csv
# T7: Member 4 logits CSV columns: claim_id, logit_True, logit_Conflicting, logit_False (one file per seed)
python member3/src/m3_verifier_rule.py --v1 v1_s1.csv v1_s2.csv --v2 v2_s1.csv v2_s2.csv --out member3/results/verifier_rule.json
# T8 (GPU): R-A top-3, train+val (test needs --allow_test)
python member3/src/m3_nli_features.py --corpus_dir data/evidence_corpus --evid_dir member2/evidence_export
# T9
python member3/src/m3_alignment_audit.py sample --split val --n 100
python member3/src/m3_alignment_audit.py score --audit member3/results/numeric_alignment_audit.csv --system member3/results/member5_verdicts.csv --key member3/results/audit_key.csv
```
Notes: the sampled pilot sheet B holds 106 rows / 10 claims (25% of A). Registry: add an entry for each new run before quoting it in the README.
