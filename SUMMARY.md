# Member 2 – running summary

## Status
| Task | Status | Files |
|---|---|---|
| T1 export + manifest + integrity | **DONE on real data** (2026-12-02): 426,740 passages; train/val/test = 9,935/3,084/3,656 claims; all integrity checks OK | `src/m2_common.py`, `src/m2_export.py`, `member2/evidence_export/` |
| T1 repro re-run (GPU) | pending (needs GPU + `cache/`, which is not in the repo) | `src/m2_repro_check.py` |
| T2 pilot pool + blind sheets | DONE (40 val claims, 426 passages, labelled by Claude, LLM-assisted) | `src/m2_pool.py` |
| T2 judged metrics + numeric-boost check | DONE on pilot (see results below); human spot-check pending | `src/m2_judged_metrics.py`, `src/m2_spotcheck.py` |
| T3 R1 query-group fusion | code ready (GPU) | `src/m2_r1_queryfusion.py`, `src/m2_extend_pool.py` |
| T3 R2, R3, R4 | pending | |

## Findings from the real Task-1 run
* Corpus: no `snippet_date` field. Records are id -> text strings; the date is a prefix inside the text
  (e.g. "2017-12-12  1313 would weaken...", "jun 29, 2019  some milkshakes..."), in mixed formats.
* Rerank scores are raw cross-encoder logits (about -9.4..+10.9), not 0..1. v2l4 = rerank + lam*numeric (max +4).
* HYBRID files carry no scores (rank only). BM25 scores are present.
* Same LFS hash for `*_rerank.json` and `*_v2l4_ce.json` (and `val_v2_ce`): identical files, so rerank is the no-numeric-bonus baseline.
* `cache/` is absent from the repo, so the manifest has no cache fingerprint yet.

## Task 2 – how to run
```bash
python -m src.m2_pool --data_dir data --evid_dir data/retrieved --split val --n 40 --seed 13
# annotators fill the `label` column of member2/pilot/annotation_sheet_A.csv (and B for the double-annotated subset)
python -m src.m2_judged_metrics --sheet_b member2/pilot/annotation_sheet_B.csv
# after adjudication add:  --final member2/pilot/adjudicated.csv
```
Share only the annotation sheets + ANNOTATION_GUIDE.md with annotators; `pool_key.json` holds gold labels and system identity (private).

## Pilot results (40 val claims, 4-system pool; pooled recall; labels = LLM-assisted)
Support-or-refute Recall@5: BM25 .53, HYBRID .60, RA .80, v2l4 .87. Refutation Recall@5: RA .92, v2l4 1.00.
Only 7 REFUTES and 35 SUPPORTS passages in the pool -> per-group numbers are very noisy. v2l4 lost no refuting passage
that RA found (RA-only refutes = 0, v2l4-only = 1). Conclusion so far: no evidence the numeric boost hurts refutation; confirm with a human spot-check and a larger pilot.
R-B rule is not yet applied (needs R1-R4 outputs judged on the same pool).

## Task 3 R1 - how to run (GPU)
```bash
python -c "import json;print(json.dumps(list(json.load(open('member2/pilot/pool_key.json'))['claims'])))" > member2/pilot/pilot_claim_ids.json
python -m src.m2_r1_queryfusion --split val --only_ids member2/pilot/pilot_claim_ids.json --out_dir data/retrieved_r1 --cache_dir cache
python -m src.m2_extend_pool --systems R1eq_ce=data/retrieved_r1/val_r1_eq_ce.json R1best_ce=data/retrieved_r1/val_r1_best_ce.json \
     R1eq_nd=data/retrieved_r1/val_r1_eq_numdedup.json R1best_nd=data/retrieved_r1/val_r1_best_numdedup.json --out_dir member2/pilot_r1
# judge member2/pilot_r1/annotation_sheet_new.csv, then:
python -m src.m2_judged_metrics --key member2/pilot_r1/pool_key.json --more member2/pilot_r1/annotation_sheet_new.csv --out_dir member2/pilot_r1
```

## Task 3 R3 and deliverables - how to run
```bash
# Kaggle (GPU), reuse the saved cache/ if available
python -m src.m2_r3_reranker --split val --only_ids member2/pilot_100_ids.json --n 50 --out_dir member2/r3_results --cache_dir cache
# Mac: add the R3 systems to the judged pool, label the new sheet, then
python -m src.m2_extend_pool --key member2/pilot_100_r1/pool_key.json --sheet member2/pilot_100/annotation_sheet_A.csv \
   --more member2/pilot_100_r1/annotation_sheet_new.csv \
   --systems R3minilm_ce=member2/r3_results/val_r3_minilm_ce.json R3bge_ce=member2/r3_results/val_r3_bge_ce.json --out_dir member2/pilot_100_r3
# after labelling: judged metrics, then the deliverables with the R-B rule
python -m src.m2_report --metrics member2/pilot_100_r3/judged_metrics.json --include v2l4 --out_dir member2/deliverables
```

## Status update (R-B tables done)
* R-B decisions written to member2/deliverables/pilot100 and member2/deliverables/subset50 (m2_report --bootstrap). No candidate ships: R1best_ce and HYBRID are nominal wins, not distinguishable from R-A. v2l4, R1eq, R1best_nd, R3bge_ce keep R-A.
* R3 pool sheet: two labellings, agreement 88/106, kappa 0.67; conclusions identical under both.
* Report paragraphs: member2/deliverables/REPORT_TEXT.md
* A teammate pushed src/m2_r2_numeric_bm25.py (R2, uses their canonical numeric tokens). Not yet run. R4 not triggered.
* Remaining: run R2 on Kaggle, judge its new passages, final deliverables and manifest, retrieval error analysis.

## Status update (R2 done, deliverables built)
* R2 (50 claims): R2ce vs RA identical judged metrics (8/50 lists differ); R2bm25 vs BM25 supref +0.026 [-0.035, +0.120], refutation -0.028 [-0.091, 0.000]; 41 new passages, none supporting or refuting. R-A kept.
* R-B: no candidate ships. HYBRID (all tables) and R1best_ce (100-claim table) are nominal wins, not distinguishable from R-A.
* Error analysis: member2/deliverables/ERROR_ANALYSIS.md. 63 of 100 claims have no decisive passage in any judged top-5 (coverage limit). HYBRID vs RA: 29 vs 20 decisive passages only in one system, claims 11 vs 8. v2l4 vs RA: 3 vs 13, claims 2 vs 9.
* Combined deliverables: member2/deliverables/retrieval_experiments.csv and retrieval_metrics.json (separate tables: pilot100, subset50, subset50_alt_labelling), built by src/m2_final_deliverables.py.
* Not done: full-split retrieval reproduction re-run (Task 1), cache fingerprint in the manifest. Partial reproduction evidence only: MiniLM reproduces R-A on 50/50 claims and the R1 claim control reproduces it on 40/40.

## Status update (Task 1 closed)
* Reproduction re-run done on Kaggle GPU: all 18 retrieved files (train/val/test; bm25, hybrid, rerank, v2l4 variants) reproduce with 100% identical top-5 lists. Details: member2/repro_check.json.
* Dense cache fingerprint recorded in the manifest (built fresh in that session; fp16 GPU encoding).
* Member 2 plan items are all complete or documented as conditional and not triggered (snippet_date absent, R4 not triggered, no R-B files).

# Member 5 – post-freeze study (Durva Daga)
Run after the test score was locked, on saved logits and features only; Dev-B and test were not used. Details and the
full table: README Section 3.3b. Code: `member5/src/m5_fusion_v2.py`, `m5_evidence_rerank.py`, `m5_error_analysis.py`;
tests: `tests/test_m5_fusion_v2.py`.
* Protocol: variants selected on train_holdout (seed-13 select-run logits, out-of-sample), the winner pre-registered and
  confirmed on Dev-A grouped 5-fold x 3 OOF with cross-fitted class offsets and a paired group bootstrap vs F3.
* Evidence-aware numerical fusion: all 30 numeric features, 11 a-priori selected alignment features, evidence-logit x
  numeric interactions, confidence-gated features, alignment-quality features, LR vs LightGBM. All below F3 on both
  sets (Dev-A Δ −0.019 to −0.032, CIs below 0).
* Calibration and ensembling: mean logits beat mean probabilities (−0.010 for probabilities); stacking the five seeds ties with
  averaging (−0.000 [−0.011, +0.010]), so more seeds are not expected to help.
* Alignment-aware evidence reranking (MATCH/CONFLICT and year alignment, no raw digit overlap) on the 100-claim judged
  pool: no gain in SUPPORTS/REFUTES passages in the top-3 at any weight. Only 27 % of claims have any such passage in
  RA's top-3, so evidence recall is the bottleneck.
* Error analysis: claim style (a leading "says" or quotes) covers 49 % of dev claims but 27 % of test claims; F3's
  Conflicting F1 is 0.21 on plain vs 0.51 on styled Dev-A claims, which explains most of the dev-to-test drop. A
  style-conditioned fusion did not hold up on train_holdout (+0.007 [−0.019, +0.035] on plain claims) and was not adopted.
* Decision: F3 stays frozen. Recommended GPU use: the style-normalised v2 verifier runs.
