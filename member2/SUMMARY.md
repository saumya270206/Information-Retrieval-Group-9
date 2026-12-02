# Member 2 – running summary

## Status
| Task | Status | Files |
|---|---|---|
| T1 export + manifest + integrity | **DONE on real data** (2026-12-02): 426,740 passages; train/val/test = 9,935/3,084/3,656 claims; all integrity checks OK | `src/m2_common.py`, `src/m2_export.py`, `member2/evidence_export/` |
| T1 repro re-run (GPU) | pending (needs GPU + `cache/`, which is not in the repo) | `src/m2_repro_check.py` |
| T2 pilot pool + blind sheets | code ready (tested on synthetic) | `src/m2_pool.py` |
| T2 judged metrics + numeric-boost check | code ready (tested on synthetic) | `src/m2_judged_metrics.py` |
| T3 R1-R4 | pending | |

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
