# Member 2 – running summary (updated as work is completed)

> IMPORTANT: every file under `data/` in the zip is a **Git LFS pointer** (~130 bytes), not real data.
> Nothing could be run on the real corpus/retrieval files here. All scripts were smoke-tested on a synthetic
> mini-dataset (`member2/tests/make_synth_data.py`) and are meant to be run by you on the real data
> (Kaggle/Colab/terminal after `git lfs pull` or after uploading the real data folder).

## Status
| Task | Status | Files |
|---|---|---|
| T1 export + manifest + integrity checks | DONE (tested on synthetic) | `src/m2_common.py`, `src/m2_export.py`, `src/m2_repro_check.py` |
| T2 pilot pool / judging sheets / judged metrics | pending | |
| T3 R1–R4 experiments | pending | |

## Task 1 – how to run (repo root, real data in place)
```bash
git lfs pull                      # if you cloned from GitHub; otherwise copy the real data/ folder in
python -m src.common --corpus data/evidence_corpus          # must print 426740
# (a) export + manifest + integrity checks (CPU, ~1-3 min, no retrieval)
python -m src.m2_export --data_dir data --corpus_dir data/evidence_corpus --evid_dir data/retrieved \
       --cache_dir cache --out_dir member2/evidence_export
# (b) reproduction check: re-run retrieval ONCE into a separate dir (GPU), then compare
python -m src.retrieve    --corpus_dir data/evidence_corpus --out_dir data/retrieved_repro --cache_dir cache
python -m src.retrieve_v2 --splits train val test --prefix v2l4 --lam 4 --out_dir data/retrieved_repro --cache_dir cache
python -m src.m2_repro_check --a data/retrieved --b data/retrieved_repro --out member2/repro_check.json
```
Outputs: `member2/evidence_export/evidence_{split}_{RA|v2l4}_top{3|5}.{csv,json}` and `retrieval_manifest.json`.
CSV columns: `claim_id,split,row_index,system,k,rank,score,passage_id,snippet_date`. JSON adds claim + passage text.
`claim_id = {split}_{row_index:05d}` (row index in the original claim file). label/url/doc are never exported.

Things to look at in the manifest on the real run
* `corpus.n_passages` must be 426740; `corpus.has_snippet_date` tells you whether the raw corpus has `snippet_date`
  (if false, `corpus.fields_seen_in_records` lists which fields exist – adapt `DATE_KEYS` in `src/m2_common.py`).
* `retrieved_files[*].integrity.ok` all true; claim counts: val should be 3084, test 3656 (derived from the README
  confusion matrices – the script warns if different); train is checked against the claim file.
* `retrieved_files[*].score_stats` for `rerank` / `v2l4_numdedup`: if rerank scores lie in [0,1] the MiniLM scores are
  sigmoid-squashed, which means `lam=4` in v2l4 lets the numeric bonus dominate the cross-encoder. This matters for the
  Task-2 key question; report it.
* Expected claim counts for train are not in the README; the check uses the claim file row count.

Notes for other members
* Member 3 (Task 8 NLI features) / Member 4 (evidence input) / Member 5: use `evidence_*_RA_top3.json` (keyed by claim_id).
* Member 5: `snippet_date` is exported per passage so dates are never parsed as quantities.
