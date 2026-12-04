# Human labelling (about 3 hours in total)

These labels must come from a person; they are not filled in by a model. Label without looking at any system output: the sheets below contain none.

## 1. Numerical alignment audit: 100 pairs, about 60 min
- **File:** `member3/results/numeric_alignment_audit.csv` (column `gold_alignment`).
- **How the pair is shown:** the quantity is marked `[[like this]]` in `claim_ctx` and `passage_ctx`.
- **Labels** (Member 3's protocol):
  - `MATCH`: same property, unit type and time period, and a compatible value.
  - `CONFLICT`: same property, unit type and time period, but an incompatible value.
  - `UNKNOWN`: property, unit or period differ, or you can't tell. Example: 5% vs 5 percentage points is UNKNOWN.
- **Non-quantities:** about half the pairs mark something that isn't a quantity, such as a date in the snippet's leading timestamp (`jan 19, [[2017]]`), `covid-[[19]]`, or an ordinal. Label those `UNKNOWN` and write `not a quantity` in `notes`. They go fast.
- `error_type_hint` is optional.

## 2. Blind precision sample: 60 rows, about 30 min
- **File:** `member5/results/blind_precision_sample_dev_a.csv` (column `ok_human`).
- **Exception:** this sheet does show the system's verdict (`system_verdict`), because it asks whether that verdict is right. Read the claim, the passage window and the two quantities before you look at it.
- Enter `1` if the verdict is right (MATCH means the passage really states the same figure for the same thing; CONFLICT means it really gives a different figure for the same thing and period). Otherwise enter `0`.

## 3. Retrieval judgements for the new passages: about 1 hour
- **3a, ready now:** `member2/pilot_100_r3/annotation_sheet_new.csv`, 106 passages from R3 (Member 2's run on the 100-claim pool) that were never judged. Column `label`.
- **3b, later:** an R2 sheet with only R2's never-judged passages. I'll write it after R2 runs, extending the same 100-claim pool.
- **Labels:** `SUPPORTS`, `REFUTES`, `RELATED`, `IRRELEVANT`, following `member2/pilot/ANNOTATION_GUIDE.md`.
  - A passage that quotes the claim's number but says it is wrong is REFUTES.
  - A passage that only repeats the claim is RELATED.

When a sheet is done, save it in place and tell me.
