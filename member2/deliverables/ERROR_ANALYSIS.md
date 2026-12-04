# Retrieval error analysis (judged pilots)

## Scope and caveats
Counts come from the 100-claim pilot (val split). Passages were pooled from BM25, HYBRID, R-A (rerank), v2l4 and the R1 variants, shuffled, and labelled with system identity and gold verdict hidden. Labels come from a single labeller and are not adjudicated by a human. Counts are relative to the judged pool, not the whole corpus. Passages are clustered within claims, so the counts are descriptive; no significance test is claimed beyond the sign tests stated.

## 1. Coverage limits every system
Only 37 of 100 claims have at least one judged supporting or refuting passage in the pool; 63 claims have none in any judged system's top-5. For those claims no change of ranking can help. The pool cannot separate "the corpus lacks decisive evidence" from "every retriever misses it", so this is a ceiling on what ranking work can do, not a diagnosis.

## 2. HYBRID versus R-A (reranked)
HYBRID is the first 5 of the same 50-candidate fused list that the reranker scores, so a decisive passage found only by HYBRID was in the candidate list and was ranked below 5 by the reranker.
- Decisive passages only in HYBRID top-5: 29 (17 refuting). Only in R-A top-5: 20 (9 refuting). In both: 47.
- Claims where HYBRID finds more: 11; R-A finds more: 8; neither finds any: 64 (exact sign test on 11 vs 8, p about 0.65).
- By gold group (33 True, 33 False, 34 Conflicting claims): HYBRID-only 16 / 6 / 7 against R-A-only 10 / 5 / 5. The difference is concentrated in the True group, where it was not inspected passage by passage. Decisive passages are labelled from the passage text alone, so a gold-True claim can have refuting passages (for example a source quoting a different figure).
Reading: the reranker removes some decisive passages and promotes others; on this sample the net difference is not distinguishable from zero.

## 3. Numeric boost (v2l4) versus R-A
- Decisive passages only in R-A top-5: 13 (4 refuting). Only in v2l4: 3 (1 refuting). In both: 54.
- Claims where R-A finds more: 9; v2l4 finds more: 2 (post hoc exact two-sided sign test p about 0.065).
- Of the 13, 8 are in True claims (v2l4-only: 1).
The direction is consistent across the 40-claim and 100-claim pilots only for part of the metrics (the 40-claim pilot, labelled separately, pointed the other way), so the loss is suggestive and not established.

## 4. Other experiments
- R1 (query-group fusion): 1:1 weighting and best-rank aggregation do not separate from R-A; on the 50-claim subset R1best_ce is identical to R-A.
- R2 (numeric-aware BM25): changes 27 of 50 BM25 lists and 8 of 50 reranked lists; no new decisive passage appeared. New passages mostly matched a number without matching what it measures.
- R3 (bge-reranker-base): lower than MiniLM on support-or-refute (0.478 vs 0.633) and refutation (0.384 vs 0.606); intervals include 0.
- R4 (BGE-base) was not triggered: HYBRID, which includes the dense model, is the best system and BM25 alone the weakest.

## 5. Untested explanations
- The reranker is trained for topical relevance and does not target a supporting or refuting verdict.
- Reranking discards the fused rank signal that places some decisive passages in the top 5.
- Numeric overlap rewards passages that share a figure without sharing its meaning (R-A and v2l4 differ in exactly these passages).
Next checks, not done: inspect the reranker rank of the 29 HYBRID-only passages; inspect the 13 passages v2l4 drops for the reason (bonus order or near-duplicate removal); estimate corpus coverage for the 63 claims with no decisive passage.
