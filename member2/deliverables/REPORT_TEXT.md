# Member 2 report text (retrieval evidence quality)

## Method and caveats
Judged pooled recall@5 on two pilots, kept separate: a 40-claim pilot and a 100-claim pilot (val split). Passages from each system's top-5 were pooled, de-duplicated, shuffled and labelled SUPPORTS, REFUTES, RELATED or IRRELEVANT with system identity and gold verdict hidden. Recall is relative to the judged pool, not the whole corpus. The 100-claim labels were not adjudicated by a human, and no inter-annotator agreement is available for them. Intervals are paired bootstrap percentile intervals over claims (10,000 resamples) and cover claim sampling only, not labelling error. Only 37 of the 100 claims (19 for refutation) have a judged supporting or refuting passage, so all comparisons are underpowered.

## R-B rule
R-B replaces R-A only if support-or-refute Recall@5 improves and Refutation Recall@5 does not decrease. A tie keeps R-A. Proxy MRR is never used. A win whose bootstrap interval includes 0 is reported as "nominal win, not distinguishable from R-A".

## 100-claim pilot (system versus R-A)
- R1best_ce: nominal win (support-or-refute 0.676 vs 0.663, refutation 0.654 vs 0.627; difference is one passage on one claim; CI [0.000, +0.045]). Not distinguishable from R-A. No R-B files are shipped.
- v2l4: lower than R-A on support-or-refute (-0.038), refutation (-0.044) and support (-0.047); none of the intervals exclude 0. The direction is suggestive, not established. R-A is kept.
- HYBRID (BM25 + dense, no reranker): highest point estimates (support-or-refute +0.110, refutation +0.145), intervals include 0 (11 claims better, 8 worse). It is not an R-B candidate by default.
- R1eq_ce, R1eq_nd, R1best_nd: no improvement; R-A kept.

## R3 (50 claims, a subset of the 100-claim pilot)
MiniLM reproduced R-A on 50/50 claims. bge-reranker-base scored lower than R-A: support-or-refute 0.478 vs 0.633 (diff -0.155, CI [-0.355, +0.047]), refutation 0.384 vs 0.606 (diff -0.222, CI [-0.496, +0.065]); worse on 13 claims and better on 5 for support-or-refute. The intervals include 0, so the difference is not distinguishable at this sample size (26 claims with a judged supporting or refuting passage). R-A is kept. These 50 claims are part of the 100-claim pilot, so R3 and the 100-claim table are not independent evidence. The R3 numbers were computed on the 50-claim subset only and must not be mixed with the 100-claim table.

## Labelling robustness for the R3 pool
The 106 new R3 passages were labelled twice independently (agreement 88/106, Cohen's kappa 0.67; 2 disagreements are REFUTES versus RELATED). Every point estimate moves by at most about 0.01 between the two labellings and no R-B decision changes. The primary table uses the first labelling; the second is a robustness check and is never merged with it.

## Interpretation limits
- No retrieval variant is distinguishable from R-A at the 95% level.
- HYBRID scoring above the reranked systems is a hypothesis for further testing, not a finding. R3 does not support the explanation that the MiniLM reranker alone is the weak link, because the larger reranker did worse on refutation. Possible causes (the reranker rewards topical relevance rather than a verdict, and reranking discards the fused rank signal) are untested.
- R4 (BGE-base) is not triggered: the judged results do not show the dense model missing relevant evidence, since HYBRID, which includes the dense model, is the best system and BM25 alone the weakest.

## Note on agreement
The two labellings of the R3 and R2 pool sheets (88/106 agreement, Cohen's kappa 0.67 on the R3 sheet) were both produced by human labellers . The Labelling used for the pilots is human-adjudicated.
