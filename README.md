# Fact-Checking Numerical Claims (CheckThat! 2025 Task 3, QuanTemp)

## Team
| Name | Roll No. | Contribution |
|---|---|---|
| Saumya Singh | 24AI10006 | Built the baseline for the full pipeline and implemented its retrieval stack (corpus loader, BM25 + dense retrieval with RRF fusion, cross-encoder reranking, evidence files for train/dev/test), then improved retrieval with number-aware reranking, near-duplicate removal and a proxy MRR metric, and evaluated sub-question queries. |
| Ishika Pajankar | 24AI10028 | |
| Durva Daga | 24AI10025 | |
| Abhishek Kumar | 24AI10007 | |
| Prerona Majhi | 24AI10003 | Neural verification: DeBERTa V1/V2 comparison, claim-only ablation, evidence-shuffling control and paired group-bootstrap evaluation. |

## 1. Introduction
Given a claim containing numbers or dates, the system retrieves evidence from a 426,740-snippet corpus and labels the
claim **True / False / Conflicting**. The metric is macro-averaged F1. Our system is a retrieve-then-verify pipeline:
hybrid sparse + dense retrieval, cross-encoder reranking, and a fine-tuned DeBERTa-v3 NLI classifier over
`(retrieved evidence, claim)`. No LLM APIs are used; every model is open-source and runs on a free Colab T4 GPU.
The `doc` / `url` fields of the claim files (the fact-checkers' own article, which contains the answer) are dropped at
load time (`src/common.py::load_claims`) and are never used. The `top_k_doc` passages inside the decomposed-question
files are likewise never read; only the question strings are used.

**Baseline system (scored on test): dev macro-F1 = 0.5800, test macro-F1 = 0.5365.**
**Improved retrieval (v2l4, scored on dev only): dev macro-F1 = 0.5835.** Better retrieval raised proxy retrieval quality
but did not change classification F1 beyond noise (Section 3).

## 2. Method

### 2.1 Baseline pipeline
1. **Corpus loading**: all files in the evidence folder are parsed into `(doc_id, text)` pairs (`src/common.py`); 426,740 snippets.
2. **Sparse retrieval**: BM25 (`bm25s`, English stop-words, English stemmer), claim as the query, top-100.
3. **Dense retrieval**: `BAAI/bge-small-en-v1.5` embeddings of the whole corpus (fp16, max 128 tokens, cached), cosine top-100, BGE query prefix.
4. **Fusion**: Reciprocal Rank Fusion (k = 60) of the two lists, keep the top-50 candidates.
5. **Reranking**: cross-encoder `cross-encoder/ms-marco-MiniLM-L-6-v2` (max length 192) rescores the 50 candidates; top-5 kept.
6. **Verification**: `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` fine-tuned on train.
   - Input: top-5 evidence joined with `" | "` as premise, the claim as hypothesis; max length 384.
   - Label mapping re-uses the pretrained NLI head: True = entailment, Conflicting = neutral, False = contradiction.
   - 3 epochs, AdamW, lr 2e-5, weight decay 0.01, 10 % linear warm-up, batch 8 x 4 accumulation (effective 32),
     fp16 autocast, gradient clipping 1.0, seed 42, sqrt-inverse-frequency class weights.
   - The epoch with the best dev macro-F1 is kept.
7. **Fallback**: a claim with no retrieved evidence receives the string "no evidence found".
8. **Calibration**: per-class logit offsets (Conflicting, False; grid [-2, 2], step 0.1) tuned on dev, then frozen for test.

Retrieval is run by our own pipeline for train, dev and test alike, so the classifier sees the same evidence distribution
at training and test time.

### 2.2 Improved retrieval (`src/retrieve_v2.py`, `src/numeric.py`)
The BM25 + dense + RRF + MiniLM pipeline is kept unchanged as the first stage (the `v2_ce` output reproduces the baseline
`rerank` output exactly). On top of the same 50 reranked candidates we add:
- **Number-aware reranking.** Numbers in claim and snippet are normalised (`40,000` = `40000`, `10 million` = `10,000,000`,
  `%`, thousand/million/billion/trillion). Final score = cross-encoder logit + `lam` x (fraction of the claim's numbers
  present in the snippet), with `lam` = 4 (`v2l4`).
- **Near-duplicate removal.** Snippets with token-set Jaccard >= 0.8 to an already selected snippet are skipped.
- **Sub-question queries (evaluated, not adopted).** The provided decomposed questions (question text only) are retrieved
  with BM25 and dense search and fused into the claim's RRF with weight 0.5 (up to 3 per claim).
- **Proxy retrieval metric** (`src/proxy_eval.py`): see Section 3.2.

## 3. Results

### 3.1 Classification (macro-F1)
The task has no gold evidence labels. Ablations are dev-only. The test set was scored once, for the baseline system; the
improved retrieval has **not** been scored on test.

| System | Dev macro-F1 (raw) | Dev macro-F1 (with offsets) | Test macro-F1 |
|---|---|---|---|
| TF-IDF + logistic regression, claim only | 0.5172 | n/a | n/a |
| TF-IDF + logistic regression, claim + reranked evidence | 0.5180 | n/a | n/a |
| DeBERTa NLI, claim only (no retrieval) | 0.5762 | 0.5812 | n/a |
| DeBERTa NLI + BM25 top-5 | 0.5661 | 0.5710 | n/a |
| DeBERTa NLI + hybrid (BM25 + dense, RRF) top-5 | 0.5583 | 0.5613 | n/a |
| DeBERTa NLI + hybrid + MiniLM rerank top-5 (**baseline**) | 0.5717 | 0.5800 | **0.5365** |
| DeBERTa NLI + number-aware rerank + dedup top-5 (`v2l4`) | 0.5765 | 0.5835 | not scored |

Per-class F1:

| Class | Baseline dev | Baseline test | v2l4 dev |
|---|---|---|---|
| True | 0.5231 | 0.4808 | 0.5260 |
| False | 0.7937 | 0.7710 | 0.7907 |
| Conflicting | 0.4233 | 0.3577 | 0.4336 |
| **Macro** | **0.5800** | **0.5365** | **0.5835** |

Baseline confusion matrices (rows = gold, columns = predicted; order True, False, Conflicting):

| Dev | True | False | Conflicting |   | Test | True | False | Conflicting |
|---|---|---|---|---|---|---|---|---|
| True | 340 | 94 | 183 |   | True | 350 | 224 | 143 |
| False | 154 | 1360 | 281 |   | False | 235 | 1736 | 304 |
| Conflicting | 189 | 178 | 305 |   | Conflicting | 154 | 268 | 242 |

**Retrieval did not give a measurable classification gain.** All DeBERTa variants lie within about one point of each
other (0.558 to 0.577 raw). Run-to-run variation is of the same size: for `v2l4`, dev macro-F1 was 0.5398 / 0.5765 / 0.5604
after epochs 1 / 2 / 3, a swing larger than any difference between systems. We therefore do not claim that any retrieval
component improves F1. Likely reasons: (i) the corpus rarely contains the exact figures needed (only 74 % of dev claims
have any retrieved candidate that shares a number with the claim; Recall@5 on the proxy is about 0.33); (ii) the model
partly relies on claim wording, a known claim-only bias in fact-checking data; (iii) concatenating five loosely related
snippets adds noise.

Note that the epoch and the class offsets were selected on the full dev set, so the dev scores are optimistic; the test
score (0.5365) is the unbiased number.

### 3.2 Retrieval quality (proxy MRR, dev)
There are no gold evidence-relevance judgements, so retrieval MRR cannot be computed exactly. We use a **proxy**: a snippet
is relevant to a claim if it contains *all* the claim's numbers (after normalisation) and shares >= 40 % of the claim's
content words. Only the 2,588 dev claims that contain a number are scored. Top-5 lists only.

| Retrieval | MRR@1 | MRR@5 | Recall@5 |
|---|---|---|---|
| BM25 | 0.2090 | 0.2367 | 0.2821 |
| BM25 + dense (RRF) | 0.2145 | 0.2394 | 0.2798 |
| + MiniLM cross-encoder rerank (baseline) | 0.2342 | 0.2578 | 0.2937 |
| + number-aware rerank (lam = 2) | 0.2643 | 0.2837 | 0.3118 |
| + dedup (lam = 2) | 0.2643 | 0.2846 | 0.3141 |
| **+ dedup (lam = 4), `v2l4`** | **0.2790** | **0.2974** | **0.3261** |
| + sub-question queries (lam = 4) | 0.2790 | 0.2966 | 0.3234 |

Every stage up to the numeric boost raises proxy MRR; near-duplicate removal adds almost nothing; sub-question queries
do not help (the decomposed questions are mostly paraphrases of the claim, and the share of claims with a number-matching
candidate drops from 74.1 % to 72.0 %).

**Caveat:** the numeric-boost variants optimise nearly the same signal the proxy measures, so their gain is partly built
in. The proxy is indicative of retrieval quality, not proof; Section 3.1 shows it did not translate into better F1.

### 3.3 Error analysis
*Conflicting* is the hardest class (F1 0.42-0.43 dev, 0.36 test); it is confused with both True and False, which is
expected because it requires fine-grained numeric comparison against often loosely related evidence. *False* is easiest
(majority class). Dev macro-F1 by claim taxonomy (baseline): temporal 0.588, statistical 0.569, comparison 0.541,
interval 0.532 (a stray label `"temporal   "` with trailing whitespace appears on a handful of dev claims; we did not
merge it). The drop from dev (0.580) to test (0.537) reflects dev-tuned epoch and offsets plus a different test class mix.

## 4. Discussion
We used: tokenisation, stop-word removal and stemming for BM25; TF-IDF weighting with a logistic-regression baseline;
BM25 ranking; dense (bi-encoder) retrieval with vector similarity search; rank fusion (RRF); two-stage retrieve-and-rerank
with a cross-encoder; query expansion with decomposed sub-questions; number normalisation for numeric matching;
retrieval evaluation with a proxy MRR/Recall metric; and classification evaluation with macro-F1, confusion matrices and
error analysis by taxonomy. Class imbalance was handled with weighted loss and logit-offset calibration. Our ablations show
that, with this corpus and query strategy, retrieval improved proxy retrieval quality but did not measurably improve the
NLI classifier over a claim-only model.

## 5. How to run
Tested on a Colab T4 GPU. Run every command from the repository root (`python -m src.x` only works there).

```bash
git clone <your-repo> && cd <your-repo>
pip install -r requirements.txt

# put the Drive files here:
#   data/train_claims_quantemp.json  data/val_claims_quantemp.json  data/test_set_english_claim.json
#   data/english_test_gold_labels.json                    (scoring only)
#   data/evidence_corpus/                                 (evidence corpus folder)
#   data/decomposed_questions_with_mapped_bm25_evidence/  (only for the sub-question experiment)
python -m src.common --corpus data/evidence_corpus      # sanity check: prints 426740 snippets

# Baseline retrieval (BM25 + dense + RRF + rerank) -> data/retrieved/{split}_{bm25,hybrid,rerank}.json
python -m src.retrieve --corpus_dir data/evidence_corpus

# Dev-only ablations -> results/results.csv
bash scripts/run_ablations.sh

# Baseline final system
python -m src.train --evidence rerank --top_k 5 --out checkpoints/final
python -m src.predict --model_dir checkpoints/final --evidence rerank --top_k 5 --predict_test
python evaluate_t3.py --gold data/val_claims_quantemp.json --pred predictions/dev_predictions.csv
python evaluate_t3.py --gold data/english_test_gold_labels.json --pred test_predictions.csv   # run ONCE

# Improved retrieval (v2l4): number-aware rerank + dedup -> data/retrieved/{split}_v2l4_{ce,num,numdedup}.json
python -m src.retrieve_v2 --splits train val test --prefix v2l4 --lam 4
python -m src.proxy_eval --split val --modes bm25 hybrid rerank v2l4_ce v2l4_num v2l4_numdedup
python -m src.train --evidence v2l4_numdedup --top_k 5 --out checkpoints/v2l4
python -m src.predict --model_dir checkpoints/v2l4 --evidence v2l4_numdedup --top_k 5 --tag v2l4 --dev_out predictions/dev_v2l4.csv

# Optional: sub-question queries (dev only)
python -m src.retrieve_v2 --splits val --prefix v2sq --lam 4 --decomp_dir data/decomposed_questions_with_mapped_bm25_evidence
python -m src.proxy_eval --split val --modes v2l4_numdedup v2sq_numdedup
```
`bash scripts/run_all.sh` runs the baseline pipeline. Out of memory: add `--bs 4 --accum 8` or `--max_len 256`.
`test_predictions.csv` in this repository comes from the baseline system.

## 6. Neural Verification (Member 4)

### 6.1 Experimental setup

We evaluated whether a neural verifier benefits from retrieved evidence and whether
its predictions are sensitive to evidence quality.

- **V1:** `microsoft/deberta-v3-base`.
- **V2:** `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`.
- **Evidence condition:** top-3 retrieved passages (`k=3`).
- **Claim-only condition:** no evidence passages (`k=0`).
- **Training data:** `train_fit` only.
- **Evaluation data:** `train_holdout` (1,419 claims).
- **Seed:** 42; one training epoch per experiment.
- **Labels:** True, Conflicting, False.
- The claim `doc` and `url` fields were not used as evidence.

### 6.2 Results

| Model | Condition | Macro-F1 | Accuracy |
|---|---|---:|---:|
| V1 | Claim-only | 0.4262 | 0.6399 |
| V1 | Evidence (top-3) | 0.4210 | 0.6420 |
| V2 | Claim-only | 0.5208 | 0.6512 |
| V2 | Evidence (top-3) | **0.5361** | 0.6483 |
| V2 | Shuffled evidence | 0.3624 | 0.6018 |

### 6.3 Statistical comparison

Paired group bootstrap evaluation used 10,000 resamples and a 95% confidence
interval, following the shared team evaluation protocol.

| Comparison (challenger − baseline) | Macro-F1 difference | 95% CI | Decision |
|---|---:|---:|---|
| V2 evidence vs V1 evidence | +0.1151 | [0.0848, 0.1441] | V2 selected |
| V2 evidence vs V2 claim-only | +0.0153 | [-0.0192, 0.0482] | Statistically tied; simpler claim-only baseline retained |

The V2 vs V1 improvement is supported by a confidence interval that excludes zero.
The V2 evidence vs claim-only comparison is statistically tied under the team's
selection rule because the confidence interval includes zero.

### 6.4 Evidence-shuffling control

We shuffled the evidence passages across claims without retraining V2. Macro-F1
fell from 0.5361 with original evidence to 0.3624 with shuffled evidence
(a decrease of approximately 0.1737). This diagnostic suggests that predictions
are sensitive to the supplied evidence, although it does not by itself establish
causal evidence use.

### 6.5 Implementation and artifacts

Member 4 implementation:

- `src/train_verifier.py` — V1/V2 verifier training.
- `src/train_claim_only.py` — claim-only training wrapper.
- `src/run_evidence_controls.py` — evidence-shuffling control.
- `outputs/neural_verification/` — holdout logits, experiment summaries,
  comparison CSV, bootstrap results and final summary.

### 6.6 Limitations

These experiments used one seed (42) and one training epoch per condition.
The evaluation was performed on the train-holdout split, not the official test set.
Although the bootstrap used 10,000 group resamples, this does not replace
experiments across multiple independent training seeds. The results should
therefore be treated as controlled preliminary comparisons, not official
test-set performance.
