# Fact-Checking Numerical Claims (CheckThat! 2025 Task 3, QuanTemp)

## Team
| Name | Roll No. | Contribution |
|---|---|---|
| Saumya Singh | 24AI10006 | Built the baseline for the full pipeline and implemented its retrieval stack: corpus loader, BM25 (bm25s) and dense (bge-small) retrieval fused with RRF, and MiniLM cross-encoder reranking, producing the evidence files for train, dev and test. |
| Ishika Pajankar | 24AI10028 |  |
| Durva Daga | 24AI10025 |  |
| Abhishek Kumar | 24AI10007 |  |
| Prerona Majhi | 24AI10003 |  |

## 1. Introduction
Given a claim containing numbers or dates, the system retrieves evidence from a 426,740-snippet corpus and labels the
claim **True / False / Conflicting**. The metric is macro-averaged F1. Our system is a retrieve-then-verify pipeline:
hybrid sparse + dense retrieval, cross-encoder reranking, and a fine-tuned DeBERTa-v3 NLI classifier over
`(retrieved evidence, claim)`. No LLM APIs are used; every model is open-source and runs on a free Colab T4 GPU.
The `doc` / `url` fields of the claim files (the fact-checkers' own article, which contains the answer) are dropped at
load time (`src/common.py::load_claims`) and are never used.

**Final result: dev macro-F1 = 0.5800, test macro-F1 = 0.5365.**

## 2. Method
1. **Corpus loading**: all files in the evidence folder are parsed into `(doc_id, text)` pairs (`src/common.py`); 426,740 snippets.
2. **Sparse retrieval**: BM25 (`bm25s`, English stop-words, English stemmer), claim used as the query, top-100.
3. **Dense retrieval**: `BAAI/bge-small-en-v1.5` embeddings of the whole corpus (fp16, max 128 tokens, cached to disk), cosine top-100.
   Queries use the BGE retrieval instruction prefix.
4. **Fusion**: Reciprocal Rank Fusion (k = 60) of the two lists, keep the top-50 candidates.
5. **Reranking**: cross-encoder `cross-encoder/ms-marco-MiniLM-L-6-v2` (max length 192) rescores the 50 candidates; the top-5 are kept.
6. **Verification**: `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` fine-tuned on train.
   - Input: the top-5 evidence snippets joined with `" | "` as the premise, the claim as the hypothesis; max length 384.
   - Label mapping re-uses the pretrained NLI head: True = entailment, Conflicting = neutral, False = contradiction.
   - Hyperparameters: 3 epochs, AdamW, lr 2e-5, weight decay 0.01, 10 % linear warm-up, batch 8 x 4 gradient accumulation
     (effective 32), fp16 autocast, gradient clipping 1.0, seed 42.
   - Class-weighted cross-entropy (square-root inverse frequency) for the 58 % / 18 % / 24 % False / True / Conflicting imbalance.
   - The epoch with the best dev macro-F1 is kept (epoch 3).
7. **Fallback**: a claim with no retrieved evidence receives the string "no evidence found", so the classifier falls back to claim-only cues.
8. **Calibration**: per-class logit offsets (Conflicting, False; grid [-2, 2], step 0.1) tuned on dev to maximise macro-F1
   (selected: Conflicting -0.4, False -0.3), then frozen and applied unchanged to test.

Retrieval is run by our own pipeline for train, dev and test alike, so the classifier sees the same evidence distribution at
training and test time. The provided BM25 evidence files are not required.

## 3. Results

The task has no gold evidence-relevance judgements, so retrieval MRR@1/MRR@5 cannot be computed. We report the task metric,
macro-F1, and measure each retrieval component by its downstream effect on macro-F1 (ablations are dev-only; test was
scored once, for the final system).

| System | Dev macro-F1 | Test macro-F1 |
|---|---|---|
| TF-IDF + logistic regression, claim only | 0.5172 | n/a |
| TF-IDF + logistic regression, claim + reranked evidence | 0.5180 | n/a |
| DeBERTa NLI, claim only (no retrieval) | 0.5762 (0.5812 with offsets) | n/a |
| DeBERTa NLI + BM25 top-5 | 0.5661 (0.5710 with offsets) | n/a |
| DeBERTa NLI + hybrid (BM25 + dense, RRF) top-5 | 0.5583 (0.5613 with offsets) | n/a |
| DeBERTa NLI + hybrid + cross-encoder rerank top-5 (no calibration) | 0.5717 | n/a |
| **+ dev-tuned class offsets (final system)** | **0.5800** | **0.5365** |

Per-class F1 of the final system:

| Class | Dev F1 | Test F1 |
|---|---|---|
| True | 0.5231 | 0.4808 |
| False | 0.7937 | 0.7710 |
| Conflicting | 0.4233 | 0.3577 |
| **Macro** | **0.5800** | **0.5365** |

Confusion matrices (rows = gold, columns = predicted; order True, False, Conflicting):

| Dev | True | False | Conflicting |   | Test | True | False | Conflicting |
|---|---|---|---|---|---|---|---|---|
| True | 340 | 94 | 183 |   | True | 350 | 224 | 143 |
| False | 154 | 1360 | 281 |   | False | 235 | 1736 | 304 |
| Conflicting | 189 | 178 | 305 |   | Conflicting | 154 | 268 | 242 |

Dev macro-F1 by claim taxonomy: temporal 0.588, statistical 0.569, comparison 0.541, interval 0.532.
(A stray label `"temporal   "` with trailing whitespace appears in the dev data on a handful of claims, F1 0.267; we did not merge it.)

**Ablation finding (negative result).** Fine-tuning a DeBERTa NLI model clearly beats the TF-IDF baselines (0.57 vs 0.52 dev
macro-F1), but adding our retrieved evidence did **not** improve on the claim-only model: claim-only 0.5762, BM25 0.5661,
hybrid 0.5583, hybrid + rerank 0.5717 (raw dev macro-F1, single seed). Cross-encoder reranking recovers about 1.3 points
over plain hybrid fusion and is the best of the retrieval variants, but all differences between the four DeBERTa variants are
about one point, which is within the noise we would expect from a single run, so we cannot claim that any retrieval
component helps. The most likely reasons: (i) the corpus is a generic snippet collection retrieved with the whole claim as
the query, so the top-5 snippets are often topically related but do not contain the figures needed to verify the claim;
(ii) the NLI model therefore partly learns from claim wording and numeric patterns (a known "claim-only" bias in
fact-checking datasets); (iii) concatenating five loosely related snippets adds noise. We kept hybrid + rerank + offsets
as the final system because it was fixed and scored on test before the other ablations were run, and the test set was
scored only once as required by the protocol; the claim-only variant would have been equivalent within noise (dev 0.5812 vs 0.5800
with offsets). Promising next steps would be query decomposition (the provided sub-questions), fewer but better-targeted
snippets, and multiple seeds.

**Error analysis.** *Conflicting* is the hardest class (F1 0.42 dev / 0.36 test): it is confused with both True and False,
which is expected because it describes claims that are partly right and needs fine-grained numeric comparison against
evidence that is often only loosely related. *False* is the easiest, largely because it is the majority class.
The drop from dev to test (0.580 to 0.537) is partly because the class offsets were tuned on dev, and partly because the
test distribution differs (more False, fewer Conflicting). Training loss falls well below the dev plateau by epoch 3,
so the model is somewhat overfit to train.

## 4. Discussion
We used: tokenisation, stop-word removal and stemming for BM25 indexing; TF-IDF weighting with a logistic-regression
baseline; BM25 ranking; dense (bi-encoder) retrieval with vector similarity search; rank fusion (RRF) to combine sparse and
dense rankings; two-stage retrieve-and-rerank with a cross-encoder; and evaluation with macro-F1, per-class
precision/recall, confusion matrices and error analysis by claim taxonomy. Class imbalance was handled with weighted loss
and threshold (logit-offset) calibration on the development set. Our ablations (Section 3) also showed that, with this corpus
and query strategy, retrieval did not measurably improve the NLI classifier over a claim-only model.

## 5. How to run
Tested on a Colab T4 GPU (retrieval about 25 min, fine-tuning about 1 h).

```bash
git clone <your-repo> && cd <your-repo>
pip install -r requirements.txt

# put the Drive files here:
#   data/train_claims_quantemp.json  data/val_claims_quantemp.json  data/test_set_english_claim.json
#   data/english_test_gold_labels.json   (scoring only)
#   data/evidence_corpus/                (the evidence corpus folder)
python -m src.common --corpus data/evidence_corpus          # sanity check: prints 426740 snippets

# 1. retrieval (BM25 + dense + RRF + rerank) for train / val / test  -> data/retrieved/
python -m src.retrieve --corpus_dir data/evidence_corpus

# 2. dev-only ablations -> results/results.csv
bash scripts/run_ablations.sh

# 3. final system: train, tune offsets on dev, predict test
python -m src.train --evidence rerank --top_k 5 --out checkpoints/final
python -m src.predict --model_dir checkpoints/final --evidence rerank --top_k 5 --predict_test

# 4. scoring
python evaluate_t3.py --gold data/val_claims_quantemp.json --pred predictions/dev_predictions.csv
python evaluate_t3.py --gold data/english_test_gold_labels.json --pred test_predictions.csv   # run once, at the end
```
`bash scripts/run_all.sh` runs the whole final pipeline. Out of memory: add `--bs 4 --accum 8` or `--max_len 256`.
The predictions of our final run are in `test_predictions.csv`.