# Fact-Checking Numerical Claims (CheckThat! 2025 Task 3, QuanTemp)

## Team
| Name | Roll No. | Contribution |
|---|---|---|
| Saumya Singh | 24AI10006 | Built the baseline for the full pipeline and implemented its retrieval stack (corpus loader, BM25 + dense retrieval with RRF fusion, cross-encoder reranking, evidence files for train/dev/test), then improved retrieval with number-aware reranking, near-duplicate removal and a proxy MRR metric, and evaluated sub-question queries. |
| Ishika Pajankar | 24AI10028 | Evaluation, validation and governance (`member3/`). Defined stable claim IDs and duplicate-aware group IDs, and built the leakage-controlled grouped splits (train_fit / train_holdout / Dev-A / Dev-B). Wrote the evaluation script, the paired group-bootstrap test used for every model decision, and the experiment registry. Ran the casing check. Wrote the annotation guidelines and computed inter-annotator agreement and adjudication. Built the verifier-selection rule, the frozen NLI features and the numeric-alignment audit sampler and scorer, and computed judged retrieval metrics on the 40-claim pilot. |
| Durva Daga | 24AI10025 | Built the numerical reasoning module (quantity parser, claim–evidence alignment, features, tests) and the fusion layer; ran the Kaggle verifier training, the Dev-B and test evaluation, retrieval experiments R2/R3. After the system was frozen, ran a pre-registered post-freeze study (Section 3.3b): evidence-aware numerical fusion (evidence × numeric interactions, confidence gating, alignment-quality features, a-priori feature selection, LR vs LightGBM), calibration and ensembling (mean logits vs mean probabilities, seed stacking), alignment-aware evidence reranking judged on the 100-claim pool, and a claim-style error analysis that traces the dev-to-test drop to PolitiFact claim style. None of the variants beat F3, so F3 was kept. |
| Abhishek Kumar | 24AI10007 | Retrieval evaluation (`member2/`, `src/m2_*`). Exported the evidence for every split with a manifest and integrity checks, and built the blind judged pools and annotation sheets (40- and 100-claim pilots). Wrote the judged retrieval metrics and the paired bootstrap over claims. Ran the retrieval experiments R1 (query-group fusion), R2 (numeric-aware BM25) and R3 (alternative rerankers), and wrote the R-B decision tables, the retrieval error analysis and the report text. Ran the full-split retrieval reproduction check and recorded the cache fingerprint. |
| Prerona Majhi | 24AI10003 | Neural verification: DeBERTa V1/V2 comparison, claim-only ablation, evidence-shuffling control and paired group-bootstrap evaluation. |

## 1. Introduction
Given a claim containing numbers or dates, the system retrieves evidence from a 426,740-snippet corpus and labels the
claim **True / False / Conflicting**. The metric is macro-averaged F1.

**Final system.**
1. **Retrieval (R-A):** BM25 + dense retrieval, fused with RRF, then reranked by a MiniLM cross-encoder.
2. **Two fine-tuned DeBERTa-v3 NLI verifiers:**
   - a claim-only model;
   - a model that reads the claim plus the top-3 retrieved passages.
3. **Fusion:** a small logistic-regression layer combines the two models' log-probabilities.

We also built a rule-based numerical reasoning module: a quantity parser, claim–evidence alignment and 30 numerical
features. It was tested as an extra fusion input but was **not** selected. Section 3.5 explains why.

No LLM APIs are used, and every model is open-source. The claim files' `doc` / `url` fields (the fact-checkers' own
article, which contains the answer) are dropped at load time (`src/common.py::load_claims`) and never used.

| System | Dev macro-F1 | Test macro-F1 |
|---|---|---|
| Baseline (Section 2.7) | 0.5800 (full dev, epoch + offsets tuned on dev) | 0.5365 |
| **Final system (F3 fusion)** | **0.5875** (Dev-B, held out, scored once) | **0.5435** |

**How we kept the evaluation honest.**
- All selection used train and dev only.
- Dev was split into **Dev-A**, used for fitting and selection, and **Dev-B**, used once to confirm.
- The test set was scored **once** for the final system, after it was frozen.
- Neither the earlier baseline nor the final system used test labels for any decision.

## 2. Method

### 2.1 Data splits and leakage control (`member3/`)
- **Grouped splits.** Claims are grouped by shared fact-check URL and by near-duplicate text, so that copies of one claim
  never sit on both sides of a split (`member3/results/leakage_report.json`: 100 official-dev claims overlap train by
  URL or text).
- **Train.** Train is split into **train_fit** (8,516 claims) and **train_holdout** (1,419). The holdout is used only to
  choose epochs and verifiers, and to run the numerical kill-or-keep test.
- **Dev.** The official dev set is split by group into **Dev-A** (2,004) and **Dev-B** (1,080). Dev-A is used to fit and
  select the fusion; Dev-B is used once to confirm it.
- **Guards in code.** `member5/src/train_fusion.py --confirm` refuses to score Dev-B a second time, and
  `member5/src/predict_final.py --score` writes a lock file and refuses to score test again.
- **Significance.** Every system comparison uses a paired bootstrap with 10,000 resamples, resampling groups rather than
  claims (`member3/src/bootstrap.py`). A difference counts only if its 95 % CI excludes 0. When it doesn't, we keep the
  simpler or earlier system.

### 2.2 Retrieval (R-A, unchanged from the baseline)
1. **BM25:** `bm25s` with English stop-words and stemmer; the claim is the query; top-100.
2. **Dense:** `BAAI/bge-small-en-v1.5` (fp16, max 128 tokens, cached); cosine similarity; top-100.
3. **Fusion:** Reciprocal Rank Fusion with k = 60, keeping 50 candidates.
4. **Rerank:** `cross-encoder/ms-marco-MiniLM-L-6-v2` (max length 192); top-5 kept. The verifier uses the top-3.

We evaluated four retrieval variants. None was adopted:
- **`v2l4`:** number-aware reranking. Final score = cross-encoder logit + 4 × (share of the claim's normalised numbers
  found in the snippet), followed by near-duplicate removal (token Jaccard ≥ 0.8).
- **Decomposed sub-question queries:** fused into the RRF with weight 0.5. Only the question text is used; the provided
  `top_k_doc` passages are never read.
- **R1:** query-group fusion.
- **R3:** alternative rerankers.

Section 3.1 has the results.

### 2.3 Neural verifiers (`src/train_verifier.py`, `member4/src/m4_final_runs.py`)
- **Base model:** V2 = `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`, with a freshly initialised 3-class head. It
  replaced V1 = `microsoft/deberta-v3-base` after the holdout comparison in Section 3.4.
- **Two models:**
  - **Claim-only (k = 0):** the claim alone, max length 128.
  - **Evidence (k = 3):** the claim plus the top-3 R-A passages, each tagged `[PASSAGE i]`. The token budget is split
    evenly between passages; max length 384.
- **Training:** AdamW, lr 2e-5, weight decay 0.01, 10 % linear warm-up, batch 8 × 4 accumulation, unweighted
  cross-entropy.
- **Epochs:** chosen on train_holdout. Both models peaked at epoch 2.
- **Final models:** retrained on all of train for 2 epochs. The claim-only model uses 3 seeds and the evidence model
  2 seeds, and their logits are averaged per model.
- **Lowercasing:** all text is lowercased because the test claims are lowercase (Section 3.4).
- **Compute:** about 2 T4 GPU hours on Kaggle, via `member4/kaggle/run_all.sh --lowercase`.

### 2.4 Numerical reasoning module (`src/numeric_reasoning.py`, `member5/src/m5_features.py`)
- **Parser.** Extracts quantities: value, scale word, unit, approximation or bound markers, and the year or period, with
  their context words.
- **Alignment.** Each claim quantity is aligned with each passage quantity as **MATCH**, **CONFLICT** or **UNKNOWN**.
- **Where the rules come from.** To avoid overfitting to training sentences, the rules follow written conventions
  rather than train examples:
  - **Year vs count:** AP/Chicago style for telling a year from a count, plus a closed list of irregular plural nouns.
  - **Labels are nominal:** a closed class of label nouns ("Flight 370", "Article 15", "No. 5") is never compared
    numerically.
  - **Same property required:** a CONFLICT is raised only when the two quantities describe the same property, i.e. their
    context words overlap on the same side of the number.
- **Tests.** 64 convention-based tests on invented sentences (`tests/test_numeric_reasoning_spec.py`).
- **Stability check.** Rule firing rates are compared on train_fit, train_holdout and Dev-A (`member5/src/m5_rule_stability.py`).
- **Features.** 30 numerical features per claim over the top-3 evidence, in seven groups: claim, raw overlap, match,
  conflict, error, time and other.

### 2.5 Fusion (`member5/src/train_fusion.py`)
- **Inputs.** Per claim: the averaged log-probabilities of the claim-only model ("claim") and the evidence model
  ("evidence"), the 30 numerical features ("numeric"), and Member 3's frozen NLI features ("nli": entailment,
  contradiction and neutral, max and mean over the top-3).
- **Configurations:**

  | Config | Inputs |
  |---|---|
  | F0 | claim |
  | F1 | evidence |
  | F2 | numeric |
  | **F3** (pre-registered priority) | claim + evidence |
  | F4 | evidence + numeric |
  | F5 | claim + evidence + numeric |
  | F5n | F5 + nli |

- **Classifier.** Multinomial logistic regression with standardised inputs and C chosen from a grid. A small LightGBM
  was the challenger; LR beat it in every configuration.
- **Validation.** On Dev-A only: 5-fold StratifiedGroupKFold, repeated 3 times.
- **Class offsets.** Additive offsets on the Conflicting and False log-probabilities are fitted on the out-of-fold
  predictions. They are kept only if they raise out-of-fold macro-F1 by ≥ 0.005.
- **Selection rule.** A config other than F3 wins only if its out-of-fold gain over F3 has a bootstrap CI above 0. None
  did, so **F3** was chosen: LR with C = 1, offsets Conflicting +0.2 and False +0.6.
- **Final fit.** F3 was refit on all of Dev-A, confirmed once on Dev-B, and frozen
  (`member5/results/fusion_frozen_model.pkl`).

### 2.6 Evaluation
- **Classification:** official scorer `evaluate_t3.py` (macro-F1, per-class P/R/F1, confusion matrix).
- **Retrieval:** two measures.
  - **Proxy MRR (dev and test).** There are no gold evidence labels, so a snippet counts as relevant if it contains *all*
    the claim's normalised numbers and ≥ 40 % of its content words. Only claims with a number are scored. This uses no
    labels, so it can also be computed on test.
  - **Judged retrieval (dev).** Passages from a pool of 100 dev claims were human-labelled SUPPORTS, REFUTES, RELATED or
    IRRELEVANT. We report support-or-refute Recall@5 and MRR.

### 2.7 Baseline system (earlier submission, kept for reference)
- **Retrieval and input:** R-A top-5 evidence joined with `" | "` as the premise, the claim as the hypothesis, max length 384.
- **Model and training:** V2, cased text, 3 epochs, seed 42, sqrt-inverse-frequency class weights.
- **Tuned on the full official dev set:** the epoch, and per-class logit offsets (grid [-2, 2]).
- **Scores:** dev 0.5800, test 0.5365.

## 3. Results

### 3.1 Retrieval quality

**Proxy MRR (top-5).** Dev: 2,588 claims with a number. Test: 3,178 claims with a number. Rows marked † were run on
test **only for the label-free proxy metric**; no test predictions were made with them.

| Retrieval | Dev MRR@1 | Dev MRR@5 | Dev Recall@5 | Test MRR@1 | Test MRR@5 | Test Recall@5 |
|---|---|---|---|---|---|---|
| BM25 | 0.2090 | 0.2367 | 0.2821 | 0.2546 | 0.2857 | 0.3351 |
| BM25 + dense (RRF) | 0.2145 | 0.2394 | 0.2798 | 0.2602 | 0.2908 | 0.3386 |
| **+ MiniLM rerank (R-A, used by the final system)** | **0.2342** | **0.2578** | **0.2937** | **0.2999** | **0.3217** | **0.3590** |
| + number-aware rerank (lam = 2) | 0.2643 | 0.2837 | 0.3118 | – | – | – |
| + dedup (lam = 2) | 0.2643 | 0.2846 | 0.3141 | – | – | – |
| + dedup (lam = 4), `v2l4` † | 0.2790 | 0.2974 | 0.3261 | 0.3357 | 0.3516 | 0.3760 |
| + sub-question queries (lam = 4) | 0.2790 | 0.2966 | 0.3234 | – | – | – |

**Caveat on `v2l4`.** The proxy rewards snippets that contain the claim's numbers, which is exactly what `v2l4` boosts,
so part of its proxy gain is built in. It also did not raise classification F1. On the full dev set, `v2l4` vs R-A
(same verifier recipe) was 0.5835 vs 0.5800: +0.003, CI [-0.013, +0.020], a tie
(`member3/results/bootstrap_v2l4_vs_RA.json`). R-A was therefore kept.

**Judged retrieval** (`member2/pilot_100_r3/`): 100-claim dev pool, of which 38 claims have at least one SUPPORTS or
REFUTES passage.

| System | Support-or-refute Recall@5 | Refute Recall@5 | MRR |
|---|---|---|---|
| BM25 | 0.509 | 0.371 | 0.198 |
| HYBRID (BM25 + dense, RRF) | 0.746 | 0.721 | 0.265 |
| **R-A (rerank)** | **0.639** | **0.583** | **0.246** |
| v2l4 | 0.604 | 0.546 | 0.251 |
| R1 best (query-group fusion + CE) | 0.652 | 0.608 | 0.241 |

- **HYBRID vs R-A:** +0.107 support-or-refute recall, CI [-0.035, +0.258], so not significant.
- **R3 rerankers:** judged on the 50 claims they were run on.
  - The MiniLM variant returned exactly the same passages as R-A.
  - The bge reranker was worse: −0.155, CI [-0.355, +0.047]. It lost on 13 claims and won on 5.
- **Verdict:** no variant beat R-A significantly, so retrieval was frozen at R-A.

### 3.2 Final system on test (scored once)

| Class | Precision | Recall | F1 | Baseline test F1 |
|---|---|---|---|---|
| True | 0.462 | 0.625 | 0.531 | 0.481 |
| False | 0.786 | 0.788 | 0.787 | 0.771 |
| Conflicting | 0.411 | 0.252 | 0.312 | 0.358 |
| **Macro** | | | **0.5435** | **0.5365** |

Test confusion matrices (rows = gold; columns = predicted True / False / Conflicting):

| Gold | Final system | Baseline |
|---|---|---|
| True | 448 / 198 / 71 | 350 / 224 / 143 |
| False | 314 / 1793 / 168 | 235 / 1736 / 304 |
| Conflicting | 208 / 289 / 167 | 154 / 268 / 242 |

**What changed vs the baseline.**
- **Overall:** +0.007 macro-F1. The baseline's test predictions are kept in `test_predictions.csv` (repository root);
  the final system's are in `predictions/test_predictions.csv`.
- **True and False improved.**
- **Conflicting got worse.** The final system predicts Conflicting for only 11 % of test claims, against 25.5 % on Dev-B
  and 18 % in the test gold labels. The offsets were fitted on dev, where Conflicting is more frequent and easier to
  predict, and they did not transfer to test's class mix.

### 3.3 Fusion ablations (Dev-A out-of-fold, Dev-B held out)

Dev-B column: paired group bootstrap vs F3 on Dev-B, 1,080 claims and 1,066 groups.

| Config | Inputs | Dev-A OOF macro-F1 | Dev-B macro-F1 | Dev-B Δ vs F3 [95 % CI] |
|---|---|---|---|---|
| F0 | claim-only | 0.562 | 0.563 | −0.024 [−0.052, +0.002] tie |
| F1 | evidence | 0.563 | 0.572 | −0.015 [−0.041, +0.011] tie |
| F2 | numeric only | 0.413 | 0.393 | −0.195 [−0.233, −0.156] worse |
| **F3** | **claim + evidence** | **0.593** | **0.5875** | – |
| F4 | evidence + numeric | 0.554 | 0.554 | −0.034 [−0.060, −0.009] worse |
| F5 | claim + evidence + numeric | 0.574 | 0.580 | −0.007 [−0.029, +0.015] tie |
| F5n | F5 + NLI features | 0.573 | 0.566 | −0.021 [−0.046, +0.003] tie |

- **Offsets:** F3 scores 0.573 out-of-fold without offsets and 0.593 with them.
- **Combining two views helps but isn't proven:** fusing the claim-only and evidence models beat either alone by
  about 3 points on Dev-A and 1.5–2.5 points on Dev-B, but on Dev-B both CIs still include 0.
- **Numerical features don't help:** adding them never improved the fusion.

Full table: `member5/results/fusion_ablation_results.csv`. Bootstrap details: `fusion_dev_b_bootstrap.json`.

### 3.3b Post-freeze investigation: evidence-aware numerical fusion, calibration, evidence selection (Member 5)

Run after the test score was locked. Saved artifacts only: no verifier was retrained, and **Dev-B and test were not
used**. Code: `member5/src/m5_fusion_v2.py`, `m5_evidence_rerank.py`, `m5_error_analysis.py`; tests in
`tests/test_m5_fusion_v2.py`.

**Protocol.**
1. **Selection on train_holdout (1,419 claims).** It uses the seed-13 *select*-run logits, from models trained on
   train_fit only, so they are out-of-sample. The best variant there is pre-registered as the single candidate.
2. **Confirmation on Dev-A (2,004 claims).** Grouped 5-fold × 3 OOF, with a paired group bootstrap (10,000 resamples)
   against F3.
3. **Cross-fitted class offsets.** The offsets for each fold are fitted on the other folds, so OOF scores are not
   optimistic. F3 reproduces exactly: 0.5728 raw, 0.5927 with offsets, the same as `fusion_selection.json`.

**Fusion variants**: OOF macro-F1 with cross-fitted offsets; Δ vs F3 [95 % CI] is on Dev-A.

| Variant | What is added to F3 | #feat | train_holdout | Dev-A | F1 T / C / F (Dev-A) | Dev-A Δ vs F3 [95 % CI] |
|---|---|---|---|---|---|---|
| **F3** | – | 6 | **0.593** | **0.593** | .532 / .449 / .797 | – |
| F5 | all 30 numeric features | 36 | 0.556 | 0.564 | .511 / .397 / .785 | −0.028 [−0.044, −0.013] |
| B_sel | 11 a-priori alignment features | 17 | 0.568 | 0.570 | .514 / .418 / .777 | −0.023 [−0.037, −0.008] |
| B_int | B_sel + evidence lp × {match, conflict, aligned} | 26 | 0.552 | 0.565 | .494 / .419 / .782 | −0.028 [−0.042, −0.013] |
| B_gate | B_sel + features × evidence uncertainty | 29 | 0.573 | 0.561 | .500 / .404 / .779 | −0.032 [−0.046, −0.017] |
| B_qual | B_sel + alignment quality (match-only, conflict-only, aligned-but-far) | 22 | 0.560 | 0.571 | .507 / .428 / .779 | −0.021 [−0.035, −0.007] |
| B_full | everything above | 43 | 0.562 | 0.574 | .521 / .417 / .784 | −0.019 [−0.032, −0.004] |
| C_prob | seeds averaged as probabilities, not logits | 6 | = F3 ¹ | 0.583 | .516 / .439 / .793 | −0.010 [−0.018, −0.003] |
| C_seeds | each seed as a separate input (stacking) | 15 | = F3 ¹ | 0.592 | .535 / .455 / .787 | −0.000 [−0.011, +0.010] |
| C_agree | claim/evidence disagreement, evidence entropy and margin | 12 | 0.591 | 0.567 | .483 / .432 / .786 | −0.026 [−0.039, −0.012] |

¹ The select run has one seed, so C_prob and C_seeds coincide with F3 on train_holdout.

- **No variant beat F3 on train_holdout,** so the pre-registered candidate is F3 itself and F3 stays the system
  (`fusion_v2_selection.json`, `fusion_v2_dev_a_confirm.json`).
- **Effect of the numeric terms.** Before offsets, the interaction variants are on par with F3 or slightly above it on
  Dev-A (B_int 0.5775 and B_sel 0.5765 vs 0.5728 raw). After offsets they fall 2–3 points below: the numeric terms
  shift probability mass in ways the class offsets no longer correct.
- **LightGBM** was never better than LR (e.g. F3 0.565 vs 0.573 raw on Dev-A), as in v1.
- **Calibration.** Mean logits beat mean probabilities (C_prob −0.010, CI below 0). Per-block temperature scaling and
  class biases are already absorbed by the LR layer on standardised log-probabilities, so they were not run separately.
- **More seeds.** Stacking the five existing seeds is a tie with averaging them, so training more seeds is not expected
  to help.

**Error analysis** (Dev-A OOF, `fusion_v2_error_analysis.csv`). The largest effect is **claim style**:
- Share of claims in PolitiFact house style (a leading "Says …" or quotes), from claim text only: 49 % of train and
  dev claims, but only 27 % of test claims.
- Plain claims are about 76 % False and 14 % Conflicting in every split; styled claims are about 39 % False and
  30–35 % Conflicting.
- F3's Conflicting F1 is **0.21 on plain Dev-A claims vs 0.51 on styled ones**, and its macro-F1 on plain claims
  (0.528) is close to its test score (0.5435). The test drop (Conflicting F1 0.31) is mainly this shift, not a
  numerical failure.
- By numeric state, F3 does best when the evidence MATCHes or CONFLICTs with the claim (0.62) and worst when the claim
  has a quantity but no aligned evidence (0.56).

**Follow-up (motivated by this analysis, so judged on train_holdout first).** `S_style` adds a claim-style indicator
and its interactions with the log-probs to F3.
- train_holdout, plain claims: +0.007 [−0.019, +0.035], a tie; overall 0.584 vs 0.593.
- Dev-A: +0.034 [+0.001, +0.068] on plain claims, but −0.040 on styled ones.
- **Not adopted** (`fusion_v2_followup_style.json`). The principled fix is style normalisation inside the verifier,
  which is the v2 Kaggle runs (`pipeline/verifier_select.py`).

**Experiment D: alignment-aware evidence selection** (`evidence_rerank_judged.json`). RA's top-5 is reordered with
CE + W·[MATCH or CONFLICT with a claim quantity] + W/2·[claim year in passage]; raw digit overlap is not used.
- Data: Member 2's 100 judged pilot claims. All 500 RA top-5 passages are judged, so nothing unjudged can enter the
  top-3.
- At W = 1 (fixed a priori) the top-3 changes for 17 claims. SUPPORTS/REFUTES passages per claim in the top-3:
  0.47 vs 0.48 for RA, Δ −0.01 [−0.03, 0].
- No weight from 0.25 to 4 helps, so retrieval is unchanged.
- Only **27 % of claims have any SUPPORTS/REFUTES passage in RA's top-3.** Evidence recall, not aggregation, is the
  bottleneck.

**Not run, with reasons.**
- **Passage-level verifier (Experiment A).** It needs per-passage DeBERTa inference and weakly supervised retraining
  (GPU; no checkpoints are stored locally). With 73 % of claims having no SUPPORTS/REFUTES passage in the top-3, any
  passage-level gain is capped.
- **Local LLM reasoning layer.** It is not recommended: it would read the same weak evidence, and a 7B model on a
  T4 needs several hours for dev and test (about 6,700 claims × 3 passages). The fine-tuned DeBERTa NLI verifier is
  the stronger open-source baseline for this format.

### 3.4 Verifier decisions (train_holdout, before any dev use)
| Decision | Result | Choice |
|---|---|---|
| V1 vs V2 (k = 3) | V2 +0.115 macro-F1, CI half-width 0.030 | V2 |
| k = 3 vs k = 0 (V2, cased, seed 42) | +0.015, half-width 0.033: tie | keep both as fusion inputs |
| k = 3 vs k = 0 (V2, lowercased, seed 13) | 0.566 vs 0.556, +0.011, half-width 0.034: tie | keep both |
| Casing (baseline model, dev) | lowercased input −0.013, CI [−0.024, −0.003] | train lowercased |

**Why lowercase despite that result.** The test claims are lowercase. Member 3's check shows a cased model loses about
1.3 points on lowercase input, so we trained on lowercase text to match what the model sees at test time.

**Evidence-use controls** (evidence model, official dev):

| Evidence given to the model | Macro-F1 |
|---|---|
| Real retrieved evidence | 0.555 |
| Another claim's evidence | 0.407 |
| No evidence | 0.410 |
| Evidence from a random claim with the same label | 0.490 |

The model really uses its evidence: swapping or removing it costs about 15 points. The 0.490 for same-label evidence
shows that part of the signal is label-correlated topic or style, not claim-specific facts.

### 3.5 Numerical reasoning module
- **Alignment audit.** 100 dev claim–passage quantity pairs, labelled blind by a human (`member3/results/numeric_alignment_audit.csv`):
  - Agreement with the human labels: 94 %.
  - MATCH: precision 0.80, recall 0.73.
  - The system raised one CONFLICT, and it was wrong.
- **Blind precision sample.** Random Dev-A decisions, judged by a human (`member5/results/blind_precision_sample_dev_a.csv`):
  - MATCH: 21 of 30 correct (70 %).
  - CONFLICT: 4 of 30 correct (13 %).
  - We report these numbers and did not tune the rules on them.
- **Kill-or-keep test.** LR fitted on train_fit and evaluated on train_holdout:

  | System | Macro-F1 |
  |---|---|
  | Majority class | 0.245 |
  | Raw number overlap | 0.315 |
  | Claim-only numeric features | 0.436 |
  | All 30 numerical features | 0.415 |

  The full feature set is not better than the claim-only features (Δ −0.021; the CI lies below 0). One feature,
  `match_with_debunk_cue` (the passage quotes the claim's number while calling it false), is 88 % False on train_fit, but
  it fires for only 2.5 % of claims.
- **Perturbation test** (`member5/results/numeric_perturbation_*`). For 88 gold-True dev claims whose number is matched in
  their evidence, we multiplied that number by 10. The neural logits were held fixed, so this measures the numerical
  module's contribution only.
  - P(True) fell in 70–78 % of claims under F2, F4 and F5n, by 2–5 points on average.
  - Under F5 the response was inconsistent: P(True) fell in only 38 % of Dev-A claims and 52 % of Dev-B claims.
  - Two controls barely moved P(True), by about 0: multiplying an unrelated number in the claim by 10, and deleting a
    word.

  The module reacts to the right signal, but too weakly, and the signal is too rare to change macro-F1.

### 3.6 Earlier ablations (baseline recipe, full dev)
| System | Dev macro-F1 (raw) | Dev macro-F1 (offsets) |
|---|---|---|
| TF-IDF + logistic regression, claim only | 0.5172 | n/a |
| TF-IDF + logistic regression, claim + reranked evidence | 0.5180 | n/a |
| DeBERTa NLI, claim only | 0.5762 | 0.5812 |
| DeBERTa NLI + BM25 top-5 | 0.5661 | 0.5710 |
| DeBERTa NLI + hybrid top-5 | 0.5583 | 0.5613 |
| DeBERTa NLI + hybrid + MiniLM rerank top-5 (baseline) | 0.5717 | 0.5800 |
| DeBERTa NLI + `v2l4` top-5 | 0.5765 | 0.5835 |

### 3.7 Error analysis
- **Conflicting is the hardest class.** Its test F1 is 0.31, and gold-Conflicting claims are mostly predicted False
  (289) or True (208). A Conflicting verdict needs a fine-grained numeric judgement ("partly right", "right number,
  wrong period"), and the top-3 passages rarely contain the exact figure: only 74 % of dev claims have any retrieved
  candidate that shares a number with the claim.
- **False is the easiest class** (F1 0.79); it is also the majority class.
- **True improved the most over the baseline** (+0.05 F1 on test). Fusion helps here because the claim-only and
  evidence models make partly different errors.

## 4. Discussion
**Course topics used.**
- **Text processing:** tokenisation, stop-word removal, stemming.
- **Sparse retrieval:** TF-IDF and BM25 ranking.
- **Dense retrieval:** bi-encoder retrieval with vector similarity search.
- **Combining and reranking:** Reciprocal Rank Fusion; two-stage retrieve-and-rerank with a cross-encoder; query
  expansion (decomposed sub-questions, query-group fusion).
- **Numbers:** normalisation for number-aware ranking, and a rule-based quantity parser and aligner.
- **Evaluation:** retrieval measured with MRR@1, MRR@5 and Recall@5 under both a proxy and pooled human judgements, with
  inter-system pooling; classification measured with macro-F1, confusion matrices and error analysis.
- **Learning methods:** NLI-based verification with transfer learning, late fusion with logistic regression, and class
  imbalance handled by logit offsets.
- **Experimental method:** grouped splits, group-resampled paired bootstrap CIs, and one-shot held-out evaluation.

**The main lesson.** Gains in retrieval quality did not turn into gains in verification. `v2l4` raised proxy MRR@5 by
4 points on dev and 3 on test, but the effect on F1 was a tie. The best judged recall came from plain hybrid retrieval,
not the reranker. The verifier also gets much of its signal from the claim alone: the claim-only model scores about as
well as the evidence model. What helped was combining the two views: F3 was the best configuration on Dev-A and on
Dev-B, and it beat the baseline on test.

**The numerical module.** It is precise when it says MATCH and is principled by design, but its signal is rare and was
already captured by the neural models. We report it as a negative result rather than tune it on dev or test data.

## 5. Deviations and disclosures
- **Downscaled GPU budget (about 2 T4 hours instead of the planned 6–8):**
  - No second seed for V1.
  - No sweep over k = 1 or 5.
  - Only 2 seeds for the evidence model.
  - Only 2 epochs in the selection runs.
  - R4 (a further retrieval variant) was skipped.
- **train_holdout was used twice:** for the V1/V2 and k decisions, and for the numerical kill-or-keep test. Both are
  model-selection uses of training data.
- **Fusion offsets** were tuned on Dev-A out-of-fold predictions, never on Dev-B.
- **Retrieval labels:**
  - The 40-claim pilot pool (`member2/pilot/`) was labelled with LLM assistance (see `member2/SUMMARY.md`), so we treat it
    as indicative only. The 100-claim judged results above use Member 2's labelled sheets, with the 106 new R3 passages
    labelled by hand.
  - R2 (BM25 with canonical numeric tokens, `src/m2_r2_numeric_bm25.py`) is implemented but was not run: it needs the
    dense embedding cache, which takes about 9 CPU hours to build.
- **Test labels were used twice in this repository's history:** once for the baseline, once for the final system. No
  decision about the final system used test labels or the baseline's test score.
- **Dev to test shift:** the dev-fitted offsets transferred poorly for Conflicting (Section 3.2).

## 6. How to run
Run every command from the repository root (`python -m src.x` only works there). The `doc` / `url` fields are never read.

```bash
pip install -r requirements.txt
# data/train_claims_quantemp.json  data/val_claims_quantemp.json  data/test_set_english_claim.json
# data/english_test_gold_labels.json   (final scoring only)
# data/evidence_corpus/                (426,740 snippets)
python -m src.common --corpus data/evidence_corpus          # sanity check: prints 426740

# 1) Retrieval R-A for train/dev/test -> data/retrieved/{split}_{bm25,hybrid,rerank}.json  (GPU recommended)
python -m src.retrieve --corpus_dir data/evidence_corpus
python -m src.proxy_eval --split val  --modes bm25 hybrid rerank
python -m src.proxy_eval --split test --modes bm25 hybrid rerank        # label-free proxy

# 2) Grouped splits (already in member3/splits/)
python member3/src/m3_make_splits.py --data_dir data --out member3/splits

# 3) Neural verifiers on Kaggle (T4, about 2 h). The bundle carries no test gold labels.
python member4/kaggle/make_bundle.py                       # -> member4/kaggle/ir_g9_verifier_bundle.zip
#    on Kaggle, from the unpacked bundle:  bash member4/kaggle/run_all.sh --lowercase
#    unzip the downloaded neural_verification_final.zip into outputs/neural_verification_final/
python member3/src/m3_verifier_rule.py --v1 <V2 k0 holdout logits> --v2 <V2 k3 holdout logits> --names k0 k3 \
    --out member3/results/verifier_rule_V2_k0_vs_k3_lc_seed13.json

# 4) Numerical module: tests, rule stability, features, kill-or-keep
python -m pytest tests -q
python member5/src/m5_rule_stability.py
python member5/src/m5_features.py --split train
python member5/src/m5_features.py --split val
python member5/src/m5_numeric_only.py
python member5/src/m5_audit_verdicts.py                    # system verdicts for the labelled audit
python member3/src/m3_alignment_audit.py score --audit member3/results/numeric_alignment_audit.csv \
    --key member3/results/audit_key.csv --system member5/results/member5_verdicts.csv

# 5) Fusion: select on Dev-A, confirm ONCE on Dev-B (refuses a second run)
python member3/src/m3_nli_features.py --corpus_dir data/evidence_corpus --evid_dir member2/evidence_export \
    --splits train val --out_dir member3/nli_features       # only needed for F5n
python member5/src/train_fusion.py --select
python member5/src/train_fusion.py --confirm
python member5/src/m5_perturbation.py

# 6) Final test predictions with the frozen model, then score ONCE (writes a lock file)
python member5/src/m5_features.py --split test --allow_test
python member5/src/predict_final.py --predict              # -> predictions/test_predictions.csv
python member5/src/predict_final.py --score                # -> member5/results/test_score.txt
python member5/src/m5_registry_append.py                   # append EXP-010..022 to member3/results/experiment_registry.csv

# 7) Post-freeze investigation, Section 3.3b (CPU; saved logits and features only; never reads Dev-B or test labels)
python member5/src/m5_fusion_v2.py --stage select            # train_holdout -> fusion_v2_selection.json (~7 min)
python member5/src/m5_fusion_v2.py --stage confirm --no_lgbm # Dev-A OOF vs F3 -> fusion_v2_dev_a_cv.csv (~7 min)
python member5/src/m5_fusion_v2.py --followup                # S_style follow-up -> fusion_v2_followup_style.json
python member5/src/m5_error_analysis.py                      # -> fusion_v2_error_analysis.{csv,json}
python member5/src/m5_evidence_rerank.py                     # judged pool -> evidence_rerank_judged.json
python -m pytest tests -q                                    # 203 tests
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

**Optional reproduction of the earlier work:**
- **Baseline:** `bash scripts/run_all.sh`.
- **Retrieval ablations:** `bash scripts/run_ablations.sh`.
- **`v2l4`:** `python -m src.retrieve_v2 --splits train val test --prefix v2l4 --lam 4`.
- **Retrieval judging (Member 2):** see `member2/SUMMARY.md` for `m2_pool`, `m2_extend_pool` and `m2_judged_metrics`.

**Where the outputs are:**
- **Test predictions:** `predictions/test_predictions.csv`, from the final F3 system. Provenance is in
  `predictions/test_predictions_meta.json`.
- **Results:** `member5/results/`, `member3/results/` and `member2/pilot_100_r3/`.


## 7. Baseline and Retrieval (Member 1)

Member 1 built the first complete pipeline: corpus loading, retrieval, a fine-tuned DeBERTa NLI verifier and the
evaluation scripts. The later work builds on it: the final F3 system still uses this retrieval (R-A).

### 7.1 Components
| File | What it does |
|---|---|
| `src/common.py` | Loads the claims (drops the `doc` / `url` fields) and the 426,740-snippet corpus |
| `src/retrieve.py` | BM25 (`bm25s`, stop-words + stemmer, top-100) + dense `BAAI/bge-small-en-v1.5` (top-100) → Reciprocal Rank Fusion (k = 60, 50 candidates) → `cross-encoder/ms-marco-MiniLM-L-6-v2` rerank → top-5. Writes `data/retrieved/{split}_{bm25,hybrid,rerank}.json` |
| `src/retrieve_v2.py`, `src/numeric.py` | Improved retrieval: number-aware rerank (CE logit + `lam` × share of the claim's normalised numbers found in the snippet), near-duplicate removal (token Jaccard ≥ 0.8), optional sub-question queries (question text only, RRF weight 0.5) |
| `src/proxy_eval.py` | Label-free proxy retrieval metric: a snippet is proxy-relevant if it contains all of the claim's numbers and ≥ 40 % of its content words (MRR@1, MRR@5, Recall@5) |
| `src/baseline.py` | CPU baseline: TF-IDF + logistic regression, claim only or claim + evidence |
| `src/train.py`, `src/predict.py` | Fine-tune `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` on (top-5 evidence joined with `" \| "`, claim), max length 384, 3 epochs, seed 42; predict dev/test and tune per-class logit offsets on dev |
| `evaluate_t3.py` | Official scorer: macro-F1, per-class P/R/F1, confusion matrix |
| `scripts/run_all.sh`, `scripts/run_ablations.sh` | Baseline pipeline; dev-only retrieval ablations |

### 7.2 How to run
From the repository root (GPU recommended for retrieval and training; out of memory: add `--bs 4 --accum 8` or
`--max_len 256`):
```bash
pip install -r requirements.txt
python -m src.common --corpus data/evidence_corpus          # sanity check: prints 426740

# Baseline retrieval -> data/retrieved/{split}_{bm25,hybrid,rerank}.json
python -m src.retrieve --corpus_dir data/evidence_corpus

# Dev-only ablations (TF-IDF baselines, DeBERTa with none/bm25/hybrid/rerank evidence) -> results/results.csv
bash scripts/run_ablations.sh

# Baseline final system (scored on test once, kept as test_predictions.csv in the repository root)
python -m src.train --evidence rerank --top_k 5 --out checkpoints/final
python -m src.predict --model_dir checkpoints/final --evidence rerank --top_k 5 --predict_test
python evaluate_t3.py --gold data/val_claims_quantemp.json --pred predictions/dev_predictions.csv

# Improved retrieval (v2l4): number-aware rerank + dedup -> data/retrieved/{split}_v2l4_{ce,num,numdedup}.json
python -m src.retrieve_v2 --splits train val test --prefix v2l4 --lam 4
python -m src.proxy_eval --split val --modes bm25 hybrid rerank v2l4_ce v2l4_num v2l4_numdedup   # -> results/proxy_mrr.csv
python -m src.train --evidence v2l4_numdedup --top_k 5 --out checkpoints/v2l4
python -m src.predict --model_dir checkpoints/v2l4 --evidence v2l4_numdedup --top_k 5 --tag v2l4 --dev_out predictions/dev_v2l4.csv

# Optional: sub-question queries (dev only)
python -m src.retrieve_v2 --splits val --prefix v2sq --lam 4 --decomp_dir data/decomposed_questions_with_mapped_bm25_evidence
python -m src.proxy_eval --split val --modes v2l4_numdedup v2sq_numdedup
```
`bash scripts/run_all.sh` runs the baseline pipeline end to end (the test scoring line is printed, not run).

### 7.3 Results
**Classification on the full official dev set** (`results/results.csv`). "Offsets" = per-class logit offsets tuned on
dev, so that column is optimistic.

| System | Evidence (top-5) | Dev macro-F1 (raw) | Dev macro-F1 (offsets) |
|---|---|---|---|
| TF-IDF + LR, claim only | none | 0.5172 | – |
| TF-IDF + LR, claim + evidence | rerank | 0.5180 | – |
| DeBERTa NLI, claim only | none | 0.5762 | 0.5812 |
| DeBERTa NLI | BM25 | 0.5661 | 0.5710 |
| DeBERTa NLI | hybrid (BM25 + dense, RRF) | 0.5583 | 0.5613 |
| **DeBERTa NLI (baseline)** | **hybrid + MiniLM rerank (R-A)** | **0.5717** | **0.5800** |
| DeBERTa NLI | number-aware rerank + dedup (`v2l4`) | 0.5765 | 0.5835 |

**Baseline on test (scored once): macro-F1 0.5365.** Per-class F1:

| Class | Baseline dev | Baseline test | `v2l4` dev |
|---|---|---|---|
| True | 0.5231 | 0.4808 | 0.5260 |
| False | 0.7937 | 0.7710 | 0.7907 |
| Conflicting | 0.4233 | 0.3577 | 0.4336 |
| **Macro** | **0.5800** | **0.5365** | **0.5835** |

**Proxy retrieval quality**: see the table in Section 3.1. Each stage up to the number-aware boost raises proxy MRR
(dev MRR@5: BM25 0.237 → RRF 0.239 → rerank 0.258 → `v2l4` 0.297). Near-duplicate removal adds almost nothing, and
sub-question queries do not help, because the decomposed questions are mostly paraphrases of the claim.

**Findings.**
- **Retrieval gains don't carry over to classification.** All DeBERTa variants are within about one point of each
  other (0.558–0.577 raw), which is no bigger than run-to-run variation: `v2l4` scored 0.540 / 0.577 / 0.560 after
  epochs 1 / 2 / 3.
- **`v2l4` vs R-A is a tie:** +0.003, CI [−0.013, +0.020] (`member3/results/bootstrap_v2l4_vs_RA.json`), so R-A was kept.
- **The proxy favours `v2l4`.** It rewards snippets that contain the claim's numbers, which is exactly what `v2l4`
  boosts, so part of `v2l4`'s proxy gain is built in.
