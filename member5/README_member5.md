# Member 5: Numerical reasoning and fusion

Main question: do structured numerical signals add information beyond the neural models?

| Phase | What | Files | Status |
|---|---|---|---|
| 1 | Numerical parser + canonical tokens | `src/numeric_reasoning.py`, `tests/test_numeric_reasoning.py`, `tests/test_numeric_reasoning_spec.py` | done (180 tests), parser 1.1.0 |
| 2 | Quantity alignment + audit verdicts | `align()` in `src/numeric_reasoning.py`, `member5/src/m5_audit_verdicts.py` → `member5/results/member5_verdicts.csv` | done; waiting for Member 3's gold labels |
| 3 | Numerical features (R-A top-3) | `member5/src/m5_features.py` | next |
| 4 | Kill-or-keep test (train_fit → train_holdout) | `member5/src/m5_numeric_only.py` | |
| 5 | Fusion F0–F5 (Dev-A fit, Dev-B once) | `member5/src/train_fusion.py` | needs Member 4 dev logits |
| 6 | Perturbation test | `member5/src/m5_perturbation.py` | |

`src/numeric.py` is not used or modified, because the v2l4 retrieval outputs depend on it.

## How to run (repo root)
```bash
python -m pytest tests -q                       # parser + alignment tests (regression + convention-based spec)
python member5/src/m5_audit_verdicts.py         # -> member5/results/member5_verdicts.csv
python member5/src/m5_rule_stability.py         # -> member5/results/rule_stability.csv (no labels, no dev_b)
# once Member 3 has the labelled audit file:
python member3/src/m3_alignment_audit.py score --audit <labelled numeric_alignment_audit.csv> \
    --system member5/results/member5_verdicts.csv --key member3/results/audit_key.csv \
    --out member5/results/numeric_alignment_audit_scores.json
```

## Parser (`parse_quantities(text, is_snippet=False)`)
Each `Quantity` carries:
- the value as a `Decimal`, or an interval (`low`, `high`)
- `unit`: count / percent / pp / currency / year / ratio / multiplier
- currency code, measure unit and scale
- comparator (eq / gt / ge / lt / le / approx / range) and an approximation flag
- change direction (up / down)
- context and head words
- time period, negation and debunk cues
- the original span with offsets

Handled cases:
- **Number formats:** Indian grouping (`1,44,000`) and space thousands (`5 000`); lakh and crore, including `2 lakh crore`.
- **Word numbers:** `one and a half million`, `a dozen`.
- **Units:** `%` vs percentage points vs basis points; currency prefixes and words (`$`, `£`, `₹`, `Rs.`, `N6.8m`, `rupees`).
- **Shapes:** ranges (`60-70%`, `between 5 and 10`, `three to eight percentage points`); ratios (`1 in 7`, `two-thirds of`); multipliers (`10 times`, `doubled`).
- **Comparators:** `more than`, `at least`, `up to`, `nearly`, `500+`.
- **Years:** single years, fiscal years (`2017-18`), decades (`1980s`).

Not quantities:
- scrape-date prefixes on corpus snippets (see `extract_snippet_date`, 10+ languages) and dates inside text (only their year is kept)
- times, ordinals, `covid-19`, `g20`, `5g`, `9/11`, `24/7`
- standalone "one", and vague plurals ("thousands of")

Other rules:
- A bare `m`, `b` or `cr` counts as a scale only next to a currency.
- Matching ignores case: 97% of test claims are lowercase, while dev/train claims are cased.

## Alignment (`align(claim_q, passage_q)`)
- **MATCH:** same unit family (percent and ratio are compared on one scale), compatible currency and measure, same change status, at least 1 shared stemmed content word, and the value within tolerance. Tolerance is 0.5% for exact numbers, 2% for round numbers, 10% for approximate ones, and never less than the stated precision. Bounds and ranges are compared as intervals.
- **CONFLICT:** all of the MATCH conditions except the value, plus:
  - at least 2 shared context words (one for the property, one for the entity)
  - the measured noun in the same position in both: the words after the numbers overlap, or the words before them do. For counts, the noun after the number decides when both have one ("900 lighthouses" vs "9,000 harbours" is UNKNOWN)
  - aligned time periods: if only one side has a year, or one side uses "last year" / "ago", the verdict is UNKNOWN
  - a gap larger than tolerance + 15% of the larger value
  - a ratio of at most 20× (a 10× perturbation still counts)
- **Years and labels** (`Flight 370`, `Section 230`, `No. 5`) can MATCH but never CONFLICT, because they are nominal values, not amounts. Year-gap features handle time.
- **Passage level (`claim_quantity_verdicts`):**
  - A MATCH anywhere in the passage overrides conflicts.
  - A compatible or gray-zone figure for the same property suppresses a conflict.

Constants (`TOL_*`, `CONFLICT_MARGIN`, `MAX_CONFLICT_RATIO`, `YEAR_MAX`) are set at module level. They are round a-priori values, not fitted to any split.

## Where each rule comes from (parser 1.1.0)
Version 1.1.0 replaced the rules that had been patched from specific train sentences with rules derived from general conventions:

| Rule | Basis | 1.0.0 → 1.1.0 |
|---|---|---|
| Number formats, lakh/crore, scale words | CLDR en-US / en-IN grouping, English number words | unchanged |
| Currencies | ISO 4217 symbols and codes | unchanged |
| Measure units | SI plus common imperial units; never converted | unchanged |
| Year vs count for a bare 4-digit number | News style guides (AP, Chicago): counts ≥1,000 carry a separator, years don't. So it's a year unless quantified (`over 2000`), followed by a unit (`2000 km`), or followed by an irregular plural person noun (`2000 people`) | replaced a 100-word list of train nouns (`mosques`, `temples`, …) that also misread `In 2020, police arrested…` as a count |
| Label numbers | The closed class of English nouns that take a numeric label (legal, sequence, place/transport, publication), plus `No.` / `#`. Labels are nominal, so they never conflict | brand names (`iphone`, `galaxy`, `windows`), `covid`, `war` and a bare `no` (which is negation) removed |
| Same measured quantity | Quantity representation (value, unit, change, measured noun, time), e.g. Roy, Vieira & Roth 2015. The measured noun follows a numeral (`39 states`) or precedes a rate (`unemployment rate of 5%`) | replaced "right-hand head words must overlap" with a same-position rule |
| Tolerances | Rounding semantics (half a unit of the last stated digit) plus fixed hedge/round-number bands | unchanged |
| Boilerplate words ignored in context | Fact-check genre words (`video`, `claim`, `viral`, …) and generic nouns | unchanged |

**Checks that the rules generalise:**
- `tests/test_numeric_reasoning_spec.py` holds 64 tests written only from these conventions, on invented sentences (lighthouses, canals, bicycles). None of them comes from a dataset. Writing them exposed the label and count-noun gaps fixed in 1.1.0. `tests/test_numeric_reasoning.py` keeps the 116 regression cases.
- `member5/src/m5_rule_stability.py` compares rule firing rates on train_fit, train_holdout and dev_a, without reading labels and leaving dev_b out:
  - Claim-side rates (claims with a quantity, unit mix) differ by ≤3 points across subsets, and train_fit vs train_holdout by ≤3.
  - The MATCH rate drops from about 30% on train to 18% on dev_a. That comes from the evidence, not the rules: the claim's literal number appears in the top-3 passages for 80% of train claims vs 70% of dev_a claims, and word overlap is 64% vs 54%.
- `member5/results/blind_precision_sample_dev_a.csv` holds 60 random dev_a MATCH/CONFLICT decisions (seed 2026) for blind labelling by someone other than the rule author. It is for reporting precision only, not for further tuning.
- Effect of 1.0.0 → 1.1.0: 213 of about 32,500 claim–passage verdicts changed on train_fit and 53 of about 7,500 on dev_a. CONFLICT went from 732 to 648 (train_fit) and from 205 to 183 (dev_a). The audit verdict counts are unchanged.

## Canonical numeric tokens for Member 2 (R2)
`canonical_numeric_tokens(text, is_snippet=False)` maps numbers to typed tokens. `.` becomes `p` and `-` becomes `neg`, so `\w\w+` tokenisers keep each token whole:

| Text | Tokens |
|---|---|
| `40,000`, `1,00,000` | `num_40000`, `num_100000` |
| `5%`, `3.5 percent` | `pct_5`, `pct_3p5` |
| `2 percentage points` | `pp_2` |
| `$1.2bn` | `cur_dollar_1200000000` (`₹2 lakh crore` → `cur_inr_2000000000000`) |
| `in 2019`, `2017-18` | `year_2019`, `year_2017 year_2018` |
| `1 in 5` | `ratio_0p2` |
| `10 times` | `mult_10` |

Ranges give one token per endpoint. Snippet date prefixes, times and identifiers give no token.

## Audit run (parser 1.1.0, default settings)
- The verdicts are 10 MATCH, 1 CONFLICT and 89 UNKNOWN, with 0 offset mismatches.
- **50 of the 100 sampled pairs involve a span the parser rejects as a non-quantity.** These are mostly numbers inside the passage's scrape-date prefix (`jan 19, 2017`, `2021-08-17`), plus `covid-19` and ordinals.
- Those pairs are scored UNKNOWN. They test the sampler's crude regex rather than the alignment, so a re-sample (or supplement) of pairs where both sides are real quantities would make the audit more informative.
- Parser rules were only inspected on Dev-A audit pairs and on train. Dev-B pairs were not inspected.

## Post-freeze investigation (fusion v2)
See README Section 3.3b. Short version:
- Evidence-aware numerical fusion (interactions, gating, alignment quality, feature selection), calibration (mean
  probabilities vs mean logits) and seed stacking were selected on train_holdout and confirmed on Dev-A OOF. None beat
  F3, so **F3 stays frozen**. Dev-B and test were not touched.
- Alignment-aware reranking of RA's top-5 did not add SUPPORTS/REFUTES passages to the top-3 on the judged pool.
- Error analysis: claim style (a leading "says" or quotes; 49 % of dev claims vs 27 % of test claims) is the main
  cause of the dev-to-test drop. F3's Conflicting F1 is 0.21 on plain claims vs 0.51 on styled ones.
