# Annotation guidelines — retrieval evidence judgments (Task 6)

You see a **claim** and one **passage** per row. Fill the `label` column with exactly one of
`SUPPORTS`, `REFUTES`, `RELATED`, `IRRELEVANT` (short forms S / R / REL / IRR are accepted).
Judge **only the passage text against the claim text**. You do not know which system retrieved the passage
or what the claim's gold verdict is — do not try to look either up. Do not use outside knowledge to decide
whether the claim is true; ask only what *this passage* says.

| Label | Use when |
|---|---|
| SUPPORTS | The passage states or clearly implies what the claim asserts, including its key number/entity/time. |
| REFUTES | The passage states or clearly implies the claim is wrong: it gives a different value for the same quantity, a different entity/time, or says the claim is false. |
| RELATED | Same topic/entities, but no verdict: it repeats the claim without confirming or denying it, gives background, or gives a value for a *different* property, unit or period. |
| IRRELEVANT | Different topic, or only a keyword/number overlap with no real connection. |

## Rules for the tricky cases (fixed before annotating)
1. **Passage quotes the claim's number but says it is wrong → REFUTES.** ("Contrary to the claim of 5%, unemployment was 8%.")
2. **Passage repeats the claim without a verdict → RELATED.** (A news item that merely says "X said unemployment is 5%".)
3. **Same number, different property/period/unit → RELATED, not SUPPORTS.** (Claim: unemployment 5%. Passage: inflation 5%; or unemployment 5% in a different year.)
4. **Different number for the same property, unit and period → REFUTES.** If property, unit *or* period differ, use RELATED.
5. **5% vs 5 percentage points** are not the same quantity; do not treat them as matching without a clear statement.
6. **Partial support** (supports one of two conjuncts, the other unaddressed) → RELATED. If the passage contradicts either conjunct → REFUTES.
7. **Approximations/rounding** ("about 5%", 4.9%) are compatible with "5%" → SUPPORTS if the rest matches. Orders-of-magnitude differences are REFUTES.
8. **Dates inside a passage** (e.g. the leading "jun 29, 2019" scrape date) are *not* evidence about the claim — ignore them.
9. **Truncated or unreadable passage** → judge what is readable; if nothing decisive, IRRELEVANT or RELATED. Never guess.
10. When torn between SUPPORTS/REFUTES and RELATED, choose RELATED and say why in `notes`.

## Procedure
* Sheet A (all 40 pilot claims) and sheet B (a deterministic ~25% double-annotation subset) are filled **independently** by two people.
* Do not discuss labels until both are submitted. Add a one-line `notes` entry for anything you were unsure about.
* After both sheets are done run `m3_annotation_agreement.py`: it reports Cohen's kappa (overall and SUPPORTS/REFUTES-vs-rest), lists
  disagreements, and writes `adjudication_sheet.csv`. The two annotators and Member 2 resolve each disagreement together (still blind to
  system and gold); the result goes in `adjudicated.csv`.
* If kappa < 0.6 after the pilot, sharpen these rules (the usual culprits are rules 3 and 6), re-annotate the disagreements, and only then
  expand from 40 to 100+ claims.
