# Annotation guide (retrieval pilot)

For each row, read the CLAIM and the PASSAGE and fill the `label` column with exactly one of:

| label | meaning |
|---|---|
| SUPPORTS | The passage gives information that makes the claim (incl. its numbers) correct. |
| REFUTES | The passage gives information that makes the claim wrong. A passage that quotes the claim's number but says it is wrong = REFUTES. |
| RELATED | On the same topic / repeats the claim without a verdict, or is relevant but does not decide it. |
| IRRELEVANT | Not about the claim. |

Rules
* Judge the passage on its own. You do not know which system retrieved it, and you must not look up the gold verdict.
* Do not use outside knowledge about whether the claim is really true; use only what the passage says.
* If a passage only partly supports/refutes (e.g. right topic, different year), choose RELATED.
* Leave `notes` for doubts. Do not edit any other column.
