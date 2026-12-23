# CAMS-GCE-002 — Blinded evidence fidelity audit

Both audit runs completed as attempted before the custodian opened the condition key. Audit A returned 286 valid ratings from 291 attempts; audit B 287 from 291. Three ratings (all Kimi cases) exhausted the permitted single retry and remained missing. No ratings were edited or imputed. The investigator explicitly authorised exploratory unblinding with this deviation; the original complete-audit gate was not satisfied.

Both runs used the same GPT model alias (`gpt-6.2-sol`) through separately isolated stateless API requests, with distinct request IDs, no tools, previous-response ID, or operator instructions. Actual backend isolation and model snapshot were not independently audited; shared model family and operator can cause correlated errors, including potential same-family evaluation bias for GPT reader evidence. Treat the two runs as repeatability of blinded ratings, not independent model-family or human validation.

## Audit ratings

| Run | Valid assignments | Supported | Unsupported/unverifiable | Contradicted | Statement ratings |
|---|---:|---:|---:|---:|---:|
| A | 286 | 416 | 15 | 141 | 572 |
| B | 287 | 407 | 14 | 153 | 574 |
| Combined (ratings, not independent statements) | 573 | 823 | 29 | 294 | 1,146 |

| Original reader | Supported ratings | Unsupported ratings | Contradicted ratings | Supported proportion |
|---|---:|---:|---:|---:|
| GPT | 368/384 | 2 | 14 | 95.83% |
| Grok | 262/384 | 26 | 96 | 68.23% |
| Kimi | 193/378 | 1 | 184 | 51.06% |

The combined proportions describe ratings, not independent observations or adjudicated truth. Original reader identity was not supplied to auditors; the custodian joined the blinded ratings using the private mapping only after return. A high ordinal discrimination score can coexist with incorrect cited evidence.

## Inter-auditor agreement

285 assignments had both ratings, comprising 570 matched evidence statements. Raw agreement was 545/570 (95.61%); nominal Cohen's κ = 0.8943. The full cross-tab preserves disagreement rather than adjudicating in favour of the custodian.

| A row / B column | Supported | Unsupported | Contradicted |
|---|---:|---:|---:|
| Supported | 401 | 3 | 11 |
| Unsupported | 0 | 10 | 5 |
| Contradicted | 6 | 0 | 134 |

Agreement by original reader: GPT 190/192 (98.96%, κ 0.8703); Grok 179/192 (93.23%, κ 0.8554); Kimi 176/186 (94.62%, κ 0.8924). All 573 returned counterpoints were rated meaningful; all 285 paired counterpoints agreed. Counterpoint κ is undefined because the ratings have no category variance; this does not demonstrate a sensitive or discriminating counterpoint rubric.

Illustrative anonymised paraphrases of agreed audit decisions (not raw case text):
- Supported: a reported common decline in both displayed measures across all eight channels was verified.
- Unsupported: cited numeric directions and rank relations checked out, but the leap from them to a shared shock and identity persistence was not established by the table.
- Contradicted: although a reported mean change and one rank pattern checked out, other channels moved in mixed directions and a claimed perfect margin-rank correlation was not exact.

## Mechanical integrity

All 582 logged input and raw-output hashes matched their original audit assignments and stored outputs. Each archived provider response text matched the logged raw attempt, all 573 selected JSONs matched the raw response semantically, the two packet and return manifests were verified, and all 582 provider response IDs were distinct. Logged first-attempt order matched each frozen schedule with at most eight concurrent requests; A finished before B started. The B spending pause and authorised continuation record and hashes were verified. The nine mechanically invalid attempts are retained (five A, four B). The audit lock precedes the explicit condition-release record; no missing ratings were silently converted into unsupported evidence.

Evidence fidelity concerns observable claims in a supplied table, not independently observed historical facts. The exact values, original assignment IDs, audit identifiers and private mapping are not published, to protect possible future blind studies.
