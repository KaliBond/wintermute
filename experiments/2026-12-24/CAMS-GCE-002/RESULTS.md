# CAMS-GCE-002 — Exploratory results after locked partial audit

**24 December 2026 AEDT.** This is the output of the original frozen code, run after explicit investigator authorisation for exploratory release with the incomplete-audit deviation. All 288 reader JSONs were available; 573/576 audit rating records were valid and locked. The Kimi panel's shared-session and computation deviations, Grok's attested rather than independently certified runtime, and the auditor runs' shared GPT model family preclude a fully protocol-compliant confirmatory conclusion. No sample, comparator, endpoint or threshold was changed.

## Primary results

| Endpoint | Estimate | Uncertainty and test | Interpretation |
|---|---:|---|---|
| P1: YEAR vs AUTH/FIX, pairwise discrimination | **92.36%** | 95% episode-bootstrap CI 88.19–96.18%; one-sided randomisation p = 0.00001; Holm p = 0.00002 | Frozen numeric gate satisfied; exploratory only |
| Negative control: FIX minus AUTH ordinal difference | −0.0278 | 90% CI −0.1111 to +0.0556, complete 72/72 pairs | Equivalence established within ±0.25 |
| P2: minimum advantage over strongest comparator | **−7.64 percentage points** | Intersection-union p = 1; Holm p = 1 | Not supported; numerical ceiling |

The unit is the episode (24 distinct societies), with two pairwise comparisons per reader averaged across three readers. Ties contribute half credit; the observed data were complete. The raw ordinal contrast YEAR minus mean(AUTH,FIX) was +1.486 scale steps (descriptive only; ordinal scores are not assumed to have interval properties). Fifteen episodes achieved perfect aggregate reader pairwise discrimination; nine fell below the perfect comparators.

The software's internal completion-based `protocol_compromised` flag was false because there were no absent reader panels and no missing/invalid selected reader JSONs. This flag does **not** certify isolation or audit completeness. The numerical P1 support flag is therefore not formal confirmatory support.

### Every frozen comparator

| Comparator | Discrimination | Reader advantage (percentage points) | 95% CI for advantage (pp) |
|---|---:|---:|---:|
| Aggregate only | 50% | +42.36 | +37.85 to +46.53 |
| Mean absolute step | 100% | −7.64 | −12.15 to −3.82 |
| Rank instability | 100% | −7.64 | −12.15 to −3.47 |
| Pairwise geometry | 100% | −7.64 | −11.81 to −3.47 |
| Autocorrelation loss | 100% | −7.64 | −12.15 to −3.47 |
| Prior adjacent RMS | 100% | −7.64 | −11.81 to −3.47 |
| Prior pairwise RMS | 100% | −7.64 | −11.81 to −3.47 |

All six nonaggregate comparators were perfect in all 24 episodes. The reader advantage against each has zero wins, fifteen ties and nine losses; one-sided paired sign-flip p = 1 for every nonaggregate comparator (sign-test p = 1). Against aggregate-only: 24 wins, no ties or losses, sign-flip p = 0.00001 and sign-test p = 5.96×10⁻⁸. The primary randomisation and sign-flip tests use their frozen exchangeability and symmetric-null assumptions, respectively. Intervals are descriptive and not simultaneous.

This demonstrates recovery of **constructed identity disruption beyond annual aggregate information**, not superior detection beyond conventional trajectory arithmetic. Near-perfect reader discrimination cannot defeat a perfect comparator.

### Model-specific and other sensitivities

| Reader or subset | Episodes | Discrimination | Descriptive episode-bootstrap 95% CI |
|---|---:|---:|---|
| GPT | 24 | 95.83% | 90.63–100% |
| Grok | 24 | 100% | 100–100% (degenerate observed bootstrap) |
| Kimi (non-blind) | 24 | 81.25% | 70.83–91.67% |
| GPT + Grok, excluding Kimi | 24 | **97.92%** | 95.31–100% |

The two-reader sensitivity is additional descriptive analysis, not a replacement primary test. Its control difference is −0.0417 (90% CI −0.1667 to +0.0833); its advantage over the strongest baseline remains negative (−2.08 pp). No high recognition-risk episode was reported, so that exclusion leaves all 24. Complete-pair, observed-pair and worst-case missingness results coincide with the original estimate. Excluding three batch-caution episodes leaves 21 and 92.06% discrimination. Source-family strata: December Claude m5n 93.06% (n=6); December intake ensemble 89.88% (n=14); supplemental ensemble 100% (n=4). Source-family numbers are descriptive, not separate hypothesis tests.

Raw ordinal contrast by panel: GPT +1.396; Grok +1.896; Kimi +1.167. Grok rated all YEAR variants as pervasive displacement; Kimi's fixed rank rule also rated 9/24 intact AUTH and FIX variants as pervasive. This explains why ties can reduce Kimi discrimination despite mechanical arithmetic.

## Biography — numeric endpoint directions

| Variant | Correct of 576 | Accuracy | Development common-direction baseline |
|---|---:|---:|---:|
| AUTH | 575 | 99.83% | 33.85% |
| FIX | 574 | 99.65% | 33.85% |
| YEAR | 573 | 99.48% | 33.85% |
| REV | 576 | 100% | 46.35% |
| **All** | **2,298/2,304** | **99.74%** | — |

All 132 eligible, non-flat full-window reversal pairs had both original and reversed directions correct. The exact arithmetic reference is 100% by construction. GPT corrected 765/768, Grok 768/768 and Kimi 765/768; Kimi used code. This is direction extraction from supplied values, not an independent test of historical biography or prose truth.

## B2 — pooled structural personality (secondary)

Thirteen societies had an eligible disjoint earlier gallery window and subsequent query window. Static eight-feature retrieval matched **6/13 (46.15%)** at rank one, versus chance 1/13 (7.69%); mean correct rank 5.08, mean correct-distance margin −1.025, fixed-seed gallery-label permutation p = 0.00017. Chronological-shape retrieval matched **1/13 (7.69%)**; mean rank 7.38, distance margin −4.764. Only the static primary retrieval has the frozen permutation test; the chronological comparison is descriptive, not a significance test of their difference.

This is evidence that pooled distributions can retain cross-window discriminatory information in the same scoring ecosystem. It does not establish an essential societal personality, generalisation to new scoring instruments, or universal historical recognition. Gallery candidate size is small; the eligibility-selected cohort and relative baseline matter. The static features deliberately discard channel identities and time order, so their retrieval cannot be attributed to chronology. This endpoint is mathematically distinct from P1 and P2.

B3 semantics was not conducted: no independently locked cue criteria. B4 surrogate was disabled by the pre-draw feasibility gate (4/6 passed; ≥5 required).

## Evidence fidelity

See [EVIDENCE_AUDIT.md](EVIDENCE_AUDIT.md). The audits rated 823/1,146 statements supported (71.82%), 29 unsupported (2.53%) and 294 contradicted (25.65%). The two runs agreed on 545/570 matched statement ratings (95.61%, κ 0.894), but use the same GPT model in separate stateless contexts, so repeatability is not independent validity. The three missing audit ratings were Kimi; no imputation or further retries. In particular, strong endpoint/disruption scores should not be confused with evidence-statement fidelity.

## Reproducibility and interpretation

[Aggregate results JSON](AGGREGATE_RESULTS.json) retains frozen numeric estimates, tests and sensitivity output; [anonymised episode scores](ANONYMISED_EPISODE_SCORES.csv) give the raw ordinal scores and pairwise comparator credit per episode under neutral sequence labels. [Custody record](CUSTODY.md) records release authority and SHA-256 commitments. The identity-bearing source/key, raw responses, audit linkage and private analysis files are retained separately rather than publishing a blind-corpus answer key. The supplemental two-panel confidence interval and per-panel descriptive results were computed after freeze with independent named bootstrap streams; no additional primary test or gate.

**Conclusion.** The experiment reinforces a distinction between aggregate collective state and constituent continuity, and suggests persistence of pooled structural features across disjoint windows. It does not establish that LLM interpretations outperform arithmetic, nor validate CAMS against independent historical truth. This is an exploratory result under documented execution and audit deviations, not a change to canonical CAMS or a collapse-prediction claim.
