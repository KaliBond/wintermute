# The Emergent Grammar of History — Phase I
**CAMS-EGH | Research record | 21 December 2026 | Kari Freyr McKern**

Two computational pilots executed; third experiment staged, one preliminary narrator response received, not adjudicated. All results exploratory. No change to canonical CAMS Metric Definitions v2.0.

## Executive assessment
- **CAMS-EGH-DA-001:** The proposed additional adaptive effect of coordinated cognition (node-level ψ = A×C) under negative material margin is **not supported** by this panel after baseline and prior-state controls. There is no robust out-of-society improvement.
- **CAMS-EGH-FO-001:** Independently coded Seshat institutional indicators show overwhelming common movement. No eight-function ontology was recovered from raw measures; the primary scale-adjusted test was blocked by data coverage. A post hoc population-only analysis was weak/unstable. This is an inconclusive test of CAMS's underlying functional architecture, not a demonstration that eight functions do not exist.
- **CAMS-EGH-HR-001:** A six-episode, 24-trajectory matched-control pilot is ready for fresh isolated assessors. One preliminary narrator response has been received; reference-card approval and historical adjudication are not documented.

## 1. Dynamic adaptation under negative material margin
### Input and integrity
Repository: KaliBond/wintermute, `juno/JUNO_Unified_Dataset.csv` at commit `592ab7fed57593771b9b3852fe349b300aa1383c`. SHA-256 `49ee7b173abc58563900f1bcd7bfb590438bb9c119450a27cc48d3c8bcf9ac4c`, matching the previously audited panel. 48 societies, 5,425 society-years, 43,400 node-years, 1750–2026. All society-years have eight nodes, unique keys. Node Value recomputation discrepancy ≤3.56e-15. 16,991 rows have K−S<0 before requiring consecutive observations. No interpolation across missing years.

Primary outcome: 3-year change in material margin, ΔM with M=K−S. Because C and A do not appear algebraically in M, this is a stronger recovery outcome than ΔV, which is secondary. Regressions control the four current dimensions nonlinearly, preceding 1- and 3-year changes, other-node means, calendar year and node. Compare adjusted additive model with same model plus centred product (C−5)(A−5)/25. Society-balanced ridge fitting and leave-one-society-out evaluation. 2,000 society-cluster bootstrap draws; no causal interpretation. This is regression adjustment, not exact pair-matching. Direct forecast validity is not established because historical input ratings may contain hindsight.

### Main results
| Horizon | Eligible node-years | Societies | Baseline RMSE ΔM | Augmented RMSE | ΔMSE (baseline−augmented) | Cluster-bootstrap 95% interval |
|---|---:|---:|---:|---:|---:|---|
| 1 | 15,522 | 40 | 1.55638 | 1.55863 | −0.00702 | [−0.01623, −0.00018] |
| 3 (primary) | 15,033 | 40 | 2.29038 | 2.29365 | −0.01500 | [−0.03793, +0.00039] |
| 5 | 14,570 | 40 | 2.55320 | 2.55826 | −0.02587 | [−0.06612, −0.00208] |

Primary full-model interaction coefficient −0.576 (95% cluster interval −1.904 to +1.641) on a one-unit change of the centred/scaled product; 19/40 societies improved in prediction, the remainder did not. Incremental performance is practically negligible and directionally negative. Neither prewritten support gate is met. ΔV also worsened across all three horizons. Three-year ΔK and −ΔS decompositions showed no benefit. Negative-margin onset (1,732 observations), non-static prior trajectories (12,372) and weak-ridge sensitivity showed no improvement; strong ridge and linear baseline produced essentially zero gains with intervals spanning zero. Positive-margin comparator did not show incremental benefit.

Post hoc unadjusted diagnostic on the same sample: raw ψ correlates with ΔM at r=0.033, 0.034 and 0.027 over 1, 3 and 5 years, respectively; raw correlations with ΔV are −0.027, −0.025 and −0.031. These are not the same estimand or exact sample as the previously reported 16,247-transition exploratory study, so this is not an exact replication. Overlapping observations and correlated world events may make society-cluster intervals too optimistic. Uniform predictive or causal conclusions are not justified.

**Disposition: negative incremental-prediction result.** Retain ψ as a descriptive construct; do not promote it as an independently demonstrated adaptation mechanism on this evidence. Next steps: as-of ratings, externally measured recovery endpoints, and prespecified tests of lagged cognitive change or function-specific interaction rather than tuning this result.

## 2. Independent functional architecture from Seshat
Source: independent Seshat Social Complexity workbook (December 2017), mirror `datasets/seshat/sc_dataset.12.2017.xlsx` at commit `ba0cdc943c7f938662afb29807c65a37478941bc`. SHA-256 and full source metadata in ontology_input_audit.json. This is an archival dataset, *not* the current Polaris-2026 release. Seshat source contains 28,175 rows, 398 distinct polity identifiers in original workbook and 30 NGAs. After treating polity × NGA as unit, 459 units are eligible for feature tabulation; ambiguous and conflicting observations are excluded, not converted to absence. Codes inferred present/absent included in primary, separately assessed in stricter explicit-only arm. No CAMS label or category used in clustering. Each NGA receives equal total weight before pairwise missingness, so effective weights can differ across variable pairs.

| Analysis | Features | Selected k | Silhouette | Forced k=8 silhouette | Median bootstrap ARI | Valid region bootstraps |
|---|---:|---:|---:|---:|---:|---:|
| Raw, inferred+explicit | 49 | 2 | 0.398 | 0.191 | 0.462 | 175/200 |
| Raw, explicit only | 39 | 2 | 0.518 | 0.219 | 1.000 | 120/200 |
| Adjusted for population, area, urban population | 49 / 39 | — | — | — | — | Coverage gate failed |
| Population-only, post hoc, inferred+explicit | 49 | 9 | 0.263 | 0.234 | 0.349 | 31/200 |
| Population-only, post hoc, explicit only | 39 | — | — | — | — | Coverage gate failed |

The raw 49-feature split was three variables (examination system, merit promotion, non-phonetic writing) versus 46 others. Strict explicit coding split two variables (non-phonetic writing, paper currency) from the other 37. These do not resemble an eight-function architecture. The initial three-scale-control arm was impossible under the frozen minimum 50 pair observations rule: 95 units had all three scale measures; smallest paired samples were 38 and 26 respectively.

The post hoc population adjustment allows some separation, but selected k=9 rather than 8, silhouette is weak, region-bootstrap stability poor and only 31/200 draws satisfy coverage. The strict version was unscorable. The result therefore cannot be taken as evidence of nine natural functions either. Presence/absence of formal institutions is not the same as actual distributed functional activity; labour, informal coordination and performance remain underrepresented. Common factor, source survival, variable selection and differences in levels of development matter. These limitations are scientifically consequential, not excuses to ignore negative findings.

**Disposition: inconclusive independent architecture test.** Partial discovery of formal institution groupings is feasible, but this historical instrument does not recover CAMS's eight functions under the chosen conditions. Next: obtain current Seshat Polaris and fuller longitudinal activity indicators, improve coverage using predeclared uncertainty treatment and compare CAMS with alternative classifications (including unconstrained clustering). Avoid interpreting the exploratory cluster count as a universal number.

Attribution: This research employed data from the Seshat Databank (seshatdatabank.info) under Creative Commons Attribution Non-Commercial (CC By-NC SA) licensing. Turchin et al. (2015), *Seshat: The Global History Databank*; Turchin et al. (2018), *Quantitative historical analysis uncovers a single dimension of complexity that structures global variation in human social organization*, PNAS 115, E144–E151, doi:10.1073/pnas.1708800115. Source: https://seshatdatabank.info/data ; archival mirror https://github.com/datasets/seshat.

## 3. Historiographical recovery — newly prepared blind test
A new experiment is needed because the earlier ZG-001 recognition test did not clearly separate narrative contribution from other recognisable cues across assessors. The final private adjudication reports three executions; same-window F accuracy was 95.8%, 100%, 75%; F−B gains were +70.8, +4.2 and −8.3 percentage points. Only one execution passed the draft incremental gain and retention gates jointly. This does not invalidate the detailed portraits, but does prevent a conclusive universal incremental narrative claim. Source: CAMS-ZG-001_FINAL_PRIVATE_ADJUDICATION.zip, draft_gate_adjudication.csv and accuracy_with_cluster_bootstrap.csv (read, not re-scored).

New design: six source-led historical windows of 21 years, four matched arms each: authentic; fixed node-label derangement; time reversal; bounded surrogate. All 24 files are anonymised, uniformly formatted with relative indices. A multichannel phase surrogate with rank remapping exactly preserves each feature's empirical distribution. Mean correlation-matrix RMSE 0.062, mean lag-1 correlation RMSE 0.083; pointwise RMS difference 1.115 CAMS units. These are approximations, not perfect nulls. The private key and source leads are held separately. All cases have full annual coverage. The pilot tests the correct historical episode and, separately, alignment with distinct factual claims in older and later interpretations; it does not automatically privilege a later or currently dominant account.

The independent source panel must approve the reference episodes and prelock their discriminants before release. Some candidate historiographical distinctions may be unidentifiable from functional series. The narrator and matcher must never receive the private key or full list of contemporaneous and later works with dates. Recognition/suspicion must be recorded; no model has been blinded merely because labels are removed. No adjudicated blind result exists yet.

### 22 December 2026 — first narrator receipt (public, redacted)
A user-supplied response attributed to Grok was received for one anonymous case. It followed the seven requested headings, set out competing structural interpretations and declared no recognition suspicion. An internal numerical source-fidelity check of the six explicit testable claims found all six supported by the anonymous input, subject to qualifications in the archived receipt. The identity/condition key was not opened. Exact narrative, anonymous case code, input and audit details are quarantined off-repository until the remaining narrators and independent historical adjudication are locked. No claim is made about identity recognition, authentic/control condition, historical truth or superiority to a null. Exact model/version, isolation and tool access have not been independently verified. Source-panel locking prior to receipt was not documented: treat the receipt as preliminary rather than confirmatory.

## 4. Validation-register entry (proposed, not yet entered)
| ID | Type | Outcome | Status |
|---|---|---|---|
| CAMS-EGH-DA-001 | Descriptive/predictive modelling pilot | No incremental held-out value of A×C; does not establish real-time forecasts or cause | Completed, negative |
| CAMS-EGH-FO-001 | Independent construct/discovery pilot | Raw one-large-cluster pattern; full scale adjustment blocked, weaker post hoc partition unstable | Completed, inconclusive |
| CAMS-EGH-HR-001 | Blinded retrospective narrative discrimination | 24 inputs generated; first narrator receipt recorded; source-panel approval, remaining narrators and matchers pending | Staged; 1 preliminary narrator receipt, historical adjudication pending |

## 5. Reproducibility
The accompanying public files contain the pre-fit pilot specifications and documented post hoc amendments, exact input hashes, analysis scripts, aggregate and per-society outputs, and clustering membership. The full private archive retains additional outputs and plots. Raw datasets are not redistributed; fetch the fixed commit versions and verify hashes. This public record and protocols must not be forwarded to blind readers; only their individually assigned anonymous CSV and narrator prompt may be supplied. The separate narrator bundle contains no key. Preserve the result if subsequent studies fail. This report is not a peer-reviewed publication.
