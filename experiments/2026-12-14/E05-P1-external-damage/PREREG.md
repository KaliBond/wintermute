# CAMS-E05-P1 — Where the damage falls (T-M5 WDI pilot)

Draft v0.1, 14 December 2026 (AEDT). Status: proposed, not frozen or executed. Separate from the larger T-M5-A confirmatory study; do not amend the earlier registered tests.

## Question
Does the CAMS stress-excluded damage locus agree with independently measured deterioration across four observable functions? H0: no above-chance agreement. H1: positive agreement beyond marginal-frequency and random-assignment baselines.

## Inputs
- `morphology_test/T-M5_episode_roster.csv` (158 frozen episodes)
- `morphology_test/T-M5_coverage_matrix_WDI.csv`
- `morphology_test/T-M5_coverage_assessment.md`
- `morphology_test/tm_series_analysis.py` and original dataset used by T-M5 (pin exact source via `morphology_test/REPRODUCIBILITY.md` before use).

Retrieve and freeze actual annual WDI observations (not just coverage flags), including their retrieval dates and the country-code crosswalk. The earlier approximate 20 eligible episodes across 16 societies is an upper planning estimate, not a result.

| Function | Indicator | Deterioration direction |
|---|---|---|
| Hands | SL.UEM.TOTL.ZS unemployment rate | increase |
| Flow | NE.TRD.GNFS.ZS trade % GDP | decrease |
| Craft | NV.IND.MANF.ZS manufacturing VA % GDP | decrease |
| Stewards | GC.REV.XGRT.GD.ZS revenue excluding grants % GDP | decrease |

Ratios are imperfect proxies and can be distorted by GDP denominator changes. These four indicators do not exhaust any function.

## Frozen eligibility and prediction
Start with the identified original roster, no unblinding of additional blind sets. Include episodes dated 1960 onwards with all four indicators having at least three non-missing observations in onset-5 through onset-1, positive baseline sample SD, and at least one observation per indicator during onset through end+2. Require a valid country/era mapping and complete CAMS residuals for the four functions. Determine eligibility without reading outcome magnitudes beyond availability/variance checks; report every exclusion. Do not filter by which node was predicted.

Reproduce the T-M3d stress-excluded residual R_i=delta C_i+delta K_i+0.5 delta A_i using the original roster and its trough/baseline convention (verify against original code and note). Predict the minimum R_i restricted to Hands, Flow, Craft, Stewards; retain the original unrestricted eight-node prediction as a separate field. If tied, retain a tie flag and apply fixed alphabetical order. Freeze predictions before computing external damage labels.

## External outcome
For each indicator, subtract its pre-onset mean, divide by its pre-onset sample SD, orient sign so positive means deterioration. Use the maximum oriented z value in onset through end+2 for each indicator. The largest of the four is the external damage locus; fixed alphabetical tie break, ties reported. Record common-shock flag if all four indicators deteriorate by >1 SD; primary includes all eligible episodes, sensitivity excludes flagged episodes (do not select the primary from results). This pilot uses a baseline-level z-score rather than the proposed larger T-M5-A trend adjustment. Sensitivity: use a common observed-year intersection where available.

## Analysis
Primary: Cohen's kappa for four-class CAMS vs WDI loci. Report full confusion matrix, observed accuracy, expected chance agreement, majority-class baseline and per-function recall. Randomisation: 10,000 external-label permutations across eligible episodes, preserving marginal label frequencies; one-sided p=(1+count >= observed)/(1+N). Because repeated societies and small sample can limit exchangeability, also report within-society permutations where possible, numbers of movable labels, and leave-one-society-out sensitivity. Pooled permutation is a pilot diagnostic, not proof of independent replication. Report exact sample, selection skew, ties, missingness and all common-shock results.

## Decision
If n<15 eligible episodes or fewer than two observed classes, feasibility only (INCONCLUSIVE). Otherwise POSITIVE PILOT: kappa>=0.30 and permutation p<0.05; PARTIAL: kappa>0 but gates missed; NEGATIVE: kappa<=0. If kappa undefined, inconclusive. Interpret pooled p with clustering caveat. Do not upgrade the full T-M5 claim from this pilot. Larger T-M5-A should extend coverage with ILOSTAT and UNU-WIDER GRD, then freeze its own sample and tests.

## Deliverables
Frozen roster and restricted predictions, WDI source manifest and retrieval script, coverage/attrition table, outcome labels, confusion matrix, null summaries, sensitivity report and reproducible code. No claims of eight-function validation, causal propagation or independent confirmation of every CAMS dimension.

---

## v1.0 freeze addendum (14 December 2026 AEDT; written before any WDI observation was retrieved)

Kari asked on 14 December 2026 (AEDT) for the pilots to be designed and executed. The draft above stands; this addendum settles what it left open. Code was debugged only on synthetic random WDI values.

1. **Thresholds** adopted as drafted: n ≥ 15 and at least two classes in both the CAMS and the WDI label sets, else INCONCLUSIVE; POSITIVE PILOT needs κ ≥ 0.30 and pooled permutation p < 0.05; PARTIAL κ > 0; NEGATIVE κ ≤ 0.
2. **Predictions are frozen now** (`frozen_predictions.csv`, made by `predictions.py`). They reproduce the roster's unrestricted `damage_locus_R` in 158 of 158 episodes, using `juno/JUNO_Unified_Dataset.csv` (SHA-256 49ee7b17…, the T-M5 source) and the roster's per-node trough years against the onset−2..onset−1 baseline (tm_series_analysis.py v2). Restricted prediction = argmin of R over Craft, Flow, Hands, Stewards, alphabetical tie-break; 30 of 158 restricted predictions are ties and are flagged.
3. **"Dated 1960 onwards"** means onset ≥ 1960.
4. **Country/era mapping** is `crosswalk.csv`. WDI observations before a society's `valid_from` year are ignored, so a Soviet-era Russia or Ukraine episode, pre-1972 Pakistan, pre-1993 Ethiopia, pre-1965 Singapore, pre-1971 UAE and pre-1991 Germany cannot borrow a successor economy's series. No other mapping.
5. **Eligibility** per function: ≥ 3 observations in onset−5..onset−1, baseline sample SD > 0, ≥ 1 observation in onset..end+2. Determined before labels are computed, from availability and baseline variance only.
6. **Labels**: z = (x − baseline mean) / baseline SD (ddof 1), sign-oriented so positive is deterioration (unemployment up; trade, manufacturing and revenue shares down); per function the maximum in onset..end+2; locus = largest of the four, alphabetical tie-break, ties flagged. Common shock = all four > 1 SD.
7. **Nulls**: numpy `default_rng(20261216)`; 10,000 pooled label permutations, then 10,000 within-society permutations, one stream. Within-society p and the number of movable labels are reported.
8. **Sensitivities (not used for the decision)**: common-shock episodes excluded; leave-one-society-out κ range; common observed-year intersection (≥ 3 shared baseline years and ≥ 1 shared window year); the original unrestricted prediction on episodes where it falls in the four functions.
9. **WDI source**: World Bank WDI (source 2), retrieved by `retrieve_wdi.py`, either from the Indicators API or from the WDI bulk CSV; route, URLs or file hash and the WDI update date are logged. Neither route substitutes a non-WDI source.

Frozen: `predictions.py`, `frozen_predictions.csv`, `crosswalk.csv`, `retrieve_wdi.py`, `analysis.py`. Hashes in `MANIFEST.sha256`.
