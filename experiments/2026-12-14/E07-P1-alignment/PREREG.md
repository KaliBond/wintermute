# CAMS-E07-P1 — Cognition–margin alignment

Draft v0.1, 14 December 2026 (AEDT). Status: proposed, not frozen or executed.

## Question and hypotheses
Does the distribution of cognitive integration relative to metabolic margin add predictive information about subsequent independently coded institutional functioning beyond aggregate state and simpler organisational descriptors? H0: no incremental held-out predictive value. H1: adding alignment reduces held-out error. Lower alignment is expected to associate with greater deterioration; report direction separately.

## Inputs and provenance
- `juno/v3/JUNO_Unified_Dataset_v3_2026-10-19.csv`
- `analysis/organismal_formulation_audit/alignment_by_society_year.csv` (cross-check, not authoritative input)
- `analysis/organismal_formulation_audit/REVIEW.md`
- `juno/vdem_core_v16.csv` (outcome: v2x_rule)

Pin exact commits and hashes before analysis. Prior exploratory result: median alignment +0.74, association with mean node value 0.02. The current test is retrospective; historical outcomes may be represented in LLM training.

## Feature and outcome
For node i, g_i=A_i*C_i and m_i=K_i-S_i. Omega_t=Pearson correlation across the eight paired g_i and m_i. V_i=C_i+K_i+0.5*A_i-S_i. Require exactly one row per canonical node per society-year, finite primitives, A,C>0 and S>=0 under a verified positive-stress convention. Exclude constant g or m vectors (undefined correlation); report counts. Do not impute. Recompute rather than trust supplied derived values. Audit duplicate years, plateaus, convention and data lineage.

Primary outcome: three-year change in V-Dem rule of law, y_t = v2x_rule(t+3)-v2x_rule(t). Current value and trailing three-year change form baseline; require exact dated observations at t-3, t, t+3, with an explicit, reviewed country/territory concordance. Do not map historical entities onto modern countries without valid correspondence. Report join attrition and country coverage. Common complete-case sample for all models; no outcome-dependent exclusions.

## Models
Ordinary least squares with intercept, standardisation learned on training fold only. Leave one society out, refit for each fold; no society identity, no future values as predictors. Constant predictors may be dropped within training fold, with logging. Models:
- M0: current v2x_rule, trailing three-year change.
- M1: M0 + mean V.
- M2: M1 + mean m and mean S.
- M3: M2 + min V and sample SD of V across nodes.
- M4: M3 + Omega.

Primary comparison M4 vs M3; pooled held-out MAE, equal weight per society-year. Also report equal-society-weight MAE and RMSE as sensitivities. Report model rank and alignment coefficient signs. A coefficient consistent with protection is positive for future change in rule of law.

## Nulls and safeguards
- 2,000 society-cluster bootstrap resamples of held-out paired absolute errors; report percentile 95% CI for relative MAE improvement (MAE3-MAE4)/MAE3.
- 1,000 random permutations of g-to-m correspondence, each fixed across all years of a given society to preserve temporal structure; independently draw each society's permutation per replicate. Refit M4 for each replicate with the same folds. One-sided p=(1+null improvements at least observed)/(1+N). This tests pairing rather than merely marginal magnitudes.
- Reverse-time placebo: predict earlier change v2x_rule(t-3)-v2x_rule(t) from the same CAMS predictors and a mirrored baseline using t and t+3; diagnostic only, not a causal test.
- Report plateau prevalence, cohort sensitivity and complete cases. Pre-freeze feasibility gate: at least 20 distinct eligible societies and 200 common observations; otherwise report inconclusive.

## Decision rule
PASS: relative held-out MAE improvement >=5%, bootstrap CI lower bound >0, and permutation p<0.05. PARTIAL: positive improvement but one or more gates missed. FAIL: improvement <=0. INCONCLUSIVE: infeasible sample, invalid data convention or incompatible source mapping. If baseline MAE is zero, the relative test is undefined and inconclusive. All exploratory analyses marked separately.

## Deliverables
Data lineage and exclusion table, recomputed feature table, fold predictions, paired bootstrap and permutation summaries, diagnostic plots, complete code and result report. No claim of general viability, causal mechanism or orthogonality solely from this one external outcome. The thresholds and horizon are proposed choices to be approved before outcome computation.

---

## v1.0 freeze addendum (14 December 2026 AEDT; written before any real outcome was computed)

Kari asked on 14 December 2026 (AEDT) for the pilots to be designed and executed. The draft above stands unchanged; this addendum settles every point it left open. Where the draft offered a proposed choice, that choice is adopted as written. Nothing below was chosen after seeing V-Dem outcomes; code was debugged only against a synthetic random outcome.

1. **Thresholds and horizon** adopted as drafted: 3-year horizon; PASS needs relative MAE improvement ≥ 5%, bootstrap 95% CI lower bound > 0 and permutation p < 0.05.
2. **Node primitives.** C = Coherence, K = Capacity, S = Stress, A = Abstraction (V = C + K + A/2 − S reproduces the file's `Node_Value_v2`). Positive stress is the file's convention (no negative S). Canonical nodes: Helm, Shield, Lore, Stewards, Craft, Hands, Archive, Flow.
3. **Stress convention exclusion.** Society-years whose rows carry the dataset's own `Stress=0 artefact` flag (Denmark) are excluded as not on the positive-stress convention. Other rescore flags (Israel pre-2015, India, Turkey, Thailand) stay in the primary sample; excluding all of them is a supplementary sensitivity.
4. **Concordance.** JUNO society to V-Dem `country_text_id` by identical unit name, with aliases UK→GBR, USA→USA, Turkey→TUR. V-Dem's own unit continuity is accepted (RUS includes the USSR period; DEU includes the Federal Republic 1949–90; UKR exists only from 1990). Palestine is excluded because V-Dem splits it into three units. No historical entity is mapped onto a different modern unit.
5. **Eligibility.** Exact V-Dem `v2x_rule` values at t−3, t and t+3 for the mapped unit; CAMS year t only. Every eligible year is used (overlapping windows); the society-cluster bootstrap and leave-one-society-out folds carry the dependence. Every-third-year is a supplementary sensitivity.
6. **Spread.** SD of V across nodes is the sample SD (ddof = 1). Ω is the Pearson correlation across the eight nodes of g = A·C and m = K − S.
7. **Randomness.** numpy `default_rng(20261214)` (PCG64); the bootstrap draws first, then the permutation replicates, in one stream.
8. **Permutation null.** Each replicate draws one permutation of the eight g values per society, fixed across that society's years, recomputes Ω and refits M4 with the same folds; M3 errors are unchanged.
9. **Reverse-time placebo.** Outcome v2x_rule(t−3) − v2x_rule(t); baseline v2x_rule(t) and v2x_rule(t+3) − v2x_rule(t). Diagnostic only.
10. **Sensitivities (supplementary, not used for the decision).** t before 1946 vs 1946 on; excluding rescore-flagged rows; excluding plateau years (all 32 primitives identical to the previous available year); every third year.
11. **Coefficient sign.** Reported from a full-sample M4 fit on standardised predictors and as the count of folds in which Ω's coefficient is positive.

Frozen code: `analysis.py` in this folder. Input hashes: `MANIFEST.sha256`. Run record: `LEDGER.md`.
