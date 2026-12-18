# CAMS-IPE-001 — Functional Asynchrony and American Institutional Pathology

**Protocol v1.0 | 15 December 2026 | Neural Nations research programme**  
**Research lead:** Kari Freyr McKern  
**Status:** proposed freeze; prepared before the new tests, after disclosed historical reconnaissance. Not externally registered or signed.  
**Repository:** https://github.com/KaliBond/wintermute

## 1. Research question and scope

Does structured divergence among specialised functions add information about economic deterioration beyond general system condition and conventional macro-financial indicators? Does an operational–corrective mismatch precede deterioration, or merely describe it after the fact? Can independent documentary evidence distinguish a failure of observation, interpretation, or action?

CAMS is treated as a measurement hypothesis, not a validated causal architecture. A strong result requires evidence beyond retrospective recognition of famous crises. The USA is the development and retrospective evaluation case; generalisation requires a separately frozen external replication. This protocol neither assumes collapse nor predicts a specific contemporary political outcome.

### Prior exposure declaration

The December 2026 exploratory work inspected the four US lineages, historical sentinel years, and the 2006–2010 trajectory. It found Flow K−S declined in all four lineages from 2006 to 2008, but 2008 classification under the sealed ECO–EPI rule differed: MARKER −4.93, Kimi −0.67, CAMNATIONS5 +1.57, CAMS5 Block 1 −1.33. The 1983 gap without a corresponding acute crisis and 2020 common shock were also inspected. The periods 1929–33, 1968–74, 1975–83, 1997–2000, 2004–07, 2008–10, 2015–26 are known illustrative cases, not untouched holdouts. The proposed new outcome-joined model comparisons, full temporal nulls and documentation coding have not been executed in this protocol preparation. Historical cross-validation does not eliminate model-training or analyst hindsight.

## 2. Fixed input manifest

These are Git blob SHA-1 identifiers retrieved from Wintermute on 15 December 2026; verify raw bytes using `git hash-object` before analysis. Paths are relative to the repository. If bytes do not match, retrieve the identified blob rather than silently accepting main. No alternative input may replace a failing file without a versioned amendment.

| File | Git blob SHA-1 |
|---|---|
| `cleaned_datasets/MARKER_USA_1900_2026_ENSEMBLE_MEAN_cleaned.csv` | `7ff6b914ff4f8b07d402a4538bd52b31292f7243` |
| `cleaned_datasets/USA_ENS_2000_2010_kimi.csv` | `9883fb90bed785e7dfba46ef61b56bac5892956e` |
| `cleaned_datasets/USA_ENS_1900_2026_camnations5.csv` | `4032f52751e316f9162172513b722ad296c32e64` |
| `analysis/usa_cams5_block1.csv` | `215a9f1093d614e6c7ffd0e11840813fd0acc2e2` |
| `cleaned_datasets/USA_ENV_2000_2010_kimi.csv` | `c0531eb89cfd8f79c62bb34d94facd67c16f2f7d` |
| `cleaned_datasets/USA_ENV_1900_2026_camnations5.csv` | `956ea4d71bad17ef37f68d3d0a9ba88cbebdc88b` |
| `analysis/usa_cams5_block2.csv` | `cc5fda9a6933de39acc07db0c6c882abcb8136b3` |
| `crisis_typology_rule_v1.md` | `362fcf8c96cb98f469c3c66e35ffa8811825d00f` |
| `cleaned_datasets/README_ensembles_2026-12-11.md` | `e0171901dfef832d507f8be9642b5e8deba952ca` |

MARKER is the primary long series; CAMNATIONS5 is a long-series sensitivity analysis; Kimi and Block 1 are overlap sensitivity series. Four lineages are not four independent societies or replications. Never pool their rows as independent observations. The missing MARKER envelope and CAMNATIONS5 envelope inconsistencies are recorded limitations. ENV marginals are descriptive only; compound-score confidence intervals require raw paired scorer data.

**External inputs:** Jordà–Schularick–Taylor Macrohistory Database, Release 6, https://www.macrohistory.net/database/ (US, annual; use official R6 file and accompanying documentation). Fields: `year`, `iso`, `rgdpmad` (real GDP per capita index/level as documented), `tloans`, `gdp`, `crisisJST`; optional `hpnom`, `cpi` for housing sensitivity. Verify field definitions and country code against the official codebook. Record SHA-256 of downloaded workbook/data and codebook, retrieval date, original URL, and actual coverage before outcome joining. If R6 is unavailable or schema conflicts, mark blocked; do not substitute a new vintage silently. No post-2020 extension is authorised for the primary model. Latest national scores through 2026 are descriptive only. External data are revised historical estimates, not real-time vintages.

## 3. Eligibility, integrity and missingness (G0)

For each lineage and year require exactly one record per Helm, Shield, Lore, Stewards, Craft, Hands, Archive, Flow; finite C/K/S/A in [1,10], stress positive-oriented. Accept documented canonical node aliases only. Reject incomplete, duplicate or invalid society-years; do not repair by inference. Missing year t−3 or any intermediate year invalidates the three-year change. No interpolation, backward fill, extrapolation or cross-lineage substitution. Report counts and exclusions by year, lineage and reason, and compare stored V to both formulas (allow rounding tolerance 0.175 on one-decimal inputs; this is an audit, not a score adjustment). Ignore all supplied Bond Strength values. Check ENV coverage and whether delivered/recomputed V is inside its bounds; do not infer what mismatched envelopes represent. Track runs of identical complete 32-dimensional vectors; for primary regression give each maximal identical-vector run within a training or evaluation split total weight one (1/run length). Normalise weights to sum to the number of observations for fitting. Report unweighted sensitivity. For onset analysis report distinct events, not repeated positive years as independent crises. Store inputs, transformations, software versions, code, seeds and output hashes. If primary valid overlap is fewer than 60 observations or the primary model has fewer than two evaluable time blocks, report not evaluable.

## 4. Locked mathematical specification

For node i and year t, using raw dimensions only:

- Canonical node value `V[i,t] = C + K + 0.5*A - S` (Metric Definitions v2.0).
- Legacy typology score `W[i,t] = C + K - S` (distinct, not a replacement for V).
- ESCH energy `E = K - S`; focus `F = A*C`. Neither is a measured physical energy or information rate.
- Common-mode level `M[t] = mean_i V[i,t]`.
- Three-year change `d[i,t] = V[i,t] - V[i,t-3]`; common change `m[t] = mean_i d[i,t]`.
- Residual `r[i,t] = d[i,t] - m[t]`.
- Primary asynchrony index `J[t] = sqrt(mean_i r[i,t]^2)`.
- Directional mismatch `Q[t] = mean(d[Flow],d[Craft]) - mean(d[Helm],d[Lore],d[Archive])`.

J measures dispersion in functional changes, not dispersion in static node levels: subtracting the cross-sectional common change does not itself change variance. J is invariant to an equal additive change across all eight nodes, but is not a causal adjustment for all common shocks (different node loadings are possible). Q is positive when operational condition improves faster, or deteriorates more slowly, than corrective condition. It is a relative condition proxy, not a direct measurement of financial complexity or information-processing bandwidth. Archive is fixed in the primary corrective grouping; excluding it is a single named sensitivity. No node roles are reassigned after outcomes are examined.

## 5. Primary outcome and statistical design (H1)

**H1:** J adds incremental information about next-year economic deterioration beyond both conventional economic indicators and aggregate CAMS condition.

Outcome: `Y[t] = -100*log(rgdpmad[t+1]/rgdpmad[t])` (positive = economic deterioration; negative = real per-capita growth). This continuous outcome is chosen before new model testing because independent banking-crisis onsets in one nation are sparse. It is not a general crisis or legitimacy indicator.

Predictors at t: `g[t] = 100*log(rgdpmad[t]/rgdpmad[t-1])`; `credit[t] = 100*tloans[t]/gdp[t]`; `credit5[t] = credit[t]-credit[t-5]`. Include only valid positive GDP and real GDP values; credit data must be finite and nonnegative. Complete-case common rows across models. The design is retrospective lagged association, not real-time forecasting; t-year annual inputs are assumed known at year-end for indexing only.

Fixed models (intercept plus ridge regression, alpha=1, intercept unpenalised, training-only feature standardisation with population SD; zero-variance predictors set to zero):

| Model | Predictors |
|---|---|
| B0 | g, credit5 |
| B1 | g, credit5, M, m |
| B2 | g, credit5, M, m, J |
| B3 (secondary) | g, credit5, M, m, Q |
| B4 (secondary) | g, credit5, M, m, J, Q |

Evaluation: expanding chronological training, with first evaluation block 1960–1979, second 1980–1999, third 2000–2019 (predictor years). Use only training rows whose outcome year is strictly before the first predictor year in the test block. Fit anew per block; no hyperparameter tuning or reverse-time training. Require ≥25 distinct training rows and ≥10 valid evaluation rows per block. Score all eligible blocks on common rows and weight identical input runs as in G0. Pool held-out predictions with equal total weight per evaluable block. Compute RMSE, MAE, and per-block RMSE; primary improvement `I = 1 - RMSE(B2)/RMSE(B1)`. Also report B2 vs B0 and all predictions. Sensitivity: alpha 0.1 and 10, unweighted rows, one-year change instead of three, W instead of V; run individually, not combinatorially. Report every sensitivity, never substitute for primary. Optional housing control: add three-year log growth of hpnom/cpi to B0–B4 on a common complete-case sample; no imputation.

Uncertainty: paired circular moving-block bootstrap of held-out prediction errors within each test block, length 5 annual positions, 10,000 draws, seed 20261215; resample equal-length blocks, truncate to original length, retain row weights and renormalise within block; if gaps in complete years, treat contiguous segments separately and report if too short. Report percentile 95% interval of I; sensitivity length 10. This measures conditional evaluation variability, not scorer uncertainty or full model-selection uncertainty.

**H1 pass:** I ≥ 0.05, bootstrap lower bound >0, and B2 improves RMSE over B1 in at least two evaluable blocks; B2 must also beat B0 overall. On long CAMNATIONS5 use same dates/algorithm and its own scores; require I>0 there for cross-lineage support. **H1 fail:** evaluable MARKER I≤0, or B2 fails to beat B0. **Otherwise:** inconclusive; if MARKER passes but CAMNATIONS5 I≤0, label lineage-dependent, not robust. The 5% margin is an a priori pragmatic materiality threshold chosen for this test, not a calibrated CAMS constant.

## 6. Secondary tests (no substitution for H1)

**H2 — functional specificity.** B3 should improve held-out RMSE over B1 by ≥5%, with positive fitted standardised Q coefficient in at least two evaluation fits. Enumerate all 560 disjoint ordered groupings (two operational, three corrective, remaining three unused) of eight nodes; recompute Q and rerun B3 for each with identical rows, preprocessing and splits. Pass if the intended Q ranks in the best 5% (rank 28 or better, ties counted against intended rank) and satisfies the improvement/sign criteria; otherwise no support for this specific grouping. This is a conditional architectural placebo ranking, not a random-sampling p-value. A no-Archive contrast (Flow/Craft vs Helm/Lore) is a named sensitivity, not an opportunity to replace the primary mapping. Report CAMNATIONS5 direction and identical split results; if contradictory, label lineage dependence.

**H3 — banking crisis onset (secondary feasibility test).** Independently use R6 `crisisJST` as defined in the codebook, with start years taken from official crisis chronologies when an indicator spans consecutive years (one onset per episode). Target 1 if an onset occurs in t+1 through t+3; 0 otherwise. Exclude onset years and the next two years as not-at-risk for this analysis; censor final predictor years without complete three-year follow-up. Use B0–B4 predictors and the same chronological scheme with a three-year outcome embargo; logistic regression L2, C=1, training-only standardisation, no class weights. Require ≥3 distinct training onsets, ≥2 distinct evaluation onsets across ≥2 evaluable blocks, and both classes per training block; blocks without an onset remain eligible for proper scoring if training qualifies. If insufficient, report feasibility failure, not null confirmation or evidence against the theory. Primary metric Brier skill relative to B1; report PR-AUC, ROC-AUC and event-level alarm coverage descriptively. Thresholds for H3 support: ≥5% relative Brier reduction over B1 and positive skill over B0; no significance claim for sparse events. Do not count three positive years for a single crisis as three independent events.

**H4 — crisis morphology.** Reproduce the sealed rule using W (not V): `G = mean(W[Hands,Stewards,Flow]) - mean(W[Helm,Lore])`. Economic if G≤−1; epistemological if G≥+1; otherwise unclassified. Compute on official JST onset years and the following two years separately, on all four lineages wherever present. Independently dated political episodes (1968–74 and 2015–26) and 2020 shock are descriptive examples only, not a new objective political-crisis benchmark. Report all lineage disagreements, including the already-known 2008 disagreement. Report proportions and denominators; no confirmatory pass from reusing the old cases. A gap alone is not a crisis detector.

**H5 — timing and shared-shock alternatives.** Evaluate B2 with one-year and five-year circular temporal shifts of J as placebo diagnostics (wrap within each lineage only; no shift used in primary forecasts); additionally enumerate circular offsets of the complete transformed J series excluding 0 and ±1, fit with original split rules, and compare observed improvement rank. Because circular shifts can bridge eras and mix future values, treat this as a retrospective alignment null, not valid forecasting. Report one-year lead vs lag and contemporaneous associations as descriptive; no causal language. If lagged gain is absent but same-year gain is strong, describe contemporaneous morphology rather than leading behaviour. A full common-factor adjustment (train-only first-PC residuals on changes with out-of-sample projection) is a named robustness check; report separately, not a replacement for J.

**Multiplicity:** H1 is the sole primary statistical decision. H2–H5 are secondary; no omnibus success claim, and no new hypotheses promoted on the basis of these results.

## 7. Documentary mechanism arm (H6)

The quantitative scores cannot establish whether the system's risk was unknown, unintegrated, or known but unacted upon. A separate structured audit will examine dated US financial regulation and monetary-policy material from 2000–2007, with the 2008–2010 response as a separate follow-up.

Fixed source frame: all published FOMC meeting transcripts dated 2000–2007, Federal Reserve Board annual reports for those years, plus the Financial Crisis Inquiry Commission report and dissents as discovery aids for contemporaneous records. Sources: https://www.federalreserve.gov/monetarypolicy/fomc_historical.htm ; https://www.federalreserve.gov/publications/annual-report.htm ; https://www.govinfo.gov/app/details/GPO-FCIC . Capture document date, release date, original issuer, page/paragraph, URL, and whether evidence was available to the relevant decision-maker at that date. Later investigations can locate documents but do not constitute prior knowledge. Search case-insensitively for `subprime`, `mortgage`, `securitiz`, `securitis`, `leverage`, `liquidity`, `counterparty`, `systemic risk`, `housing`, `credit risk`; screen all matches, record exclusions, consolidate duplicate warnings while preserving distinct recipients and decision dates. Include contrary evidence and instances of effective response, not only ignored warnings. The frame does not represent all regulators or private financial institutions; absence is not proof of ignorance.

Unit: warning–recipient–decision episode. Code issue, dated signal, evidence strength, recipient, evidence of receipt, acknowledged interpretation, legal authority, feasible response, decision/action date, stated reason, contradictory evidence, outcome known only at a later date. Two independent coders blinded to CAMS numerical scores and each other's labels (independence recorded); do not claim blinding to widely known historical events. Use `unknown` where evidence is absent. Preserve disagreements, publish both coders and adjudicated labels, report agreement and Cohen's kappa if ≥20 jointly coded episodes with ≥2 categories. Categories:

- OBS: relevant signal genuinely inaccessible or missing, with affirmative evidence of limitation;
- INT: signal available/received but not integrated, underestimated or rejected, with affirmative evidence;
- ACT: signal recognised, response obstructed by authority, incentives, politics or operational constraint;
- RESP: proportionate corrective action documented (effectiveness assessed separately);
- UNC: insufficient or contradictory evidence.

Multiple distinct mechanisms may occur sequentially; assign earliest documented bottleneck as primary and retain secondary labels. Record private incentives, deliberate risk acceptance, capture, exogenous shocks and distributed-knowledge mechanisms as rivals, not automatically as CAMS failures. The mechanism arm supports a particular pathway only with a dated chain signal→recipient→interpretation→decision and independent corroboration from a distinct source; explicitly report counterexamples. No prevalence or causal effect inferred from a selected documentary corpus. If records do not establish the chain, H6 is inconclusive. If adequate knowledge and proportionate timely action are documented, that episode contradicts the claimed correction-failure pathway; retain it. No dDIG or transfer entropy claim until independent evidence identifies actual channels.

## 8. External replication and prospective gate

The US historical analysis is not genuinely blind. A future CAMS-IPE-002 must freeze a cross-national sample and independent event labels before examining outcome-joined results, using JST countries with eligible CAMS series and clear lineage provenance. Freeze metric, horizon and comparator models without retuning; hold out entire countries and chronological blocks. Require an independent scorer or a historically date-bounded source-packet workflow (with leakage limitations documented); genuinely prospective scoring and external outcomes provide the strongest test. No universal threshold or predictive validity claim may be based on this US analysis alone. Political legitimacy outcomes require a separate independently defined measure and protocol, not economic-output proxies. Cross-scale extension to firms or other organisms remains outside this protocol.

## 9. Reporting and amendment rules

Publish G0 audit; coverage/identical-run table; all model predictions and metrics by split and lineage; bootstrap intervals; all 560 partition results; crisis onset counts and feasibility; all known negative cases; documentary coding table with evidence links; software/version and input/output hashes. Separate descriptive, incremental predictive association, and causal mechanism claims. Report PASS / FAIL / INCONCLUSIVE / NOT EVALUABLE for each gate under its stated conditions. Do not suppress negative findings. Any change after freeze requires numbered dated amendment, reason, disclosure of prior outcome exposure, and results under original rules where computable. No experiment execution or repository update is implied by drafting this document.

## 10. Research anchors

- Oatley, T. (2019). Toward a political economy of complex interdependence. DOI: https://doi.org/10.1177/1354066119846553 (abstract and opening material verified in prior review; full text not obtained; no claim that it validates CAMS).
- Haldane & May (2011). Systemic risk in banking ecosystems. https://doi.org/10.1038/nature09659
- Battiston et al. (2016). The price of complexity in financial networks. https://doi.org/10.1073/pnas.1521573113
- MacKenzie (2011). The credit crisis as a problem in the sociology of knowledge. https://doi.org/10.1086/659639
- Acemoglu, Ozdaglar & Tahbaz-Salehi (2015). Systemic risk and stability in financial networks. https://doi.org/10.1257/aer.20130456
- Schularick & Taylor (2012). Credit booms gone bust. https://doi.org/10.1257/aer.102.2.1029
- Galbraith (1974). Organization design: an information processing view. https://doi.org/10.1287/inte.4.3.28
- CAMS informational research note: https://github.com/KaliBond/wintermute/blob/main/papers/CAMS_Informational_Perspective_Research_Note.md
- ESCH US analysis: https://github.com/KaliBond/wintermute/blob/main/analysis/esch_cognitive_personality_usa.md

**Freeze declaration:** draft version prepared 15 December 2026. Research lead approval and durable repository or registry deposit remain outstanding. The accompanying SHA-256 identifies this exact protocol text; it is not a signature or independent timestamp. No new outcome-joined tests have been run in preparing it.
