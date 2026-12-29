# CAMS Lab Note — 2026-12-30

## Functional reconstruction and common movement across 27 societies

**Updated findings, 30 December 2026**

- **A6 retracts the compensation interpretation.** Removing a common component can produce the observed −1/7 band with no transfer of burdens. The German and Australian departures depend on how the comparison is constructed.
- **A8 narrows A7.** In a fixed model, distinguishing the other seven functions helped reconstruct the US decade. The German result was close to zero. [Compare the two tests](#a8-what-the-seven-identities-add).
- **CC-1 failed its registered joint rule** for both hypotheses. The exploratory checks leave that decision unchanged.
- **Correction to the sample.** Türkiye appears in both source panels. The pooled analyses below count it once. The 18-record and ten-record analyses retain their original membership.

The lab note is exploratory except for the registered CC-1 test.

**Dataset** 27 distinct societies of the December 2026 CAMNATIONSM5N design (five Claude passes, yearly 1800–2026): the ten-society bound panel (USA, China, Vietnam, Australia, Russia, Germany, Türkiye, Iran, Egypt, South Africa) plus the eighteen records merged into the corpus on 29 December 2026 (Ethiopia, Libya, Tunisia, Sudan, Guinea, Nigeria, Chad, DRC, Kenya, Morocco, Ghana, Senegal, Greece, the Gambia, Laos, Sri Lanka, Burma; Türkiye shared). Files: `cleaned_datasets/*_ENS_1800_2026_claude_m5n.csv` (Iran: `_r2`) and matching ENV files in KaliBond/wintermute at commit `3cde02029b5b` (retrieved 2026-12-30). The longest complete blocks total 5,942 society-years. Windows: longest contiguous complete block per society (Chad from 1835, DRC from 1872, Burma from 1808, Kenya from 1824); cross-society comparisons on 1976–2026 unless stated.
**Canonical formulas:** V_i = C + K − S + 0.5A. Metric validation: the alignment-breaking README's headline statistic (mean pairwise Pearson correlation of year-to-year ΔV over the 28 node pairs) reproduced on the bound panel — Australia 0.206, Iran 0.680, pooled 0.438 against the README's 0.21, 0.68, 0.44.
**Companion context:** alignment-breaking run of 29 December 2026 (collective co-movement beyond all surrogates in ten societies); AB-002 functional reconstruction (integration skill tracks Gaussian multi-information, Spearman 0.82); framework §5 (PC1 of ΔV ≈ 71.7% shared motion on the unified panel); T-M3 correction (absolute-V locus is chronic weakness, not damage).

## 1. Motivation

Two questions, asked together because the second disciplines the first.

First, the alignment-breaking result says each Paladin's timing against the other seven carries real information: the collective story survives every valid surrogate. But what *is* that story made of? If the eight nodes' changes share one common mode, is there anything underneath it — a second layer of structure — or only noise?

Second, the corpus has just acquired eighteen long records, seventeen of them outside the bound panel. That invites the cliometric question in the instrument's own terms: do CAMS metrics behave as national path dependencies — does a society's nineteenth-century structural fingerprint survive into the twenty-first?

## 2. Methods

**Co-movement statistic.** Per society: mean Pearson correlation over the 28 node pairs of year-to-year ΔV (validated against the README headline, above). Null: circular shift of each node's V series by an independent uniform offset (CS of the alignment run), 500 surrogates, `default_rng(20261230)`.

**Drivers.** Per society: volatility (SD of mean ΔV), crisis frequency (share of years with mean ΔV < −1.0), scorer disagreement (mean ENV V_range over the complete span), and a pre/post-independence split for the sixteen ex-dependencies (Turkiye at 1923; Ethiopia the never-colonised control). Society is the unit; Spearman throughout.

**Residual layer.** Standardise each function’s annual changes, remove PC1 and calculate the mean pairwise correlation of the residuals. The variance ratio divides the variance of their sum by the sum of their variances. Equal residual variances and a zero sum imply a mean correlation of −1/7. Projection itself can impose this constraint. The original independent-noise comparison is retained for tracing the correction in A6.

**Dimension decomposition.** Repeat the calculation for V, the stress-excluded R = C + K + 0.5A, and each of S, C and K separately.

**Path dependence.** Epochs E1 1825–1874, E2 1875–1924, E3 1925–1974, E4 1975–2026 (≥40 complete years required; DRC enters at E2). Per society-epoch: the eight-node mean-V profile, system level V̄, weakest node, and stress-conservation ratio. Tests: (a) profile persistence, within-society adjacent-epoch Spearman against the between-society baseline (every society's earlier epoch against every other's later epoch); (b) level persistence, cross-society Spearman of V̄ between epochs; (c) weakest-node modal share against a label-shuffle null (2,000 draws, `default_rng(42)`); (d) conservation persistence, cross-society Spearman between epochs; (e) convergence, mean pairwise profile correlation within each epoch.

## 3. Results

### 3.1 The alignment headline generalises: 18 of 18

Co-movement in each of the 18 December records sits beyond all 500 circular-shift surrogates (null means ≈ 0.00, null maxima 0.04–0.10; z 21.3–48.6). Full-span values: Senegal 0.293 lowest, Libya 0.735 highest; Burma 0.726, DRC 0.697, Laos 0.670, Greece 0.650. On 1976–2026, Libya reaches 0.822 — the highest in the corpus, above Iran's 0.680. All 17 societies outside the original ten therefore pass this check.

### 3.2 Synchrony rises with volatility

Across the eighteen, co-movement tracks volatility at Spearman ρ = +0.81 (p < 10⁻⁴) and crisis frequency at ρ = +0.57 (p = 0.014). It is flat against scorer disagreement (ρ = +0.23, p = 0.354) and shows no colonial signature: pre/post-independence mean difference +0.005, seven of sixteen higher post-independence; Ethiopia, the never-colonised control, shows the same mid-century rise as the colonised societies. Raw co-movement ranks societies by how loud their history is: the top of the table (Libya, Burma, DRC, Laos, Greece, Iran) is a roll-call of rupture; the bottom (Australia, Germany, USA, Senegal) is quiet.

### 3.3 What removal of the first component does

Across the 27 societies, residual mean correlations of annual changes in V range from −0.143 to −0.105. The independent-noise calculation gave +0.001 ± 0.038. A6 shows why that comparison cannot establish compensation.

The stress residual variance ratio is 0.001 for Iran and Libya and 0.590 for Australia. The ratio depends on the orientation of the component removed.

### 3.4 Dimension decomposition and sensitivity in Germany

Across the 27 societies, mean residual correlations are −0.124 for R, −0.140 for S, −0.114 for C and −0.118 for K. Germany’s Coherence residual is +0.236 after removing PC1. Its two leading components explain almost equal shares of variance. See A6 for the sensitivity to component choice.

### 3.5 National path dependence

**(a) Profile persistence.** Within-society and between-society correlations are respectively +0.708 and +0.399 for E1→E2, +0.603 and +0.426 for E2→E3, and +0.651 and +0.385 for E3→E4. The within-society advantage narrows to 0.036 across E1→E4 (+0.297 versus +0.261).

**(b) Levels persist further than profiles.** Cross-society V̄ rank correlations are +0.802, +0.659 and +0.479 for successive epoch pairs. E1→E4 gives ρ = +0.516 (p = 0.007).

**(c) Weakest function.** The mean modal share is 0.775 against a label-shuffle mean of 0.413 (0 of 2,000 draws at or above the observation). Hands is the sole most frequent weakest function in 21 societies and tied in three more. This describes relative levels. A low level alone cannot establish damage.

**(d) Residual variance ratios.** Correlations for the stress ratio across societies are +0.664 (p = 0.0002), +0.362 (p = 0.0635) and +0.417 (p = 0.0305) for adjacent epochs. E1→E4 gives +0.015 (p = 0.9405). Interpret these as properties of the common component under A6.

**(e) Convergence, then divergence.** Mean profile similarity across distinct societies is 0.419, 0.439, 0.463 and 0.325 in E1 to E4. E1 covers 26 societies (325 pairs). The other epochs each cover 27 (351 pairs). Keeping the E4 start at 1975 and ending in 2025 gives 0.324515. The fall from E3 persists.

## 4. Interpretation

**Common movement and reconstruction.** A large shared shock can make functions move together. A reconstruction test can ask a further question. With the common movement held fixed, how much does each function’s particular change help recover a hidden score? The answer varies across the two records tested in A8.

**Retraction.** The original suggestion that “functions pay for each other” is withdrawn. The residual band cannot diagnose burden transfer or loss of mutual correction. See A6.

**Path dependence.** In the scored records, national profiles carry information across adjacent epochs. The advantage over another society’s profile is much smaller across 150 years. System level retains a stronger association.

**Two follow-ups.** German Coherence and Australian V warrant tests against alternative models of common movement. The same scores contribute to several diagnostics, which limits their independence.

## 5. Limitations

- The main panel uses one scoring family. A7 and A8 use two additional files with different scoring conditions. Wider tests with independently withheld evidence remain necessary.
- The amplitude correlation (3.2) has a mechanical component: larger shocks mechanically raise the common-mode variance share. It describes what the instrument measures; it is not a causal claim.
- Residual correlations and conservation ratios are one fact under an equal-variance heuristic; node variances are not exactly equal, so the −1/7 anchor is approximate.
- The exploratory analyses use 27 distinct societies and multiple comparisons. Several nominal findings would fail a Holm correction.
- E1 evidence is thin for several societies (pre-1830s scoring rests on sparse records); epoch boundaries at 1874/1924/1974 are analytic conveniences, not detected breaks.
- E4 includes provisional 2026. The sensitivity in §3.5(e) changes only the final year.
- The weakest-node table (3.5c) reports absolute-V loci — chronic weakness by the T-M3 convention, not episode damage.

## 6. Reproducibility

Use Python with NumPy, pandas and SciPy. Use the analysis code from this branch and the input files and frozen AB-002 protocol at `3cde02029b5bcff5e4d5d2cba51bb244c9a1abef`. Run scripts in an empty working directory so that generated files stay separate from the source data. For example, from the repository root on a POSIX system run

```sh
scripts="$PWD/analysis/residual_layer_2026-12"
workdir="$(mktemp -d)"
cd "$workdir" || exit 1
python3 "$scripts/check_a8.py"
python3 "$scripts/check_residuals.py"
```

- `panel_paths.py` resolves inputs relative to the checkout for the two checks above and for `run_m6.py`, `crisis_coord_2026-12-30.py`, `transfer.py` and `trap_check.py`. Outputs go to the working directory.
- `residual_layer_2026-12-30.py` and `xfamily_2026-12-30.py` use local files or fetch missing inputs with curl from the pinned revision. The former uses a `data/` subdirectory and the latter uses the working directory directly.
- The core script covers the principal statistics in §§3.1–3.5. The separate addenda use additional analyses. This directory does not include complete drivers for A2–A4.

## 7. Addenda

### Addendum 2026-12-30 (same day): extending the reconstruction approach

Prompted by discussion of *The Missing Paladin* (working paper, 29 December 2026). The addenda record the sequence of tests and corrections.

**A1. The loading-weighted mean leaves an advantage for M3.** In `run_m6.py`, M6 adds the mean of the seven changes weighted by first-component loadings to M1. Each society’s loadings use only changes visible for that block. Under leave-one-society-out evaluation in the bound ten, M3 improves on M1 by 31.6% [20.5, 40.7], M2 by 5.4% and M5 by 6.3%. M6 and M2 both have pooled RMSE of 1.664. The society-level comparison gives −0.17% for M6 versus M2 (two wins in ten, p = 0.64). M6b adds the plain mean to M6 without improving performance. M3 improves on M6 by 5.6% [0.3, 10.0] with eight wins in ten (p = 0.037).

For Archive, pooled MSE falls by 17.7% for M3 versus M5 and by approximately 0.0% for M6 versus M5. The original description of Archive as entirely explained by loadings reversed the result. For Flow the respective gains are 36.5% and 7.0%. For Craft they are −7.8% and 5.8%. The M6 weighting tested here leaves much of the M3 gain unexplained.

**A2. AB-002 on the eighteen December records.** Frozen script, unmodified, on the eighteen December societies, 1976–2026, 900 society-years covering 7,200 hidden function-year values, 50 M5 seeds: M3 beats all four rivals in **18 of 18 societies**, p < 0.001 throughout; M3 vs M2 = 12.1% [8.8, 15.4]; M3 vs M5 = 12.5% [9.0, 16.0]; M2 vs M1 = 31.4%. The ten-society estimate was 5.4% with an interval crossing zero. Craft and Shield gains change sign in this panel (+0.209 and +0.141). Per-society integration runs Senegal 0.305 to Laos 0.798; architecture skill (M3 vs M5) scales with Gaussian multi-information (ρ = 0.606, p = 0.008) — Senegal and Morocco sit at ≈ 0. Note: integration-vs-TC drops from 0.82 (ten societies) to 0.546 here — the published 0.82 was partly small-sample. The crisis-coordination hint repeats without resolving: 13/17 societies higher M3-vs-M5 skill in crisis years, p = 0.093; pooled across the two panels this is now worth one registered test.

**A3. Envelope-width hypothesis — falsified.** The candidate that contested function identity (wide scorer envelope) explains negative name gains fails: Spearman between per-function mean V_range and name gain across the eight functions = +0.238, p = 0.57, sign wrong for Craft (widest-adjacent envelope, most negative gain) and for Stewards (widest envelope, second-highest gain).

**A4. Shock-normalised co-movement — the calm-years ranking.** Splitting each society's years at the median of |mean ΔV|: raw and calm-years co-movement rankings correlate at only ρ = 0.469. Iran ranks first (0.211) under the calm-years measure. Libya falls from first to nineteenth (−0.022). Selection on small mean changes can attenuate correlations mechanically. The ranking describes this particular selection of years.

**A5. CC-1 failed its registered joint rule.** The v1.0 protocol in `CAMS_CRISIS-COORD_Preregistration.md` required both p-values to be at most 0.05. The script `crisis_coord_2026-12-30.py` uses the frozen AB-002 models with leave-one-society-out evaluation and 50 M5 seeds. Of 27 unique societies, 23 had at least three crisis years and ten calm years.

| Crisis minus calm skill | Mean difference | Positive | Sign-flip p | Label-permutation p |
|---|---:|---:|---:|---:|
| H1, M3 versus M5 | +0.057 | 16/23 | 0.078 | 0.018 |
| H2, M3 versus M1 | +0.070 | 18/23 | 0.127 | 0.001 |

Both pass the label-permutation test and neither passes the cross-society sign-flip test. Permuting crisis labels does not hold shock size fixed. The protocol table omitted this combination, but the intersection rule determines the outcome. The Shield result (+0.140, p = 0.053) also fails Holm correction. The range of observed H1 differences, from Kenya −0.42 to Greece +0.38, suggests testing heterogeneity with subgroups specified before a future study.

### A6. Correction to the compensation claim (30 December 2026)

Following an external simulation and a separate replication with seed 99, the original reading of −1/7 as compensation is withdrawn, together with the proposed burden-shift detector. A common shock and independent noise can generate the same band after PC1 removal. In `trap_check.py`, 10,000 panels give a median of −0.1418 and a 5th–95th percentile interval of −0.1428 to −0.1329. That simulation draws generic loadings. It does not estimate the response of each function in a particular society.

The exploratory `check_residuals.py` fits loadings to the observed off-diagonal correlations and simulates independent common shocks and independent innovations. With one factor fitted to Australian V, 5,212 of 10,000 panels reach or exceed −0.10519 using the full-precision threshold. For German Coherence the count is 0 of 10,000 with one factor and 1,117 of 10,000 with two. These are sensitivity checks fitted to the same observations.

In Germany PC1 and PC2 account for 28.29% and 28.11% of Coherence change variance. Removing PC1 alone gives +0.236. Removing PC2 alone gives −0.111. Omitting one annual change at a time and re-estimating PC1 reverses the sign in 12 of 50 cases. The positive residual alone cannot establish mutual reinforcement.

### A7. Cross-family reconstruction

The German Kimi file has a non-canonical stored `Node_Value` in 364 of 376 rows. Absolute drift averages 0.898 points and reaches 2.20. All 88 US rows agree. These analyses recompute V from the components and keep the source files unchanged.

In matched windows, mean pairwise correlations of annual V changes are 0.976 versus 0.251 for Germany and 0.750 versus 0.057 for the US (Kimi versus Claude). The proposed four-and-four split ranks 25th and 26th of 35 in the Kimi records. It did not replicate there. Near-unison in Germany and the short US window limit interpretation. Scorer, protocol and source differences remain confounded.

With the Claude ten as training data, `xfamily_2026-12-30.py` finds **MSE reductions** for M3 relative to separately fitted M2 of 43.2% in Kimi Germany and 30.5% in Kimi USA. The corresponding Claude comparisons are 18.0% and 28.7%. The ten include Claude histories of both countries. The Kimi scores were unseen by the regression. The original attribution of these entire gains to the names is withdrawn.

### A8. What the seven identities add

For each hidden function, `check_a8.py` keeps the M3 coefficients, target history and gap length fixed. It compares the seven observed changes with seven copies of their mean. In a linear model the latter prediction equals the mean prediction over all 5,040 assignments of the inputs. This isolates the value of distinguishing those changes at reconstruction time.

| Training data | Kimi target | Values | Equal-input RMSE | Named RMSE | RMSE reduction |
|---|---|---:|---:|---:|---:|
| A7 ten | Germany 1987–2026 | 320 | 0.6964 | 0.7014 | −0.7% |
| A7 ten | USA 2001–2010 | 80 | 1.2340 | 0.9933 | 19.5% |
| Other eight | Germany 1987–2026 | 320 | 0.7124 | 0.7118 | 0.1% |
| Other eight | USA 2001–2010 | 80 | 1.2110 | 1.0200 | 15.8% |
| Other 25, 1976–1999 | USA 2001–2010 | 80 | 1.3447 | 1.0230 | 23.9% |
| Same fit, 2007–09 omitted from scoring | USA 2001–2010 | 56 | 1.1713 | 1.0355 | 11.6% |

The eight and 25 exclude both target countries. The 1999 cutoff applies to fitting and tuning. The US anchor is 2000. The German anchors are 1986, 1996, 2006 and 2016, with history starting in 1980. The years 2007–09 account for 72.46% of the net reduction in summed squared error in the 25-country fit. Their exclusion was chosen after examining the results.

**Scope.** The US decade provides exploratory evidence that function identity improves reconstruction across these two scoring instruments. The German comparison gives little evidence of an incremental benefit. Each reconstruction uses contemporaneous observations of the other seven functions. The original scorers knew the history. An independent test would withhold relevant evidence from the scorers as well.

### Disjoint transfer and grouping

In `transfer.py`, moving from ten training societies to the other 17 gives an 11.5% reduction in the geometric mean of society RMSEs for M3 relative to M2 (16 of 17 improved, Tunisia the exception). Reverse transfer gives 7.5% (eight of ten improved, Australia and Iran the exceptions).

In `trap_check.py`, Helm, Shield, Lore and Archive versus Stewards, Craft, Hands and Flow ranks first among 35 balanced splits in 19 of 27 societies for 1976–2026. Mean within-group correlation exceeds mean cross-group correlation in all 27. The generic one-factor simulation ranks this split first in 3.2% of 2,000 draws. Its randomly assigned loadings treat functions as exchangeable, so this comparison leaves open how much a society’s particular loadings explain.
