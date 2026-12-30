# CAMS6 · Methods and evidence

## Study design

The six societies are China, Iraq, Russia, Sweden, Thailand and the USA. Denmark was absent from this submission. The China run extends to 2026 and differs in coverage from the CAMS7 input. The questions were informed by CAMS7 and the studies share records. This is a retrospective follow-up.

The original [blind protocol](protocol/START_HERE.md) and [reveal instructions](protocol/REVEAL.md) were separated during execution. The candidate and society names were hidden in the first stage. Manus returned its predictions before disclosure. The [key](protocol/key.csv) identifies X as Lore and Y as Flow. Only Flow added after Lore determines the primary decision. The historical research prompts in the reveal instructions are separate from this statistical deposit. We have not independently checked the historical source notes.

## From ensemble scores to forecasts

The inputs are derived panels. Node value is V = C + K + 0.5A − S, recomputed from the displayed ensemble means of coherence, capacity, abstraction and stress. G is the mean of the six functions other than X and Y. The panel stores V, observed lower and upper bounds and stress as integers. Divide G fields by 120 and X and Y fields by 20. Leave pass counts unchanged. For G the bounds average marginal endpoints and the count is the smallest of six effective counts. The bounds are descriptive ranges across scores.

The [main panel](protocol/main.csv) begins in 1890. Add 1890 to the target step for a calendar year. Steps 25 and 26 are absent in all packets because Thailand lacked Stewards and Craft in 1915 and Stewards in 1916. No training row bridges this gap. Sweden v2 is primary. The two Thai envelope files had identical parsed contents and were counted once.

For target year u the dependent variable is the change in G from u−1 to u. Each feature uses only information through u−1. The history model B contains an intercept, G at u−1 and annual changes in G ending at u−1 and u−2. BX adds the annual change in Lore ending at u−1. BY adds the corresponding change in Flow to B. BXY includes both. The flat model predicts zero change.

Fit ordinary least squares separately for each society and target year. Refit with every eligible earlier target, starting with 42 training examples for the 1940 forecast. Score 86 target years per society through 2025. The descriptive correlations use 85 matched pairs with first years 1940–2024. The [2026 cases](results/2026_descriptive.csv) are provisional and excluded from the decision.

## Scoring and uncertainty

For each country compute 100 × (1 − RMSE of BXY / RMSE of BX). Take the unweighted mean of those six percentages. The Lore diagnostic substitutes BY for BX. Report the 2.5th and 97.5th percentiles from 10,000 circular moving-block resamples using NumPy default_rng with seed 172026. Draw eight consecutive calendar years per block with wraparound. Concatenate blocks and truncate to the original length. Use identical indices for every country and model in a draw. Recalculate RMSE ratios and average them within each draw. The resampling conditions on fitted errors. It does not propagate uncertainty in source scoring or refit the models.

The alternative block lengths are four and twelve. The half-period and country omission checks use subsets of existing predictions. The [earlier Swedish run](protocol/alternative.csv) replaces Sweden during both fitting and evaluation. The clear-change check sets a candidate change to zero when its adjacent scoring ranges touch or overlap, or when either pass count is below three. The stress-removed check adds S back to V for all predictors and the target. The [earlier panel](protocol/early.csv) starts in 1800 and refits from scratch for 1840–1889. The Swedish period intervals and individual year omissions were added after disclosure and have no role in the decision.

## Reproduction record

The checksums of both Manus archives matched the supplied manifests. The blind archive embedded in the reveal was byte-identical to the original. A separate run from the experiment inputs reproduced the numbers in all four blind output tables and all five decoded tables with zero observed numerical discrepancy. This verifies computation on the same inputs. It is not an independent scoring replication.

| Original archive | SHA-256 |
|---|---|
| CAMS6_1_Manus_Blind.zip | `0814d6835260db39ac33c1510b3d4ad221750002d28136bc6960046181eceeb4` |
| CAMS6_2_Reveal.zip | `078dc6e824928eb8927cf43e4c6f3124d9db23b59d420e5847d32d08f3398758` |
| CAMS6_1_Blind_Locked.zip | `460afd522a549c429accf2843b20efcb62afadcd988376e0ad6dae1232bed6d3` |
| CAMS6_2_Reveal_Results.zip | `7ea8c2fb231f2e0ca0ea8cf1383cefb28a797fc82805b53f26ce58eaa60e1203` |

The [verification script](verify.py) runs the preserved protocol in a temporary directory, normalising line endings there for Windows checkouts. It compares numeric cells with relative and absolute tolerances of 10⁻⁹ to accommodate numerical-library differences. No original ZIPs, access credentials or external services are required. Reproduction starts with the derived three-series panels. The original eight-node ensembles are outside this deposit.

| Evidence | Contents |
|---|---|
| [Predictions](results/predictions.csv) | 516 observed changes, fitted forecasts, training counts and candidate coefficients |
| [Country results](results/country_results.csv) | Five RMSEs, median coefficients and incremental gains by comparison |
| [Tests](results/tests.csv) | 30 rows including one primary decision |
| [Timing](results/timing.csv) | Same-year and both directional correlations for Flow and Lore |
| [Swedish periods](results/Sweden_periods.csv) and [omissions](results/Sweden_omissions.csv) | Two scoring runs, three time spans and 86 individual year omissions per run |
