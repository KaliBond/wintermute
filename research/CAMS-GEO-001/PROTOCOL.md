# CAMS-GEO-001 — Proposed replication

**Draft v0.1 · 21 December 2026 · Open for review · No analysis of the proposed sample has been run for this deposit**

## Question

Does a rise in a supplier’s Flow Stress precede a larger rise in Flow Stress among the societies that depend more heavily on its goods? In the [pilot](README.md), customer identities added little once the dominant suppliers kept their weight. The replication therefore asks whether the specific links improve prediction beyond general international conditions.

The development cases are the USA, China, Russia and Iran. We inspected those series, multiple timing choices and alternative network comparisons. The following design was written afterwards. The pilot cannot count as a pass. A dated, approved version with a manifest of inputs, scoring instructions, analysis code and decision rules would constitute the registration. Later changes must be dated and labelled exploratory.

## One primary test

**H1.** Exposure to suppliers’ changes in Flow Stress improves next-year prediction of the importer’s change in Flow Stress. Define an increase as positive. The null allows synchrony, a dominant supplier and importer-specific persistence without any extra predictive value in particular trading relationships.

### Proposed sample

Use separate sets of suppliers and importers. This avoids using any recipient’s outcome history as a supplier series in the same network. Keep the four original cases out of the test. These are proposed countries, selected to include multiple trading regions. They are neither a random sample nor a claim that the trade records are complete.

| Role | Proposed ISO codes |
|---|---|
| Suppliers | BRA, CAN, DEU, FRA, GBR, IND, ITA, JPN, KOR, MEX, NLD, THA |
| Importers | AUS, AUT, CHL, COL, CZE, DNK, ESP, FIN, GRC, HUN, MYS, NOR, NZL, PRT, SWE, ZAF |

Use annual scores from 2000–2025. Origins are 2001–2024 and targets 2002–2025. The initial training years are 2002–2011. Evaluate the 14 targets from 2012 to 2025. This is an independent historical reconstruction. It can test replication on new cases. Real-time performance requires observations scored and sealed as they arrive.

1. **Measure exposure independently.** Download annual goods imports from [UN Comtrade](https://comtrade.un.org/en/bilateral-comparison), reporter j, flow M, commodity TOTAL, each supplier i and world partner 0. Retain importer reports. For each origin t use the bilateral value in t−1 divided by that year’s world import value for j. Use all 12 partners irrespective of rank. Keep the denominator global. Archive the actual extraction date, revision identifiers, country crosswalk, raw-file checksums and treatment of returned zeroes. A missing or suppressed observation stays missing. Do not infer trade through intermediaries.
2. **Check feasibility before scoring.** Require a complete world total greater than zero and all bilateral values for all 24 vintages for each importer. Exclude incomplete importers before scores are opened. Publish the exclusion list, partner coverage and the share represented by the largest supplier. Require at least 12 importers and all 12 suppliers. If this fails, stop the primary test and version a revised design. Do not substitute countries after seeing outcomes.
3. **Separate evidence.** Commission fresh scores under the same CAMS rubric. Keep coders unaware of weights, paired countries, hypotheses and other passes. Supply separate evidence packets by society and observation date. Remove future information and direct references to the numerical exposure table. Record sources used for each score and overlapping reports across packets. Use five passes per society and a minimum of three effective passes per node-year. Freeze prompts, assistants, aggregation and a human audit sample before scoring. Treat the shared knowledge of any language model as a remaining limitation.
4. **Check power before opening scores.** Use the fixed trade matrices and synthetic panels to simulate nulls with common shocks, differential regional exposure and serial correlation. Inject one-year directional signals calibrated to population error reductions of 5%, 10% and 15%. The 5% case measures behaviour at the decision boundary. Report the false-positive rate, power, parameter grid and random seeds. Require at least 80% power at the 10% design effect and at most 5% false positives in each agreed null scenario. If inadequate, record a feasibility result and redesign before opening the score files. The simulation grid and blind scoring packets remain to be agreed.

### Estimand and decision

For origin t, let d be the change in Flow Stress since t−1. Compute the mean change M over the same 12 suppliers for every importer. Calculate coverage H as the sum of the 12 bilateral shares. Exposure X is the sum of each share times that supplier’s change minus M, with the subtraction inside the sum. The common reference is independent of recipient identity.

Fit pooled ordinary least squares with importer intercepts and common slopes. Include the importer’s current Flow Stress, its change d, M, H and M × H in the baseline. The expanded model adds X. Use only earlier targets to train at each origin. Report each importer’s RMSE and the equal-importer mean of 100 × (1 − expanded RMSE / baseline RMSE). No model selection, interpolation or re-estimation of weights using outcomes. Halt and disclose incomplete primary scores, singular fits or zero baseline RMSE.

The proposed decision requires **all** of the following, fixed before opening replication scores.

- Mean reduction in RMSE of at least 5%, improvement in more than half of importers and a positive coefficient on X in the final training fit.
- A positive lower 2.5th percentile of the mean gain across 10,000 circular four-year block resamples of the paired test errors. Draw calendar years jointly for all importers and both forecasts, wrapping around the 14-year evaluation period. Use seed 20261221. Recalculate the gain without refitting. Report two- and six-year blocks separately.
- The observed gain exceeds the 95th percentile under **each** of two 9,999-draw comparison distributions. First permute supplier labels independently within each importer. Then permute importer labels independently within each supplier. Each draw holds its assignment fixed across years, rebuilds H and X, and refits both forecasts. Use seeds 20261222 and 20261223 respectively. Include ties against the claim. These are specificity checks under artificial networks. The simulation audit must assess their behaviour under plausible nulls.

The 5% target is a proposed practical criterion, aligned with [CAMS6](../CAMS6/README.md). It has no standing as a universal CAMS threshold. If any criterion fails, record that the annual directional hypothesis was unsupported under this design. Passing would support incremental prediction. It would still leave causal attribution open.

### Required challenges

Report every challenge alongside H1, including unfavourable results. Keep their status secondary. Refit without centring, with the dominant supplier removed, with each recipient omitted, with the 2020 score and all overlapping changes excluded, and with independent human scores where available. Compare timing on matched years, including same-year changes and the reverse ordering. Document whether any advantage is confined to particular regions or common crises. An exploratory result cannot rescue the primary decision.

## Distinguishing transmission, displacement and cooperation

A second study needs independent evidence of what was transferred. Register its event list, matched controls and coding rules separately before scoring. Avoid assuming a conserved total of Stress across societies.

| Proposition | Independent evidence needed | Pattern that would weaken it |
|---|---|---|
| Transmission | Date and extent of a supplier disruption, measured pre-event dependence and subsequent delivery or price records | Weakly exposed partners respond as strongly, or the recipient changed first |
| Externalisation | Dated policy shifting a specified cost, independent source relief and a burden on exposed recipients relative to matched controls | No source relief, no identifiable transferred cost or equal deterioration among controls |
| Joint relief through cooperation | Dated joint action, implementation evidence and improvement in both parties relative to comparable non-participants | Improvement predates implementation or is equally strong among non-participants |

Use the year before each independently dated action as baseline. Compare the event year and following year with two pre-event changes. Match on prior Stress level, trend, region and commodity dependence without opening follow-up scores. Record anticipation, simultaneous events, contested attribution and lack of comparable controls. Repeated observations of the same shock form one event cluster. Publish null and reversed cases. Overlap with the proposed SE-001 study should be reconciled before separate registration.

## Further channels

These extensions need their own measurements and decisions. Only the Flow pathway enters H1.

| Pair of functions | Independent measure for a future study |
|---|---|
| Flow and Flow | Bilateral goods exposure, shipping, settlement and transit dependence |
| Craft and Craft | Imported intermediate inputs, production delays and substitution |
| Shield and Shield | Dated security commitments and independently coded changes in alert or mobilisation |
| Lore and Lore | Multilingual corpora, attribution and narrative timing coded blind to scores |
| Helm and Helm | Recorded diplomatic commitments, implementation and reversals |
| Stewards and Stewards | Commodity dependence, inventories and input costs |

Hands and Archive remain measured outcomes for distributional strain and institutional memory. For Iran specifically, a separate energy study would need physical crude movements, indirect buyers, inventories, transit dependence and independently dated interruptions. A top-five goods ranking cannot identify that pathway. The essay’s claims about myth and domestic node coupling also remain separate questions.
