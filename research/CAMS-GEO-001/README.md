# CAMS-GEO-001 — Inter-Metasystem Stress Transmission

**Neural Nations Research Programme · 21 December 2026 · Exploratory pilot and draft protocol v0.1**

When a major supplier struggles to keep goods moving, does its customer feel the strain? The USA, China, Russia and Iran often showed changes in Flow Stress in the same year. **Knowing the trade links did little to establish who passed pressure to whom.** Across 56 historical forecasts, adding those links raised pooled error by 2.23%. Only Russia improved.

This pilot extends [Geopolitics as Group Adaptation](../../geopolitics-as-group-adaptation.html), [When the Horizons Meet](../CAMS-FC-001/When_the_Horizons_Meet_v0.1.md) and the [CAMS6 forecasting test](../CAMS6/README.md). It asks whether a relationship between societies adds information once we know how each is doing at home. The [proposed replication](PROTOCOL.md) remains open for review. The pilot used previously inspected histories.

## Who trades with whom?

In 2020 China supplied 19.01% of reported US goods imports, 23.70% of Russia’s and 25.36% of Iran’s. In the other direction, the USA supplied 6.59% of China’s imports. Each share uses the importing society’s own denominator. [World Bank WITS tables, including the source URL for every row](inputs/wits.csv).

The pilot uses five import snapshots from 2000 to 2020. For each importer we ask how much its major suppliers’ Flow Stress changed relative to the other foreign societies in the panel. We then account for the importer’s recent Flow Stress, persistent differences across importers and changes common to each year. Higher Stress means greater strain.

| Timing of the supplier’s change | Adjusted correlation with importer’s change, 2002–2025 | Assignments matching or exceeding it when we reassign suppliers | Assignments matching or exceeding it when we reassign importers |
|---|---:|---:|---:|
| One year earlier | +0.138 | 252 of 1,296 (19.4%) | 864 of 1,296 (66.7%) |
| Same year | +0.336 | 32 of 1,296 (2.5%) | 1,116 of 1,296 (86.1%) |

![The same-year correlation of 0.336 is high when suppliers are reassigned but below the median when importers are reassigned. The one-year association of 0.138 is unexceptional under both comparisons.](results/rewiring.svg)

**Why the two checks disagree.** Reassigning suppliers changes which society has the largest influence on the calculation. Reassigning importers preserves every supplier’s total weight each year and tests how much its particular customer list matters. Many alternative customer lists fit equally well or better. The second check was added after inspecting the first. The percentages describe alternative assignments, including repeats and ties. They carry no formal significance claim.

China accounts for 76.4% of the [weight captured here](results/coverage.csv). Setting its direct supplier weights to zero takes the same-year correlation from +0.336 to −0.039. Using suppliers’ absolute changes without subtracting the foreign average also changes the sign, to −0.126. **The result depends on which supplier dominates and on how we define the comparison.** A general China-related pattern, a common shock with uneven effects and a shared scoring convention remain plausible explanations.

## Does one society’s relief come at another’s expense?

In the same year, the importer’s Flow Stress also fell in **32 of 46** cases where a listed supplier’s Stress fell. It rose in **7** and was unchanged in **7**. A year later the picture differed.

| When supplier Stress fell | Importer also fell | Unchanged | Importer rose |
|---|---:|---:|---:|
| Listed supplier, same year | 32 | 7 | 7 |
| Other foreign supplier, same year | 40 | 14 | 17 |
| Listed supplier, following year | 16 | 11 | 21 |
| Other foreign supplier, following year | 31 | 16 | 31 |

The apparent reversal warrants caution. The following-year rise rate was 43.8% for listed suppliers and 39.7% for the others. These [pair-year counts](results/signs.csv) reuse countries and shocks. A rebound after a common disruption could give the same pattern. Establishing externalisation requires evidence of a burden being shifted. Claiming cooperation requires evidence of a joint action.

## Could we have seen it coming?

Each year from 2012 to 2025, we fitted two models using only earlier target years. Both knew the importer’s recent history and the average change abroad. The second also knew the pattern of import links. The scores themselves were reconstructed retrospectively.

| Importer | Baseline error | With links | Change in error |
|---|---:|---:|---:|
| USA | 1.040 | 1.112 | +6.88% |
| China | 0.822 | 0.886 | +7.80% |
| Russia | 1.380 | 1.335 | −3.26% |
| Iran | 0.955 | 0.989 | +3.51% |
| **Pooled** | **1.069** | **1.093** | **+2.23%** |

Error is root mean squared error in Flow Stress points. Lower is better. The [results file](results/forecast_summary.csv) reports the opposite sign as forecast gain. The mean of four country-level changes was +3.73%. This small experiment provides little support for a general one-year warning. Faster transmission remains possible.

## What the evidence covers

- The [annual panel](inputs/stress.csv) covers all eight functions from 1800 to 2026. The historical analysis ends in 2025. [Pairwise results](results/pairs.csv) cover all twelve directions. We apply the modern trade network only to modern years.
- All CAMS scores come from repeated passes of one model family. They share historical information. Scores describe institutional function and cannot establish intent, living standards or physical flows.
- The [annual Iran run 2](https://github.com/KaliBond/wintermute/pull/168) is the main series. [Alternative annual and quarterly scores](METHODS.md#iran-and-the-scoring-break) test sensitivity. No quarterly series was spliced into the main panel.
- A supplier outside the published top five receives zero direct weight. Iran never enters the other three importers’ lists in these snapshots. The pilot cannot answer how Iranian export disruption reaches them. That question needs commodity and route data.
- The [US modularity analysis](../../usa-elite-modularity.html) concerns relationships within a society. We used independently reported imports for links across societies. No JUNO operator or classification changed.

## Reproduce the pilot

From this directory, with Python 3.10+ and NumPy installed, run the following commands. The first two work offline.

```sh
python3 pilot.py
python3 -m unittest -v
python3 prepare.py --fetch
```

The optional third command verifies the three CAMS extracts against 13 pinned GitHub files. [Methods and data guide](METHODS.md) explains offline verification, assumptions and robustness checks. The [draft protocol](PROTOCOL.md) defines a separate test with fresh scores and broader coverage. No registration, acceptance or replication is claimed.
