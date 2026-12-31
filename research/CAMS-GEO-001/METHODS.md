# How the four-society pilot was run

**CAMS-GEO-001 · Exploratory analysis · 21 December 2026**

## Source audit

[Source manifest](inputs/sources.csv) records the commit, path and Git blob identity of all 13 CAMS files. The annual USA, China and Russia ensembles and the main annual Iran run 2 match the supplied files byte for byte. The US envelope comes from Wintermute. The parsed Chinese and Russian envelope records match the supplied records even though the files differ in appended notes. The original quarterly Iranian ensemble and envelope match the first commit of PR #172.

The [December CAMNATIONSM5N series](../../camnations-family/camnationsm5n_claude_2026-12/README.md) use five Claude Opus 5.5 passes per run. All main-panel node-years through 2025 have five effective passes. The histories follow the polities defined in each run, including changes of government, territorial coverage and successor states. Country labels over 226 years do not imply constant borders or institutions. The four cases were selected in advance of this calculation for geopolitical interest. The histories and their recent crises were already familiar.

The primary outcome is Stress (S), recorded directly on a 0–10 scale. A rise means more strain. We take one annual observation for every node and society, giving 7,232 scores through 2025. We keep 2026 for the version audit only. The ensemble passes share a model and sources. Neither pass counts nor resampling of years capture systematic scorer bias. We use the supplied Node Value only to audit versions, consistent with [JUNO v1.2-Final](../../juno/JUNO_v1.2-Final_Formalism.md). A JUNO bond concerns functions within a society and supplies no country-to-country edge.

## Historical comparisons

[Pairs](results/pairs.csv) uses Pearson correlations between annual changes in the same function across societies. For a record from 1800 to 2025 there are 225 same-year differences and 224 one-year pairs. For 2000–2025 the counts are 25 and 24. The lag compares source change ending in year t with recipient change ending in t+1. Same-year entries repeat symmetrically. The six undirected pairs and twelve directed pairs share observations.

The measure labelled Mean averages S over all eight nodes before differencing. For the relative columns, subtract the mean change of the other seven functions within the same society from each function’s change. This removes a uniform domestic change. The mean itself has no relative counterpart. These are descriptive comparisons across both full windows. No historical trade weights, break dates or historical claims were inferred from their extremes.

## Import exposure

[World Bank WITS](inputs/wits.csv) provides the five largest reported import partners and their shares of total goods imports, transcribed from 20 linked trade summaries on 21 December 2026. The table retains all ranks, including non-panel partners and self entries. We map United States to USA and Russian Federation to Russia. We exclude self entries without promoting the sixth partner.

For each origin t from 2001 to 2024 take the latest five-year snapshot strictly earlier than t, using 2000, 2005, 2010, 2015 and 2020. The last snapshot supplies four origins. We have no release-vintage archive, so this is a historical timing convention. The weights represent reported nominal goods shares. They omit smaller partners, indirect supply, transit routes, services, informal exchange and unreported activity.

For importer j and supplier i, w(j,i) is the reported percentage divided by 10 when i is another panel member in the top five. Set other weights to zero. This is a selection rule, never a claim of zero trade. We retain the original denominator. Across 96 importer-years, 105 of the 288 directed foreign pair-years have positive direct weights. [Coverage](results/coverage.csv) sums these weights over origins and recipients and divides by their total. This gives a share of the model’s weight, with no adjustment for countries’ total import values.

Let F be Flow Stress, d the change in F and m the mean change across the three foreign societies for each importer. The exposure contrast X is

```text
d(i,t) = F(i,t) − F(i,t−1)
m(j,t) = sum over i ≠ j of d(i,t) / 3
X(j,t) = sum over i ≠ j of w(j,i) × [d(i,t) − m(j,t)]
```

A uniform international change gives zero contrast. Unlisted suppliers still enter the foreign mean. The contrast is relative and can be positive when the listed supplier is unchanged. For example, in 2001 the changes in the USA, Russia and Iran were +1.0, −0.6 and −0.2. The US share in China’s 2000 table was 9.94%. Therefore X for China was 0.994 × (1.0 − 0.2/3) = 0.927733. [Modern panel](results/modern_panel.csv) gives the full audit trail, with shares in percentage points.

## Timing and estimation

We fit ordinary least squares to 96 observations, with a separate intercept for each recipient and each target year, using the balanced panel transformation that subtracts country and year means and adds back the grand mean.

```text
d(j,t+1) = country(j) + year(t+1) + b F(j,t) + c d(j,t) + β X(j,t) + error
```

The own history terms allow for persistence and reversion. Year effects absorb an additive shock shared equally across societies. Shocks that affect them differently, reverse causation, common historical knowledge and changes in trade relations can still generate associations. Partial r correlates the residuals of the outcome and X after removing both sets of effects and the two history terms. The slope β has units of Stress points per unit of X. These estimates are conditional descriptions.

[Timing and sensitivity](results/sensitivity.csv) includes two retrospective checks. For the same-year fit substitute foreign changes ending at t+1. For the reverse fit use t+2. Keep the trade vintage, outcome and domestic controls fixed. On the common 2002–2024 targets the three partial correlations are +0.120, +0.397 and −0.143. The two fits available through 2025 use one extra target year. No forecast uses future supplier scores.

Other checks remove every row whose inputs or outcome touch 2020, split the 24 targets in half, drop one importer’s outcomes at a time, set one supplier’s direct weights to zero or replace positive weights by one. Dropping an importer retains it in foreign calculations. Removing a supplier’s weight retains its contribution to m. The relative fit replaces F throughout with Flow Stress minus the mean Stress of the other seven nodes. The uncentred fit drops m from X. Its different result is important because the three-country reference group changes with the importer.

[Channels](results/channels.csv) uses the same supplier Flow signal and repeats the fit for each recipient node, using that node’s own controls. Same-year partial r reaches +0.365 for Craft and +0.336 for Flow. Flow is not uniquely identified. These checks are exploratory and share many inputs.

## Two different comparisons with rearranged trade links

For each timing, enumerate all 6⁴ = 1,296 assignments under each of two rules. A permutation stays the same over all five trade snapshots, the diagonal stays zero and the country score histories stay intact. Recalculate X and partial r every time.

1. **Preserve each importer.** Reassign its three foreign supplier labels. This keeps each importer’s weights and permits the total influence of a large supplier to change.
2. **Preserve each supplier.** Reassign its three foreign importer labels. This keeps each supplier’s weights across the panel and permits total measured exposure by importer to change. We added this check after seeing the first result.

[Rewiring results](results/rewiring.csv) count correlations at least as high as observed and absolute correlations at least as large. The tolerance for ties is 10⁻¹⁰. Identical zero histories produce duplicate assignments. The two rules give 324 and 108 distinct networks respectively, each repeated equally often within its rule. The distributions include the recorded network. The diagram displays their central 95% ranges, medians and the signed comparison. Exchangeability is doubtful, especially with only four countries. These ranks are descriptive and do not establish a probability of transmission.

[Resampling](results/intervals.csv) addresses a separate question. Draw 5,000 circular moving-block samples for each of 2, 4 and 6 years, keeping the four recipients together at every date. Sample starts uniformly with replacement, concatenate and truncate to 24 observations in time. Resample complete model rows, so no changes are calculated across block joins. Refit the slope and take the 2.5th and 97.5th percentiles. Seeds are recorded in the table. The ranges are [−0.020, 0.439], [0.022, 0.361] and [0.037, 0.372]. The lower bound depends on block length. These short-series checks condition on the measured network and scores.

## Joint relief, displacement and forecasting

[Signs](results/signs.csv) tabulates strict decreases, ties and strict increases for each ordered foreign pair, split by listed status. Each timing uses the same 24 target years and the same earlier trade vintages. Same-year supplier changes run from 2002 to 2025, earlier changes from 2001 to 2024. This explains the different denominators. Counts give each pair-year equal weight. Reusing the same importer or supplier across pairs makes them dependent. No action or intent was coded.

The [prediction exercise](results/forecasts.csv) uses a pooled model with country intercepts, F(j,t), d(j,t) and m(j,t). Adding X is the only difference in the second model. The first 40 training rows cover outcomes in 2002–2011. Refit on all earlier outcomes before every forecast from 2012 to 2025. Forecasts cannot use target-year effects. [Summary](results/forecast_summary.csv) reports 100 × (1 − RMSE with links / baseline RMSE). The pooled gain uses all 56 squared errors before taking roots. Averaging the four gains equally gives a different quantity. A retrospective exercise with model-scored histories cannot establish real-time forecasting skill.

## Iran and the scoring break

[Annual run 2](https://github.com/KaliBond/wintermute/pull/168) gives all four cases annual coverage on a common calendar. [PR #172](https://github.com/KaliBond/wintermute/pull/172) contains two distinct quarterly versions. The first used overlapping batches. The replacement used five new continuous passes. [Version audit](inputs/iran_versions.csv) records both versions and the provisional 2026 endpoints.

| Run and period | Mean V | Shield V [minimum, maximum] | Flow V [minimum, maximum] |
|---|---:|---:|---:|
| Annual run 2, 2026 | −0.5500 | +0.4 [−2.0, 2.0] | −2.3 [−5.0, −0.5] |
| Batched, 2026 Q4 | −0.8625 | +2.8 [1.0, 3.5] | −4.7 [−6.0, −4.0] |
| Continuous, 2026 Q4 | −1.1750 | +1.5 [0.0, 3.5] | −4.5 [−6.0, −3.0] |

The 2021 Q3–Q4 change in mean V shrinks from +2.0875 to +0.2125 in the continuous run. The different passes also changed the evidence base. The size of a pure batching effect is unknown. Scorer ranges overlap for annual Shield and Flow. The separation seen in quarterly scores is sensitive to the choice of run and frequency.

The [alternative scores](inputs/iran_sensitivity.csv) enter separate fits. There is no interpolation or averaging of quarters into annual observations. In the 2012–2025 common window, the one-year partial r is +0.183 with annual run 2, +0.133 with annual run 1, +0.161 with batched Q4 and +0.092 with continuous Q4. The Q4 series has only 14 usable annual targets. No series counts as an independent replication.

## Verification

The offline calculations use Python and NumPy. They were checked on Python 3.12 and NumPy 2.3.5. The preparation and figure scripts use the standard library. In this directory, run

```sh
python3 pilot.py
python3 -m unittest -v
```

To check the extracts against GitHub, run `python3 prepare.py --fetch` or supply a directory of the original bytes named as in the first column of the manifest with `python3 prepare.py --source DIR`. Both routes check Git blob identities and complete keys, skipping quoted and unquoted notes by the first parsed CSV field. The WITS data are a separate, source-linked transcription. The code checks table shape, order and weights. It does not download or authenticate those web pages.

To regenerate, add `--write` to the source check, then run `python3 pilot.py --write` and `python3 figure.py`. Check the resulting diff and rerun the tests. None of these commands edits an upstream dataset.
