# CAMS6 · Does Flow give a year's warning?

**Reveal stage · Protocol 1.0 · 17 December 2026**

Open after submitting the complete blind record. Compare the preserved hashes.csv with the copy delivered before disclosure. A local hash alone cannot prove the timing of a commitment. Extract these files beside blind.py, leaving the locked directory unchanged. Run `python reveal.py`. Return the decoded directory, the original blind report and a concise illustrated analysis.

## Primary question

In CAMS7, exchange (Flow) frequently fell more than the system average. Interpretation (Lore) often fell less. Those observations were contemporaneous. An unusually variable function can produce precisely that pattern. This follow-up asks whether its recorded change adds information one year in advance.

**Flow is the single primary candidate.** Compare the combined model with the model containing G's history and Lore. G is the average of Helm, Shield, Stewards, Craft, Hands and Archive. Both candidates have been excluded from the target in every year. Decode X and Y from key.csv. The reverse comparison, adding Lore after Flow, is diagnostic. Neither coefficient size nor raw volatility decides the test.

Keep the original three criteria. Require mean incremental RMSE reduction of at least 5%, gains in at least four societies and a positive lower endpoint of the 95% interval. Label the conclusion “supported in this retrospective panel” or “not established”. The numerical criterion is a design choice and is not a universal threshold.

A positive fitted coefficient means a fall in Flow predicts a further loss in G relative to the otherwise identical model inputs. A negative one suggests reversal. If forecast gains come from rebounds, say so. If Flow moves with G contemporaneously but adds no advance information, call it a concurrent indicator in this sample. If G tends to move first, describe the reverse timing. Correlations alone cannot establish any of these causal mechanisms.

## Reveal checks

Report every row of tests.csv and explain differences without selecting a new primary result.

| Check | Purpose |
|---|---|
| Block lengths 4 and 12 | Sensitivity to serial dependence |
| 1940–1982 and 1983–2025 | Stability in two equal spans of the original forecast errors |
| Remove each society in turn | Dependence on any one history. Keep the remaining forecasts unchanged. |
| Sweden v1 | Substitute the original Swedish scoring in both training and evaluation |
| Clear changes | Retain each candidate's change only if adjacent V ranges are disjoint and both effective counts are at least three. Otherwise set that input to zero. Refit. |
| Stress removed | Rebuild all three series as V + S, then refit. This changes the target as well as the predictors. |
| 1840–1889 | Use only 1800–1889 data for China, Russia and the USA. Start training afresh in 1800. This earlier interval was outside CAMS7. No later data may enter. |
| 2026 | Show provisional one-step forecasts and recorded changes separately. No effect on the decision. |

The envelope filter is conservative and loses information. Overlapping ranges do not prove stability. There are no individual pass histories from which to estimate covariance. The earlier interval has three societies and different historical coverage. It is a temporal check, not a new population.

## What to write

1. Start with the primary effect in per cent, interval, country count and decision. Give a six-row table with RMSE for zero change, baseline, Lore only, Flow only and both, plus both incremental gains. The candidate models also include baseline regressors.
2. Plot gains by society using a labelled dot plot with zero and the 5% aggregate criterion marked. Give a second labelled plot comparing the three timing correlations. Use a common scale. The primary effect is an average over countries. Do not claim a separate 5% pass requirement for each.
3. Check whether the gains depend on a few years. List the five largest improvements and five largest deteriorations across all 516 forecasts using squared error of baseline plus Lore minus squared error of both. Break ties by packet code then year. Use the most helpful and most harmful cases for historical follow-up only after fixing the decision.
4. For each of those two cases, look for a dated local source on exchange, distribution or transport available by the forecast origin and an independent account of subsequent institutional activity. Give dates and links. Distinguish the historical sequence from the scores. If sources cannot be verified, leave the mechanism unresolved.
5. State the most credible alternative explanation. Discuss retrospective score construction, common scoring habits, serial correlation, the small number of societies, the flat forecast comparison and whether any result anticipates losses, rebounds or both. A successful hindcast cannot establish real-time forecasting ability. Propose one genuinely independent replication.

## Provenance

The six societies are China, Iraq, Russia, Sweden, Thailand and the USA. Denmark was absent from this submission. The attached China ensemble extends to 2026. The earlier CAMS7 China series is not used. Sweden v2 is primary. The two Thai envelopes had identical parsed contents and were counted once. See key.csv for source filenames.

Main step 0 denotes 1890. Thailand lacks Stewards and Craft in 1915 and Stewards in 1916. The common mask removes both snapshots for all six societies and no changes bridge the gap. The main forecast targets are 1940–2025, 86 per society. Early extension step 0 denotes 1800. Extra step 136 denotes 2026. This is a newly specified follow-up informed by earlier findings in overlapping records. No claim of independent preregistration is made.
