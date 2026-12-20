# CAMS6 · Does Flow give a year’s warning?

**Neural Nations Research Programme · 17 December 2026 · Protocol 1.0 · Retrospective study**

**Adding Flow increased average forecast error by 0.52%.** Across 516 one-year forecasts, only Sweden improved. Changes in Flow tracked changes elsewhere in society most closely within the same calendar year in all six countries. The study found no reliable general warning a year ahead.

## Two experiments in plain language

Imagine a town where the roads flood. Deliveries stop, some children miss school and the library stays open. Years later, another flood hits. Does the town keep the same things running? And could watching the delivery trucks have told us a year earlier that trouble was coming?

These are different questions. [CAMS7](https://github.com/KaliBond/wintermute/pull/155) asked the first across seven societies. With the names hidden, the matching procedure correctly paired only Sweden and China with their later histories. Yet every society’s own later record was its second or third closest match. Taken together, the historical pairings scored as well as or better than nearly all alternatives. Only 41 of 5,040 assignments equalled or exceeded their score. That suggests some continuity in how these societies distributed losses. It is a poor basis for guessing a country’s name.

CAMS6 asked the second question. We call the movement and exchange of goods and resources **Flow**. A thermometer can tell you that you have a fever today. It takes a different kind of evidence to show that yesterday’s reading could have warned you. In these annual records, Flow behaved more like that thermometer.

## The primary test

CAMS7 found that Flow lost more than the system average in 58 of 70 selected declines. We therefore asked whether a change in Flow improved the forecast of the following year’s change in six other functions. We included good years, bad years and years with little change.

Our outcome, **G**, is the mean value of Helm, Shield, Stewards, Craft, Hands and Archive. We excluded both Flow and Lore (interpretation) so neither could enter the outcome mechanically. The comparison model used G’s recent history and the latest change in Lore. The full model added the latest change in Flow. We measured the percentage reduction in root mean squared error (RMSE) separately for each society, then averaged the six percentages equally.

| Fixed requirement | Observed result | Met? |
|---|---:|:---:|
| At least 5% mean reduction in RMSE | −0.52% | No |
| Improvement in at least four societies | 1 of 6 | No |
| Lower endpoint of the 95% interval above zero | −2.42% to +1.34% | No |

All three conditions were required. The interval includes zero. These results do not establish that adding Flow generally makes forecasts worse, either.

## What moved together?

The first three numerical columns are correlations of annual changes. “Flow first” compares Flow this year with G next year. “G first” reverses that order. The final column is the gain from adding Flow after accounting for Lore and G’s history. A negative gain means a larger forecast error.

| Society | Same year | Flow first | G first | Forecast gain |
|---|---:|---:|---:|---:|
| USA | 0.706 | −0.116 | −0.065 | −0.26% |
| Sweden | 0.559 | 0.339 | −0.171 | +5.78% |
| China | 0.845 | 0.152 | 0.185 | −1.16% |
| Thailand | 0.725 | 0.086 | 0.127 | −2.18% |
| Russia | 0.770 | 0.009 | −0.005 | −2.47% |
| Iraq | 0.742 | −0.043 | −0.073 | −2.85% |

Russia illustrates the distinction particularly clearly. Its same-year correlation was 0.770. The correlation between Flow this year and G the following year was 0.009. In China and Thailand the reverse ordering gave a slightly higher correlation than putting Flow first. Annual observations cannot resolve which function moved first over weeks or months.

A simple forecast of **no change** beat the full model in five societies. Thailand was the exception, and there the model using only G’s history did better still. Across the six societies, the full model’s average RMSE was 4.71% higher than the no-change benchmark, using the same country-by-country percentage calculation.

## Checks on the result

| Comparison | Mean Flow gain | 95% interval | Societies improving |
|---|---:|---:|---:|
| 1940–1982 | −1.97% | −4.30% to +0.73% | 1/6 |
| 1983–2025 | +1.24% | −0.95% to +2.55% | 2/6 |
| Earlier Swedish scoring substituted | −0.86% | −2.59% to +0.77% | 1/6 |
| Retain only clearly separated candidate scores | −0.09% | −2.04% to +1.78% | 3/6 |
| Remove stress from all three series | −1.63% | −3.58% to −0.08% | 1/6 |
| 1840–1889, China, Russia and USA | −2.17% | −5.32% to +1.94% | 1/3 |

The mean gain remained negative in all six leave-one-society-out checks. Intervals using four- and twelve-year calendar blocks still included zero. Adding Lore after Flow gave a mean gain of −1.59%. These checks share data and cannot change the primary decision. See [all 30 comparisons](results/tests.csv).

## Sweden warrants a separate test

Sweden’s full-period gain of 5.78% was relative to a weak comparison model. Adding Flow brought RMSE down from 0.751 to 0.708. Predicting no change achieved 0.700. Lower is better.

After the reveal we examined Sweden separately. These intervals are exploratory and unadjusted for choosing a country after seeing the results.

| Years | Scoring | Flow gain | 95% interval | Full model gain over no change |
|---|---|---:|---:|---:|
| 1940–2025 | v2, primary | +5.78% | −4.24% to +15.60% | −1.09% |
| 1940–1982 | v2 | +1.58% | −13.58% to +17.89% | −15.03% |
| 1983–2025 | v2 | +12.14% | +5.36% to +17.48% | +14.81% |
| 1940–2025 | v1 | +3.75% | −5.02% to +12.32% | −2.49% |
| 1940–1982 | v1 | +1.58% | −13.58% to +17.89% | −15.03% |
| 1983–2025 | v1 | +5.97% | −0.45% to +13.15% | +7.46% |

The later Swedish gain roughly halved under the earlier scoring and its interval included zero. The two runs cover the same history. Individual years also mattered. Holding forecasts fixed and omitting 1946 from evaluation reduced the full-period v2 gain to 1.69%. Omitting 1948 instead raised it to 11.90%.

A useful follow-up would specify Sweden and the forecast horizon in advance, then use independently dated trade, freight and institutional records. The historical scores were assembled retrospectively. Shared source material and scoring habits could contribute to the same-year association. This study establishes neither a causal order nor real-time predictive ability.

## Reproduce the analysis

Run `python -B verify.py` from this directory with Python 3.10+ and NumPy 1.24+. The verifier runs the original scripts in a temporary directory and checks the saved forecasts, comparisons, timing correlations and Swedish analyses. See [Methods and evidence](METHODS.md) for inputs, calculations, provenance and limitations.
