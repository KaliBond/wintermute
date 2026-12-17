# CAMS7 · Does a society remember where it gives way?

**Neural Nations Research Programme · 17 December 2026 · Retrospective pilot · Protocol 1.0**

The strongest match in the blind experiment was also a mistake. The United States of 1890–1949 looked most like Denmark of 1966–2025. Both lost ground disproportionately in exchange (Flow), while interpretation (Lore) and institutional memory (Archive) held up comparatively well. Of the seven early societies, **none resembled its own later record most closely**.

Yet every society placed its own later record second or third. Taken together, the seven historical pairings scored **0.305752** against a permutation mean of **0.211349**. Only **41 of 5,040** possible assignments scored at least as highly, including the historical assignment itself. The exact one-sided **p = 0.008135** meets the fixed 0.05 criterion.

These records contain evidence of continuity in the way losses are distributed across functions. They offer weak guidance for identifying an individual society. The blind procedure identified **Sweden and China**, two of seven. Both were second choices under the requirement to use every partner once.

## What the test measured

We compared Thailand, China, Russia, Denmark, Sweden, Iraq and the USA over two 60-year periods, 1890–1949 and 1966–2025. Sixteen intervening years were set aside. The early and late records were shuffled independently. Manus received relative time steps and functional scores, with country names and calendar dates withheld.

For each society in each era we selected the five largest non-overlapping three-year falls in average node value. In each window we asked which functions lost more than the average and which lost less. We removed the system-wide fall and scaled each remaining eight-function vector to unit length. Each episode then had equal weight, regardless of its severity.

Averaging the five vectors preserved the degree of agreement between episodes. A function that repeatedly bore disproportionate losses left a stronger mark than one that moved erratically. We calculated similarity as the dot product of two such averages.

The **blind assignment** maximised the mean of seven similarities while using every late record once. The **primary test** asked where the seven historically correct links ranked among all possible assignments. A generally good set of links can rank highly even when other links score better for each individual society. One correct assignment is expected by chance under uniformly shuffled labels. The hit count was descriptive.

## Where the matches went wrong

| Early society | Blind assignment | Highest individual similarity with | True partner rank | True similarity | Shortfall from best |
|---|---|---|---:|---:|---:|
| USA | Denmark | Denmark | 3 | 0.4735 | 0.1101 |
| Sweden | **Sweden** | Denmark | 2 | 0.4158 | 0.0144 |
| Thailand | Russia | Russia | 3 | 0.2631 | 0.0595 |
| China | **China** | Thailand | 2 | 0.1152 | 0.0950 |
| Iraq | Thailand | Russia | 2 | 0.3838 | 0.0154 |
| Russia | Iraq | Iraq | 2 | 0.1713 | 0.0194 |
| Denmark | USA | Thailand | 2 | 0.3176 | 0.0191 |

![All 49 similarities. The diagonal marks historical links. Only Sweden and China carry the blind assignment dot on the diagonal.](similarity.svg)

The unique optimum scored 0.327955. Four assignments departed from the best individual pairing. Switching the partners of Thailand and Russia reduced the mean by only 0.004091. In the blind report Manus singled out USA–Denmark as its most convincing link and China–China as its most doubtful. The first was wrong and the second was right.

Sweden had the smallest gap between its historical partner and the strongest alternative. Its early profile resembled later Denmark just slightly more than later Sweden. Shield and Archive showed strikingly similar relative protection across Sweden's two eras. For the USA, Flow was almost unchanged in relative position, while Shield moved from relative protection to approximately the system average. Later Denmark retained much of the earlier American pattern across those functions.

![Early and late relative losses for Sweden and the USA. Sweden has the smallest deficit to its best alternative, the USA the largest.](profiles.svg)

## How sensitive was the result?

| Comparison | Assignments at least as high out of 5,040 | Upper-tail p | Exact matches |
|---|---:|---:|---:|
| **Primary** | **41** | **0.0081** | **2** |
| Omit each packet's largest fall | 49 | 0.0097 | 4 |
| Low net change | 1,796 | 0.3563 | 2 |
| Full-era average functional levels | 787 | 0.1562 | 0 |
| Size of declines alone | 3,000 | 0.5952 | 1 |
| Capacity margin loss | 35 | 0.0069 | 2 |
| Stress increase | 81 | 0.0161 | 1 |
| Loss excluding stress | 55 | 0.0109 | 2 |
| Substitute Sweden's earlier scoring | 68 | 0.0135 | 2 |

Removing the largest fall changed six of the seven predicted links. The historical pairing still ranked highly. The aggregate finding is more stable than the identities assigned by the algorithm.

In the seven leave-one-society-out checks the excess over the permutation mean ranged from 0.0730 to 0.1085. Each check used all 720 assignments. The weakest result followed removal of Sweden (32/720), the strongest removal of Thailand (5/720). No single omission erased the effect.

The comparisons use the same underlying data. The component measures share terms by construction. Different p-values alone cannot establish that one measure outperforms another. Only the primary row determined the decision.

## What the seven societies shared

Across all 14 era profiles, Flow bore above-average losses. Lore was relatively protected in 13. Counting individual windows gives a clearer account of how consistently this happened.

| Position within a window | Five largest declines per packet | Five smallest absolute mean changes per packet |
|---|---:|---:|
| Flow lost more than average | 58/70 | 28/70 |
| Lore lost less than average | 59/70 | 36/70 |
| Archive lost less than average | 54/70 | 40/70 |
| Flow above and Lore below average loss together | 50/70 | 18/70 |

Lore still fell in absolute terms in 49 of the 70 declines. Relative protection can coexist with substantial damage. Low net change can likewise conceal large offsetting movements.

These counts are exploratory. They suggest that the scoring process may give some functions greater responsiveness than others. A shared ordering helps explain why 44 of 49 similarities were positive. A component common to every record in an era contributes the same amount to every complete assignment. It cannot by itself explain the historical ranking. Persistent country-specific scoring habits or shared exposure to particular kinds of shocks could still do so.

## When the average recovers

For 66 of the 70 declines a snapshot was available three years after the end of the fall. The mean had regained its starting value in **19**. In **15 of those 19**, at least one function remained below its own starting value. Only four recovered across all eight functions by that date.

| Society | Follow-up available | Mean recovered | Of those, at least one function still below baseline | Largest remaining loss in a recovered episode |
|---|---:|---:|---:|---|
| USA | 10 | 3 | 3 | Helm 3.6, 1917–1923 |
| Sweden | 10 | 2 | 2 | Shield 3.2, 1919–1925 |
| Thailand | 8 | 1 | 0 | None |
| China | 9 | 2 | 1 | Helm 2.0, 1971–1977 |
| Iraq | 9 | 3 | 3 | Shield 2.3, 2017–2023 |
| Russia | 10 | 3 | 2 | Flow 3.5, 1939–1945 |
| Denmark | 10 | 5 | 4 | Shield 2.0, 1978–1984 |

Consider the American decline from 1977 to 1980. By 1983 the average had recovered 143% of the fall. Helm stood 3.6 points above its 1977 level, while Craft was 1.4 points below, Hands 0.8 below and Archive 0.2 below. The average describes recovery accurately. It tells us little about who participated in it.

This comparison is a snapshot. It establishes neither permanence nor the date of first recovery. Four missing follow-ups were excluded. Follow-up intervals may overlap subsequent events. With eight functions, a residual shortfall somewhere is an easier condition to satisfy than a shortfall in a preselected function. No independent null model was specified for this count.

## Limits and next test

The unit of inference is the society. The 70 windows are repeated observations from seven selected histories. The permutation calculation is exact under exchangeable later labels. Regional ties, common shocks and differences in the production of the scores can weaken that assumption. Country names span changes in political institutions and borders.

The protocol fixed the primary calculation before the blind prediction, after inspection of data availability. This was a retrospective pilot. The outcome concerns persistence in CAMS scores. It does not establish that a society consciously protects particular functions, or that institutional inheritance caused the observed similarities.

The next discriminating test would hold the rule fixed and score each era independently, with different teams or model families and dated evidence confined to that era. Include new societies and a comparison that matches the types of shocks they experienced. If continuity survives those changes, an explanation based solely on common scoring practice or repeated exposure becomes less persuasive.

## Evidence and reproduction

Manus AI's *CAMS7 blind findings* of 17 December 2026 supplied the seven predictions and the audit narrative. The report ends before the reveal. We reran the original blind script, reproduced all seven links and the reported optimum, then applied the separate key and scoring script. The saved lock hashes refer to this reproduction. The original Manus output archive was unavailable for byte comparison. Historical corroboration of individual mechanisms remains open.

See [Methods and file guide](METHODS.md) for the exact calculation, inputs and scope of the checks. Run `python verify.py` in this directory with Python 3.10 or later. The verifier uses the standard library only.
