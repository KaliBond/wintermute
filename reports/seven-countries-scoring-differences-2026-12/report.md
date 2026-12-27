# Seven Countries Scored, and Why Runs Differ

27 December 2026

## Main findings

- **Seven countries now have yearly scores from 1800 to 2026:** Denmark, the Netherlands, Ireland, Spain, Latvia, Portugal and Lithuania. Five separate Claude scorers rated each one.
- **The way a run is set up can move the level by about 2 points.** Denmark averages 10.3 in the first December run and 12.5 in the new one. The new setup accounts for about 2.0 of that, the newer scorer model for about 0.6, and the earlier start year for about −0.4.
- **The newer model does not shift every country the same way.** With the December setup kept, Denmark rises 0.6, China falls 0.3 and Egypt falls 0.2. No single correction fits.
- **The shape of history holds.** Any two runs of the same country correlate at 0.93 or higher, and their lowest years agree to within a year.
- **Condition labels are less stable than the curves.** Two runs of the same country give the same JUNO condition in only 59–86% of years. For China, 19 years labelled Stable Adaptive in the first December run are all Strained in the new one.

**Rule for use:** compare levels only between runs that share a setup. The seven new countries can be compared with each other, but not ranked against the December countries.

## The runs

| Data set | Scorer model | Setup | Years | File label |
|---|---|---|---|---|
| Denmark, Netherlands, Ireland, Spain, Latvia, Portugal, Lithuania | Opus 5.6 | Revised | 1800–2026 | `opus56_revised_setup` |
| China, Egypt | Opus 5.6 | December | 1800–2026 | `opus56_december_setup` |
| Denmark, test run B | Opus 5.6 | December | 1880–2026 | `opus56_december_setup` |
| Denmark, test run T | Opus 5.6 | December | 1800–2026 | `opus56_december_setup` |
| Earlier December runs, for comparison | Opus 5.5 | December | varies | `claude_m5n` |

All runs use the same scoring instrument (CAMS RAW SCORER: COUNTRIES v1.2-OPT). The **revised setup** changes three things around it:

- It adds a section that defines the society in each period.
- It gives scorers a stricter brief: write out every year's scores by hand on a grid, and never fill them with code.
- It splits the output files at different years.

A node's score is \(V = C + K - S + 0.5A\): coherence plus capacity, minus stress, plus half of abstraction. "Level" below means the average of the eight nodes.

## The seven countries

![Seven countries, average Node Value 1800 to 2026](figures/seven.png)

| Country | Mean, 1880–2026 | Lowest year | Highest year | Weakest node | Scorer range |
|---|---|---|---|---|---|
| Denmark | 12.5 | 1813 (2.9) | 2000 (15.6) | Helm | 2.1 |
| Netherlands | 12.3 | 1944 (−1.3) | about 1959–63 and 1997 (16.0) | Hands | 1.8 |
| Ireland | 9.7 | 1847 and 1922 (2.0) | 1998 (13.5) | Hands | 3.0 |
| Spain | 9.1 | 1811 (−1.3) | 1999 (14.2) | Hands | 1.9 |
| Latvia | 9.0 | 1944 and 1918 (−2.5) | 1913 (13.1) | Hands | 2.0 |
| Portugal | 8.8 | 1833 (−1.6) | 1998 (14.2) | Hands | 1.8 |
| Lithuania | 8.4 | 1944 (−1.5) | 1967 and 2019 (12.5) | Hands | 2.3 |

Scorer range is the average gap between the highest and lowest of the five scorers on one node in one year.

- **Hands (workers and population) is the weakest node in six of the seven.** Denmark is the exception. The same node is weakest in China and Egypt.
- **Archive (records, law, administration) is the strongest node in six of the seven.** Lithuania's is Shield, and Latvia's is close to a tie.
- **Average Stress is higher in 2026 than in 2000 in all seven.** 2026 is an unfinished year, so treat that endpoint as provisional.
- **Latvia and Lithuania move together.** Their year-to-year changes correlate at 0.82. Shared rulers and wars explain some of that. So may one model's shared reading of both.
- **Ireland is the least certain.** One scorer sits 1.5–2 points below the other four, and disagreement is widest after 1990.

## Scoring differences

### Denmark, one step at a time

Four runs of Denmark differ by one step each, compared over 1880–2026.

![Denmark, four runs from 1880 to 2026](figures/denmark.png)

| Run | Model | Setup | Starts | Level | Abstraction |
|---|---|---|---|---|---|
| A | Opus 5.5 | December | 1880 | 10.3 | 6.3 |
| B | Opus 5.6 | December | 1880 | 10.9 | 6.5 |
| T | Opus 5.6 | December | 1800 | 10.5 | 6.4 |
| C | Opus 5.6 | Revised | 1800 | 12.5 | 7.8 |

| Step | What changed | Level | Standard error | Verdict |
|---|---|---|---|---|
| A to B | Scorer model | +0.62 | 0.36 | Not clearly different from zero |
| B to T | Start year, 1880 to 1800 | −0.42 | 0.31 | Not clearly different from zero |
| T to C | Revised setup | +2.00 | 0.36 | Clear |

The three steps add up to the whole gap of 2.2. The standard errors come from the spread between scorers, so they do not cover errors that all five scorers share.

**The start-year explanation was tested and fails.** Starting in 1800 was the first suspect, because each year is scored from the year before and small rises could build up. Run T was made to test this, and the level went down slightly, not up.

### Which scores move

![Gaps between runs, by dimension](figures/gaps.png)

- **The revised setup mostly raises Abstraction (+1.4) and Capacity (+0.7), and lowers Stress (−0.4).** Coherence barely moves (+0.2). All eight nodes rise, from +1.0 for Shield to +2.8 for Archive.
- **The newer model scores Stress higher in all three countries:** +0.3 in Denmark, +0.4 in China and +0.2 in Egypt. Egypt's rise is within its margin of error.
- **It also scores Coherence higher in all three:** +0.7, +0.1 and +0.2, clearly so in Denmark and China. In Node Value the two shifts partly cancel, so a small change in level can hide larger changes underneath.

### China: a small average gap hides larger ones

![China, two scorer models, 1800 to 2026](figures/china.png)

China's average gap is only −0.3, but it changes sign by period.

| Period | China, newer minus older model | Egypt, newer minus older model |
|---|---|---|
| 1800–1849 | −1.1 | −0.5 |
| 1850–1899 | −0.7 | −0.1 |
| 1900–1945 | +0.2 | −0.4 |
| 1946–1990 | +0.7 | −0.1 |
| 1991–2026 | −0.4 | 0.0 |

The newer model reads the Qing lower and 1946–1990 higher.

The clearest case is the 19 years that the older model labels Stable Adaptive (1984, 1996, 2001–07 and 2009–18). In the newer run all 19 become Strained. Coherence, Capacity and Abstraction all come out slightly **higher**, but Stress rises from 5.4 to 6.9. All five newer scorers put Stress above all five older ones. The years were picked because they scored well in December, which exaggerates the fall a little.

The instrument, the society note and the evidence cut-off were the same in both runs. The change therefore comes from how the scorers read China (or, less likely, from small differences in the brief), not from new evidence about China. These runs cannot say which reading is closer to the truth. Any claim that rests on China's label in these years needs outside data on Stress, such as wages, strikes, debt or court loads.

### Condition labels

| Comparison | Same condition | Curves, r | Year steps, r |
|---|---|---|---|
| Denmark, model | 82% of years | 0.98 | 0.93 |
| China, model | 59% | 0.95 | 0.96 |
| Egypt, model | 78% | 0.96 | 0.90 |
| Denmark, start year | 86% | 0.97 | 0.96 |
| Denmark, revised setup | 70% | 0.99 | 0.97 |
| Denmark, all changes | 72% | 0.93 | 0.91 |

JUNO assigns conditions by fixed cut-offs, so a small shift near a cut-off changes the label. The revised setup has the best curve match of all (0.99) and still changes the label in 30% of years.

### Memory and long trends

An earlier finding was that Abstraction has the longest memory of the four dimensions: its level ten years ago says most about its level now. The order holds, but about half of the effect is a long upward trend.

| Ten-year correlation | Coherence | Capacity | Stress | Abstraction |
|---|---|---|---|---|
| 17 December societies, as scored | 0.26 | 0.44 | 0.15 | 0.69 |
| 17 December societies, trend removed | 0.18 | 0.26 | 0.08 | 0.35 |
| Seven new countries, as scored | 0.34 | 0.52 | 0.05 | 0.82 |
| Seven new countries, trend removed | 0.06 | 0.20 | 0.02 | 0.47 |

With the trend removed, Abstraction still leads in 9 of the 17 and in all seven. In Denmark alone it has no clear lead. The size of the trend also depends on where a run starts: Denmark's Abstraction rises 1.4 points a century in run B and 0.5 in run T.

## What is and is not explained

| Question | Answer |
|---|---|
| Does the newer model raise all scores? | No. Denmark rises, China and Egypt fall slightly. |
| Does starting earlier raise scores? | No, on the one test made. |
| Does the revised setup raise scores? | Yes for Denmark, by about 2 points. Untested in the other six. |
| Which part of the revised setup does it? | Not known. The definition, the brief and the file splits changed together. |
| Can one number correct old runs to new? | No. |

One hint about the cause: scorers under the revised setup repeat the previous year's four scores less often, in 42% of cases against 52% in run T. The hand-written grid may push them to reconsider each year. This does not show why scores go up.

## What can be compared

| Comparison | Safe? |
|---|---|
| Timing of falls, recoveries and turning points, across any runs | Yes |
| Levels among the seven new countries | Yes, but gaps under about 1 point mean little |
| Levels of the seven against December countries | No |
| Levels of new China or Egypt against December runs | With care. Average gaps are small, but reach about 1 point in some periods |
| JUNO conditions across runs | Only for years where the runs agree |
| Abstraction trends between runs with different start years | No |

## Limits

- **These are AI scores, not measurements.** Every scorer is Claude. Agreement shows that the method repeats, not that it is right.
- **What each country means was chosen for this run.** Denmark includes Norway to 1813 and the duchies to 1863. The Netherlands includes Belgium for 1815–29. Latvia and Lithuania are the territories under whoever ruled them, and Lithuania for 1920–39 leaves out Vilnius until October 1939. Ireland is the whole island to 1921 and the 26-county state from 1922. Spain and Portugal are without their colonies.
- **Some early Craft scores are missing** (Latvia, Lithuania and Portugal, within 1800–1855). Lithuania has no complete year for 1802, 1809, 1821, 1841, 1849 and 1853. Egypt lacks 1802–04 and 1806–08.
- **Steps at the joins between output files average +0.25,** against zero elsewhere. The largest are Latvia 2012 (+1.7), Ireland 2015 (+1.5) and Portugal 1929 (+1.5). They may be real recoveries or a small drift.
- **2024–2026 rest partly on search headlines,** because the scorers' allowance for opening pages ran out.
- **The December briefs for Denmark and China were not kept,** so the repeat runs used Egypt's brief, adapted. The model step may include a small effect from that.
- **Agreement with older series in this repository is mixed.** Yearly levels correlate at 0.88 for the Netherlands, 0.84 for Portugal and 0.61 for Latvia. No earlier series was found for Ireland or Lithuania.

## Files

The [run folder](../../camnations-family/camnationsm5n_opus56_2026-12-27/) holds all 55 scoring passes, prompts, scripts and derived measures. Ensemble (ENS) and envelope (ENV) files are also in `cleaned_datasets/`, with the setup in each name. No earlier file was changed or replaced.
