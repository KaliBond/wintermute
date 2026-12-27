# Denmark 1800–2026, December setup, newer scorer model
## Does an earlier start year raise CAMS levels? Denmark from 1800, December prompt, 27 December 2026
**Answer: no. Starting in 1800 instead of 1880 changes Denmark's mean Node Value by −0.42 (standard error 0.31) and Abstraction by −0.10 (0.18). An earlier start is therefore not what raised the revised-setup scores.**

The rise comes from what else the changed setup contained: a society definition, a stricter agent brief, and different part boundaries. Together they add +2.00 Node Value (Abstraction +1.41, Capacity +0.72, Stress −0.40). Which of the three does it is not known.

## Four runs, compared over 1880–2026 (five Claude scorers each)
| Run | Model | Setup | Start | Node Value | Abstraction |
|---|---|---|---|---|---|
| A, December | Opus 5.5 | December | 1880 | 10.27 | 6.34 |
| B | Opus 5.6 | December | 1880 | 10.89 | 6.46 |
| T, this run | Opus 5.6 | December | 1800 | 10.48 | 6.37 |
| C | Opus 5.6 | changed | 1800 | 12.48 | 7.77 |

T's prompt differs from B's only in the start year; its brief differs only in the year range and three extra part files. Curves agree in every pairing (r 0.93–0.99). One T scorer (db_l4) sits about 1.4 points below the others; all were kept. No NA cells in 1880–2026.

## What the start year does change
Slope. Abstraction rises 1.41 points a century from 1880 in B, but 0.49 in T: higher than B before 1900 (+0.6), lower after 1990 (−0.55). So long-run Abstraction trends depend on where a run starts.

## Does "Abstraction has the longest memory" survive?
Yes in order, but at about half the size. Ten-year autocorrelation, averaged over societies with yearly data:
| | Coherence | Capacity | Stress | Abstraction |
|---|---|---|---|---|
| December, 17 societies, as scored | 0.26 | 0.44 | 0.15 | 0.69 |
| December, straight-line trend removed | 0.18 | 0.26 | 0.08 | 0.35 |
| Seven new countries, as scored | 0.34 | 0.52 | 0.05 | 0.82 |
| Seven new countries, trend removed | 0.06 | 0.20 | 0.02 | 0.47 |

With the trend removed, Abstraction leads in 9 of the 17 December societies and all seven new countries. In Denmark alone it does not clearly lead once the trend is removed (0.10–0.19 across the four runs).

## Consequences
- The seven-country run used the changed setup for every country. Its levels compare with each other, but for Denmark that setup reads about 2 points above the December one. China and Egypt say nothing about this, because they were rescored with the December setup. Whether the other six are raised by a similar amount is untested.
- Start year is not a reason to avoid comparing levels. Setup is.
- December runs also vary in setup: some carry a society definition (Austria, Germany, Iran run 2, Australia, New Zealand, the Koreas and Vietnams). Iran run 2, with a definition, scored lower than run 1 without one, so a definition alone does not always raise scores.

Files: aggregated/, derived/ (227 years checked against core/juno-v12.js, 0 mismatches), raw/, scripts/, compare_output.txt, memory_output.txt.
`scripts/memory_check.py` needs a table of yearly metrics for the December societies that is not in this folder; its output is in memory_output.txt.

File names carry the setup because older files for the same countries and years exist. In BRIEF.md files, local folder paths were replaced with `<pass folder ID>`.
