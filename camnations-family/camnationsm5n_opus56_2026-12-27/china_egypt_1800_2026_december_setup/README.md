# China and Egypt 1800–2026, December setup, newer scorer model
## Does the newer scorer model shift CAMS levels? China and Egypt rescored, 27 December 2026
**Answer: not by a constant amount. China moves −0.29 Node Value points and Egypt −0.22, against +2.21 for Denmark. No single correction can be applied, and the newer model by itself does not raise scores generally.**

## Design
- China and Egypt 1800–2026, five separate Claude scorers each (Opus 5.6; the December runs used Opus 5.5).
- Chosen because both differ from Denmark (large, low-to-mid scoring, non-European) and from each other: China was self-governed throughout and swings widely; Egypt was under foreign control for long periods and had the least scorer agreement in December.
- Scorer prompt and society note are byte-for-byte the December files. Same nine part files, same evidence cut-off dates.
- Differences besides the model: folder paths; an instruction not to read outside the pass folder, and a wider tool ban; the parts joined into one file. Egypt otherwise uses its December agent brief. China's December brief was not stored in the repository, so Egypt's was adapted to it, including a list of transition years I chose. A page-fetch limit may also have differed.

## Results (each year's mean Node Value; gap = new minus December)
| | China | Egypt | Denmark 1880–2026 |
|---|---|---|---|
| Gap | −0.29 | −0.22 | +2.21 |
| Standard error, from spread between scorers | 0.14 | 0.35 | 0.40 |
| Coherence / Capacity | +0.14 / −0.06 | +0.15 / −0.04 | +0.76 / +0.94 |
| Stress / Abstraction | +0.40 / +0.04 | +0.20 / −0.25 | +0.21 / +1.43 |
| Correlation of levels / of year steps | 0.96 / 0.96 | 0.96 / 0.90 | 0.93 / 0.91 |
| Scorer range, new / December | 1.99 / 1.93 | 2.02 / 3.05 | 2.20 / 2.89 |

- Restricted to 1880–2026, as for Denmark: China +0.10, Egypt −0.14.
- The gap also moves within China: −1.1 (1800–49), −0.7 (1850–99), +0.2 (1900–45), +0.7 (1946–90), −0.4 (1991–2026). The new scorers read the Qing lower and the Mao and early reform years higher.
- Shapes, the ranking of nodes and the weakest node (Hands) agree in China and Egypt.

## Denmark
The Denmark column compares the revised-setup run with December, so it is not a clean model test. Two further Denmark runs separated the parts: scorer model +0.62, start year −0.42, revised setup +2.00.

## Consequences
- Do not subtract a constant from the seven-country run.
- Shapes and turning points can be compared across setups. Levels of the seven countries should not be ranked against December ones.
- For China the average gap hides more: 19 years labelled Stable Adaptive in December are all Strained here, because Stress is scored 1.5 higher in those years. See `reports/seven-countries-scoring-differences-2026-12/`.

Files: aggregated/ (ENS, ENV), derived/ (JUNO v1.2-Final from raw, checked against core/juno-v12.js: 448 years, 0 regime mismatches; Egypt lacks 6 years with an incomplete node), raw/, scripts/, compare_output.txt. One scorer (eg_c6) revised 95 rows after its first draft and used temporary scripts outside its folder.

File names carry the setup because older files for the same countries and years exist. In BRIEF.md files, local folder paths were replaced with `<pass folder ID>`.
