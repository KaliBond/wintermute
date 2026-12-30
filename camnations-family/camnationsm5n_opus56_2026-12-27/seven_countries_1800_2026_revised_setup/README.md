# Seven countries 1800–2026, revised setup, CAMNATIONSM5N, 27 December 2026
Denmark, Netherlands, Latvia, Lithuania, Ireland, Spain, Portugal. Yearly raw C, K, S, A for eight nodes. All scores are Claude's (Opus 5.6); no human or other-vendor rater took part.

## Method
- Prompt: CAMS RAW SCORER: COUNTRIES v1.2-OPT, the text used in the earlier December runs, plus a SOCIETY DEFINITION section per country (prompts/).
- Five separate scorers per country (35 in all). Each scored all 227 years in order in one context and was not told about the others. None was shown existing CAMS scores.
- Block 1 (`aggregated/*_ENS_*`): mean of the five, Node Value and the skill's exponential Bond Strength. Block 2 (`*_ENV_*`): spread, valid scorers, NA rate.
- `derived/`: every derivative recomputed from the mean raw scores with JUNO v1.2-Final. Checked against core/juno-v12.js: 1,583 society-years, no regime mismatches, differences below 0.000001. **Bond Strength in `derived/` (JUNO) and in `aggregated/` (exponential) are different quantities. Do not mix them.**
- Rebuild: `python3 scripts/aggregate.py .`, `node scripts/verify.js REPO .`, `python3 scripts/checks.py . REPO`. Full check output: checks_output.txt.

## What is scored (defaults chosen for this run)
- Denmark: the Danish monarchy with Norway to 1813, with the duchies to 1863, the kingdom after that; the occupied country 1940–44.
- Netherlands: Batavian Republic, Kingdom of Holland, annexed territory 1810–12; with Belgium 1815–29; northern provinces from 1830; the occupied country 1940–44.
- Latvia, Lithuania: the territory and everyone in it, under whichever power ran it (Russian Empire, German occupation, USSR), scoring the institutions that operated there. Lithuania 1920–39 is the territory it held, without Vilnius until October 1939.
- Ireland: the whole island to 1921, the 26-county state from 1922.
- Spain, Portugal: metropolitan only; Portugal while the court was in Brazil is Portugal, not Brazil.
- Colonies enter only through their effect on metropolitan nodes.

## Agreement between scorers
Mean range of Node Value across the five: Portugal 1.8, Netherlands 1.8, Spain 1.9, Latvia 2.0, Denmark 2.1, Lithuania 2.3, Ireland 3.0. Yearly curves of any two scorers correlate 0.92–0.99. Ireland is the least settled: scorer ie_l9 sits about 1.5–2 points below the others and disagreement is widest after 1990. All five were kept.

NA cells: Latvia 144, Lithuania 324, Portugal 12, all Craft, 1800–1855. Lithuania has no complete year for 1802, 1809, 1821, 1841, 1849 and 1853, so those years are absent from `derived/`.

## Cautions
1. **Levels are not comparable with the December runs.** This run used the revised setup (society definition, stricter brief, different part files). For Denmark 1880–2026 it averages 2.2 Node Value points above the December run. The setup accounts for +2.00, the newer scorer model +0.62 and the 1800 start −0.42. The curves agree (r 0.93, year steps r 0.91). Whether the setup raises the other six by as much is untested. Compare these levels only within these seven. Details: the scoring differences report in `reports/seven-countries-scoring-differences-2026-12/`.
2. Joins between output files: steps there average +0.25, against 0.00 in all other years, or +0.08 leaving out moves of 1.7 or more. Joins were deliberately placed in quiet years, so this may be selection, but a small upward drift cannot be ruled out. Largest: Latvia 2012 +1.7, Ireland 2015 +1.5, Portugal 1929 +1.5.
3. 2024–2026 rest partly on search headlines because the page-fetch allowance ran out. Some scorers did not search 2024. 2026 is a year in progress.
4. Scorers repeated all four of the previous year's scores in 23–51% of node-years.
5. Two Denmark scorers (dk_f9, dk_r7) saw the names of sibling folders, but report opening nothing in them. A few scores were changed after first writing: lt_a7 (1), pt_h9 (1), pt_k3 (5), pt_d6 (5).
6. Correlation between countries is partly shared history and partly one model's shared reading of it.

## Earlier scores (mean Node Value recomputed from their raw scores)
| Country | Earlier series | r, level | r, year steps | New minus old |
|---|---|---|---|---|
| Denmark | December 2026 five-pass, 1880–2026 | 0.93 | 0.91 | +2.2 |
| Denmark | v12opt, 1900–2026 | 0.73 | 0.60 | −0.8 |
| Netherlands | m5n, 1850–2025 | 0.88 | 0.79 | +1.4 |
| Portugal | m5n, 1900–2026 | 0.84 | 0.43 | +1.6 |
| Spain | 1800–1830 only | 0.92 | 0.70 | −1.5 |
| Latvia | 1901–2025 | 0.61 | 0.64 | −0.5 |
Lithuania and Ireland: no earlier series found in this repository. The JUNO panel's Denmark and Netherlands (Stress on a 0–1 scale) were not used.


Working grids (the text files scorers wrote before the CSV) are not included. The scorer prompt each pass used is in prompts/, one per country.

File names carry the setup because older files for the same countries and years exist. In BRIEF.md files, local folder paths were replaced with `<pass folder ID>`.
