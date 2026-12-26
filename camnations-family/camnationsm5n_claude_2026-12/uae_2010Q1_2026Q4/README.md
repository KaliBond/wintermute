# United Arab Emirates 2010Q1–2026Q4, quarterly — CAMNATIONSM5N run (Claude-only scores)

These are one model's reading: every pass was scored by Claude (Opus 5.5) subagents, not by human raters or other models. Treat as a Claude baseline for comparison, not a consensus. Scored 20 December 2026 (UTC).

**Single-pass re-score.** This version replaces the first, batched run of the same day. In the batched run each scorer covered the 68 quarters in three batches joined at 2015Q3 and 2021Q2. Here each of five new scorers covered all 68 quarters in one pass, so there are no joins. The batched files are in the history of the pull request that added this run (commit 8dc9448); the comparison is under "Against the batched run" below.

This is the second quarterly nation run in this family, after Ukraine 1990Q1–2026Q4, and uses the same scorer prompt. It was scored alongside Saudi Arabia, Iran and Israel over the same quarters, each in its own run.

## Method
- Skill: camnationsm5n. Scorer prompt: CAMS RAW SCORER: COUNTRIES v1.2-OPT with the quarterly time wording used for Ukraine. The only change from the Ukraine template is the country line (`country_or_polity: United Arab Emirates`). `prompts/scorer_prompt_quarterly_TEMPLATE.txt` holds the full text; `prompts/scorer_prompt_2010Q1_2026Q4.txt` is the prompt as given, with start 2010Q1 and end 2026Q4.
- Five independent scorers, each a fresh subagent. Scorer ids are opaque: S1=f_a2, S2=f_d9, S3=f_m4, S4=f_p7, S5=f_t1. None was told it was one of five, and none had seen the batched run.
- Each scorer read the prompt, scored all 68 quarters × 8 nodes in one pass, wrote its CSV to `raw/<scorer>/2010Q1_2026Q4.csv`, and was told not to read any other scoring output. They could use web search, as the prompt allows for recent periods. Each was asked to write the Society column as `UAE`, the label the repository's earlier UAE series uses; the prompt text itself was not changed for this.
- Aggregation: `aggregated/aggregate.py`, the Ukraine quarterly script (camnationsm5n steps A–F, half-up rounding) with the scorer ids and quarter range changed and the overlap handling removed, since there are no overlaps.
- 2026Q4 was the quarter in progress at scoring time (20 December 2026); the prompt says to score evidence to date and not project to quarter-end.

## Files
- `aggregated/uae_2010Q1_2026Q4_block1_ensemble.csv` — Block 1, ensemble mean (C, K, S, A, Node Value, Bond Strength), 544 rows
- `aggregated/uae_2010Q1_2026Q4_block2_envelope.csv` — Block 2, envelope (per-dimension SD, V range, n_eff, NA rate, bond_n)
- Both envelope files (Block 2 here and the `cleaned_datasets/` ENV copy) carry this README as notes below the data, in the repository's standard form (`scripts/add_envelope_notes.py`): every notes row's first field starts with `#` and the other fields are empty, so the 544 (or 136) data rows above are unchanged. To read the data alone, drop rows whose first field starts with `#` (pandas: `df = df[~df.iloc[:, 0].astype(str).str.startswith('#')]`).
- `aggregated/seam_check.txt` — steps at the former join quarters, at each calendar-year turn, the largest quarter-on-quarter steps, and the comparison with the batched run
- `cleaned_datasets/UAE_ENS_2010_2026_Q4annual_claude_m5n.csv`, `cleaned_datasets/UAE_ENV_2010_2026_Q4annual_claude_m5n.csv` — the Q4 rows only, with the Year column as a plain year (Q4 = 31 December, the same date convention as the annual runs). Values are unchanged. These are the tool copies that the year-keyed index and `datasets.json` read.
- `aggregated/aggregate.py`, `aggregated/seam_check.py` — rebuild Block 1, Block 2 and the step check; run from this folder (`python aggregated/aggregate.py`, `python aggregated/seam_check.py . <batched block1 csv>` for the comparison).
- `raw/<scorer>/2010Q1_2026Q4.csv` — each pass as written by its scorer
- `prompts/` — the template and the prompt as given

The Year column in the quarterly files holds the quarter label (for example `2010Q1`), as in the Ukraine quarterly run. The quarterly files stay in this folder only, because the tools and `build_datasets_json.py` parse Year as a number.

## Results in brief
- 544 rows, NA: none. No scorer used NA anywhere. The UAE is well documented for most of this period, but it publishes less independent data on some functions (security, courts, labour conditions) than many states, so a clean grid may partly reflect a narrow body of sources.
- System mean Node Value, annual mean of quarters: 2010 11.1, 2011 11.6, 2012 11.8, 2013 12.3, 2014 13.1, 2015 12.7, 2016 13.0, 2017 13.2, 2018 13.1, 2019 13.4, 2020 12.0, 2021 14.2, 2022 14.8, 2023 15.1, 2024 15.0, 2025 15.2, 2026 11.9.
- Range: lowest quarter 2010Q1 (10.6), highest 2025Q3 (15.3). Node Values run from 4.6 (Hands, 2020Q2) to 17.8 (Stewards, 2024Q1); no node-quarter is negative. Hands is the lowest node throughout (mean 9.1; Helm is highest at 15.2), which probably reflects the scorers' reading of migrant-labour precarity alongside high employment.
- Decade means: 2010s 12.5, 2020s 14.0.
- Largest quarter steps (median absolute step 0.25, 90th percentile 0.70): 2025Q4→2026Q1 −4.02 (all five scorers), 2019Q4→2020Q1 −2.07 (COVID-19, all five), 2020Q2→2020Q3 +1.51 (reopening), 2026Q1→2026Q2 +0.81, 2013Q3→2013Q4 +0.74, 2020Q1→2020Q2 −0.70, 2020Q3→2020Q4 +0.70, 2026Q3→2026Q4 +0.64, 2020Q4→2021Q1 +0.61, 2022Q1→2022Q2 +0.60, 2021Q4→2022Q1 −0.58 (the January 2022 drone and missile strikes on Abu Dhabi).
- 2026Q1: all five scorers, each working alone, drop by 3.2 to 5.1 points. Press reports from March 2026 describe the US–Israeli war on Iran, Iranian strikes on Gulf states including the UAE, drones near Dubai airport and disruption to Strait of Hormuz shipping. Flow takes by far the largest fall (16.7 to 6.0, Stress 9.0); Stewards (17.6 to 12.6), Craft, Hands, Helm and Shield fall by about 2 to 5 points. The series recovers through 2026 (2026Q4 12.9) but stays below 2025.
- Disagreement: mean V_range 2.48 (batched run 1.76, Ukraine quarterly 1.98). Per-scorer mean V spans 12.3 to 13.9. **Archive splits the passes most** (mean V_range 3.95), then Flow (3.26); Helm splits them least (1.65). By dimension the mean SDs are C 0.36, K 0.38, S 0.48, A 0.42. The widest cells are Archive and Flow across 2018Q1–2019Q1 (node values from about 11.5 to 17), where one scorer reads the period much higher than another; this may reflect differing weight on the 2018 VAT introduction and the 2018 Abraaj collapse, but that reading is inferred, not stated by the scorers. Widest quarters: 2019Q2, 2018Q4, 2019Q1, 2019Q3, 2020Q3.

## Against the batched run
- Correlation of quarterly system mean V: 0.97. Mean difference −0.29 (single pass lower), mean absolute difference 0.31, largest 1.38 at 2013Q2.
- The gap sits mostly in the first old batch: 2010Q1–2015Q2 is 0.65 lower here, 2015Q3–2021Q1 0.14 lower, 2021Q2–2026Q4 0.10 lower. The batched run's first batch read the early 2010s higher than any single pass does.
- **2015Q3:** the batched run had a step of −0.85 here, fifth largest, and the earlier README called it mostly genuine (the September 2015 Marib strike in Yemen). With no join, the step is −0.25 (rank 34 of 67; all five scorers slightly down, −0.12 to −0.38; Shield 12.7 to 11.9). So most of the old step came from the join, not from the event. The earlier reading overstated it.
- **2021Q2:** batched +0.20, single pass +0.30 (rank 30, all five up). The old join was small, as reported.
- The two large falls hold up and are a little larger here: 2020Q1 −2.07 (batched −1.49) and 2026Q1 −4.02 (batched −3.99).
- Disagreement is wider in a single pass (mean V_range 2.48 against 1.76), and the widest node moved from Stewards to Archive and Flow. Five long passes share less context than fifteen short batches anchored on overlap quarters, so a wider envelope is expected and is probably the more honest measure of uncertainty.

## Against the earlier UAE series
Against `data/nations/UAE_ENS.csv` (annual, 1970–2026) over 2010–2026, using this run's Q4 values: correlation 0.63 (0.68 for the batched run). Levels differ a great deal (mean system V 20.5 there, 13.4 here), so compare shapes, not levels. Both rise into 2022–2025; the older series shows no fall in 2026, where this run puts 2026 (Q4) at 12.9 against 14.9 in 2025 Q4. Nothing in that series was changed.

## Cautions
- Quarterly scoring asks for a finer grain of evidence than the record often holds. 61–70% of node-quarters repeat the previous quarter within a pass, which fits a stable state with few quarter-to-quarter changes. Read single-quarter moves of under one point with care.
- Disagreement is highest in 2018–2020 (mean V_range 2.8 to 3.0) and lowest in 2022–2023 (2.1). 2026Q4 is incomplete, and the 2026 scores rest on reporting from a war that was still recent when the run was scored; later evidence may change them.
- Status: standalone Claude run. The Q4 annual copy is in `datasets.json` and in `cleaned_datasets/cams_index.json` as "UAE (Claude m5n 2010-2026, Q4)". Not part of `core/data/cams-panel-48.json` or `JUNO_Unified_Dataset.csv`.
