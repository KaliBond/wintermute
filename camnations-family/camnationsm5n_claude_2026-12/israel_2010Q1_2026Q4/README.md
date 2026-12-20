# Israel 2010Q1–2026Q4, quarterly — CAMNATIONSM5N run (Claude-only scores)

These are one model's reading: every pass was scored by Claude (Opus 5.5) subagents, not by human raters or other models. Treat as a Claude baseline for comparison, not a consensus. Scored 20 December 2026 (UTC).

This is the second quarterly nation run in this family, after Ukraine 1990Q1–2026Q4, and uses the same design. It was run alongside quarterly runs for Saudi Arabia, Iran and the UAE over the same quarters.

## Method
- Skill: camnationsm5n. Scorer prompt: CAMS RAW SCORER: COUNTRIES v1.2-OPT with the quarterly time wording used for Ukraine (see the Ukraine README, "Prompt changes for the quarterly cadence"), the country set to Israel, and one run-specific section, SOCIETY DEFINITION, added at the end. `prompts/scorer_prompt_quarterly_TEMPLATE.txt` holds the full text.
- Five independent scorers. Scorer ids are opaque: S1=y_b3, S2=y_e6, S3=y_k9, S4=y_q2, S5=y_t5. None was told it was one of five.
- Each scorer covered 68 quarters in three batches, each batch in its own fresh subagent: 2010Q1–2015Q4, 2015Q4–2021Q4, 2021Q4–2026Q4. Each later batch opens on the last quarter of the batch before (overlap of one quarter), so every batch has a baseline quarter and the overlap gives a seam measure. The joins were placed away from the 2014 Gaza war, the 2019–2022 election cycle, the 2023 judicial crisis and the October 2023 war.
- 15 subagents in all. Each read its prompt file and wrote its CSV to `raw/<scorer>/<batch>.csv`. Web search was allowed by the prompt. The 2010–2015 and 2015–2021 batches report none; all five 2021Q4–2026Q4 batches report using it for 2026, and one also for late 2025.
- Ten of the 15 subagents built their CSV with a small helper script kept outside the project folder (not saved here); the rest wrote the file directly. All files pass the same checks (exact header, full quarter-by-node grid, integers 1–10).
- Aggregation: `aggregated/aggregate.py` (the Ukraine quarterly script, steps A–F, half-up rounding). At each overlap quarter the later batch is kept and the same-scorer difference is recorded as the seam discrepancy.
- 2026Q4 is the quarter in progress at scoring time (20 December 2026); the prompt says to score evidence to date and not project to quarter-end.

## How the society is bounded
The Society column reads "Israel" throughout. This is a default chosen for this run; other choices are defensible.
- **Inside:** the State of Israel, its institutions, and the people who live under Israeli civil law and are part of its economy. That includes Arab (Palestinian) citizens of Israel, the residents of East Jerusalem and the Golan Heights, and Israeli citizens living in West Bank settlements, because they fall under Israeli institutions.
- **Outside:** the Palestinian population and institutions of the West Bank and the Gaza Strip: the Palestinian Authority, the Hamas administration in Gaza, and the Palestinian economy and labour force there. Their condition is not scored as Israel's.
- **Where the two meet, Israel's side is scored, node by node.** Military rule, operations and security control in the West Bank and Gaza, and the wars with Hamas, Hezbollah, Iran and others, are Shield activity of the scored society, and their cost, strain and legal exposure count for the nodes they touch. Palestinian and foreign permit workers employed inside Israel's economy count toward Hands. International legal proceedings, sanctions, boycotts and diplomatic isolation count as strain on the node whose function they hit, on functional evidence rather than reputation.
- So a fall in the scores during the Gaza war measures strain on Israel's own institutions. It says nothing about conditions in Gaza, which this series does not score.

## Files
- `aggregated/israel_2010Q1_2026Q4_block1_ensemble.csv` — Block 1, ensemble mean (C, K, S, A, Node Value, Bond Strength), 544 rows
- `aggregated/israel_2010Q1_2026Q4_block2_envelope.csv` — Block 2, envelope (per-dimension SD, V range, n_eff, NA rate, bond_n)
- Both envelope files (Block 2 here and the `cleaned_datasets/` ENV copy) carry this README as notes below the data, in the repository's standard form (`scripts/add_envelope_notes.py`): every notes row's first field starts with `#` and the other fields are empty, so the 544 (or 136) data rows above are unchanged. To read the data alone, drop rows whose first field starts with `#` (pandas: `df = df[~df.iloc[:, 0].astype(str).str.startswith('#')]`).
- `aggregated/israel_2010Q1_2026Q4_seam.txt` — SEAM line and the overlap discrepancy for each join and scorer
- `aggregated/seam_check.txt` — steps at each batch join, at the major event quarters, and the largest quarter-on-quarter steps
- `cleaned_datasets/Israel_ENS_2010_2026_Q4annual_claude_m5n.csv`, `cleaned_datasets/Israel_ENV_2010_2026_Q4annual_claude_m5n.csv` — the Q4 rows only, with the Year column as a plain year (Q4 = 31 December, the same date convention as the annual runs). Values are unchanged. These are the tool copies that the year-keyed index and `datasets.json` read.
- `aggregated/aggregate.py`, `aggregated/seam_check.py` — rebuild Block 1, Block 2 and the seam files; run from this folder (`python aggregated/aggregate.py`).
- `raw/<scorer>/<batch>.csv` — each batch as written by its scorer
- `prompts/` — the template and the three batch prompts as given

The Year column in the quarterly files holds the quarter label (for example `2010Q1`), as in the Ukraine run.

## Results in brief
- 544 rows, NA: none. No scorer used NA anywhere.
- System mean Node Value, annual mean of quarters: 2010 12.3, 2011 11.5, 2012 11.2, 2013 12.2, 2014 11.3, 2015 11.4, 2016 12.3, 2017 12.3, 2018 11.8, 2019 11.1, 2020 8.4, 2021 11.0, 2022 12.3, 2023 8.0, 2024 7.9, 2025 8.8, 2026 9.2. (The 2016–2026 levels are raised by the batch joins; see Seams.)
- Highest quarter 2021Q4 (13.4), which is also a batch-join quarter; lowest 2023Q4 (6.8). No node-quarter is negative.
- Largest quarter steps: 2022Q4→2023Q1 −3.31 (the judicial overhaul crisis; Helm 8.2→3.1, Archive 11.8→6.6, all five scorers −2.9 to −3.8), 2019Q4→2020Q1 −2.90 (COVID-19 plus the third election in a year), 2021Q3→2021Q4 +2.38 (batch join), 2025Q3→2025Q4 +1.73 (the October 2025 Gaza ceasefire), 2021Q2→2021Q3 +1.56 (the new government after four elections and the May 2021 war), 2014Q2→2014Q3 −1.42 (the 2014 Gaza war), 2025Q4→2026Q1 −1.34, 2023Q3→2023Q4 −1.15 (the 7 October attack and the war).
- The scorers put the deepest single break at 2023Q1, the judicial crisis, not at October 2023. The October quarter falls a further −1.15, mostly in Shield (6.4→4.8), Hands (9.6→5.8) and Flow (11.0→7.8), from a level that was already low. The 2023Q1 step lies inside one batch, so it is not a join effect.
- Node means over the run: Craft 14.2 and Flow 13.1 highest, Helm 7.4 lowest. Helm Q4 values fall to 2.2 in 2019 and 2.0 in 2023, and stay near 5–6 from 2024 to 2026.
- For 2026 the scorers report, from web search, a war with Iran in the first half of the year, an election in October and a new government sworn in on 10 December. These claims were not checked here.

## Which node split the passes most
- Mean V range by node: Archive 2.43, Lore 2.40, Helm 2.32, then Hands 1.94, Craft 1.93, Stewards 1.92, Shield 1.56, Flow 1.46. Archive (courts and the legal order, the centre of the 2023 dispute) and Lore split the passes most; Flow split them least.
- Overall mean V range 1.99, close to Ukraine (1.98) and Sweden (1.9). Per-scorer mean V is tight (10.56–11.10).
- Widest cells: 2026Q3 Flow (V 9.0 to 14.0), Lore and Hands through 2020 (COVID-19), 2026Q2 Helm, and Lore in 2011–2012. Widest quarters: 2020Q1–Q3 and 2026Q3.

## Seams
- SEAM line: n_overlap_cells=320, mean_abs_diff=0.56, max_abs_diff=3, close to the Ukraine (0.63) and Iran (0.56) batch runs.
- **Both batch joins look like artefacts, and both go up.** At each overlap quarter, all five scorers scored the quarter higher when it opened the new batch than when it closed the old one:
  - 2015Q4: level shifts +1.00 to +2.12 (mean +1.43). Step 2015Q3→2015Q4 +1.04 (rank 9 of 67), then −0.07.
  - 2021Q4: level shifts +1.25 to +2.19 (mean +1.64). Step 2021Q3→2021Q4 +2.38 (rank 3 of 67), then −0.42.
  - Nothing in late 2015 or late 2021 calls for a rise of this size. Read 2016–2021 as sitting about 1.4 higher than the first batch would have put it, and 2022–2026 about 1.6 higher than the second batch would have, so about 3 points above the 2010–2015 scale if the two shifts add. Comparisons inside a batch (for example 2022 against 2023) are not affected; comparisons across a join, such as the 2010s against the 2020s, are. Not corrected.
- Median absolute quarter step in this series is 0.36; 90th percentile 1.34.

## Against the earlier Israel series
Against `data/nations/Israel_v12opt_block1.csv` (annual, 1950–2025) over 2010–2025, using this run's Q4 values: correlation 0.80; mean system V 11.0 here against 8.4 there. Both series fall from 2019, and both put 2023 lowest, but the older series falls much further (2.7 in 2023, 3.8 in 2024–2025) where this run reads 6.8, 8.6 and 9.7. Part of the gap is the upward drift at this run's joins. Compare shapes, not levels.

## Cautions
- The two upward join shifts are the main limit on this run. A re-score with each pass done in one subagent across all 68 quarters (no batch joins, as the Austria and Germany runs did) would remove them.
- Quarterly scoring asks for a finer grain of evidence than the record often holds. Read single-quarter moves of under one point with care.
- 2026 is scored from recent reporting found by web search, and 2026Q4 is incomplete.
- The run scores Israel's institutions only, as set out under "How the society is bounded". It is not a measure of the West Bank or Gaza.
- Status: standalone Claude run. The Q4 annual copy is in `datasets.json` and in `cleaned_datasets/cams_index.json` as "Israel (Claude m5n 2010-2026, Q4)". Not part of `core/data/cams-panel-48.json` or `JUNO_Unified_Dataset.csv`.
