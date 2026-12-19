# Ukraine 1990Q1–2026Q4, quarterly — CAMNATIONSM5N run (Claude-only scores)

These are one model's reading: every pass was scored by Claude (Opus 5.5) subagents, not by human raters or other models. Treat as a Claude baseline for comparison, not a consensus. Scored 17 December 2026 (UTC).

This is the first quarterly nation run in this family. All the earlier camnationsm5n runs are annual.

## Method
- Skill: camnationsm5n. Scorer prompt: CAMS RAW SCORER: COUNTRIES v1.2-OPT, the same text as the Iceland 1990–2026 prompt with the country set to Ukraine and only the time wording changed for a quarterly cadence. The changes are listed under "Prompt changes" below; `prompts/scorer_prompt_quarterly_TEMPLATE.txt` holds the full text.
- Five independent scorers. Scorer ids are opaque: S1=u_a3, S2=u_h7, S3=u_p2, S4=u_w5, S5=u_z8. None was told it was one of five.
- Each scorer covered 148 quarters in five batches, each batch in its own fresh subagent: 1990Q1–1997Q4, 1997Q4–2004Q4, 2004Q4–2012Q4, 2012Q4–2019Q4, 2019Q4–2026Q4. Each batch after the first opens on the last quarter of the batch before (overlap of one quarter), as the skill's overlap rule asks, so every batch has a baseline quarter and the overlap gives a seam measure. No batch join was placed at 2000.
- 25 subagents in all. Each one read the prompt file and wrote its CSV to `raw/<scorer>/<batch>.csv`. They could use web search, as the prompt allows for recent and wartime periods.
- Aggregation: `aggregated/aggregate.py` (the Iceland/Denmark script, steps A–F, half-up rounding), adapted for quarter labels and for Step A: at each overlap quarter the later batch is kept and the same-scorer difference is recorded as the seam discrepancy.
- 2026Q4 is the quarter in progress at scoring time (17 December 2026); the prompt says to score evidence to date and not project to quarter-end.

## Files
- `aggregated/ukraine_1990Q1_2026Q4_block1_ensemble.csv` — Block 1, ensemble mean (C, K, S, A, Node Value, Bond Strength), 1,184 rows
- `aggregated/ukraine_1990Q1_2026Q4_block2_envelope.csv` — Block 2, envelope (per-dimension SD, V range, n_eff, NA rate, bond_n)
- Both envelope files (Block 2 here and the `cleaned_datasets/` ENV copy) carry this README as notes below the data, in the repository's standard form (`scripts/add_envelope_notes.py`): every notes row's first field starts with `#` and the other fields are empty, so the 1,184 (or 296) data rows above are unchanged. To read the data alone, drop rows whose first field starts with `#` (pandas: `df = df[~df.iloc[:, 0].astype(str).str.startswith('#')]`).
- `aggregated/ukraine_1990Q1_2026Q4_seam.txt` — SEAM line and the overlap discrepancy for each join and scorer
- `aggregated/seam_check.txt` — steps at each batch join, the year 2000, and the largest quarter-on-quarter steps
- `cleaned_datasets/Ukraine_ENS_1990_2026_Q4annual_claude_m5n.csv`, `cleaned_datasets/Ukraine_ENV_1990_2026_Q4annual_claude_m5n.csv` — the Q4 rows only, with the Year column as a plain year (Q4 = 31 December, the same date convention as the annual runs). Values are unchanged. These are the tool copies: the year-keyed index and `datasets.json` read them as they stand.
- `aggregated/aggregate.py`, `aggregated/seam_check.py` — rebuild Block 1, Block 2 and the seam files; run from this folder (`python aggregated/aggregate.py`).
- `raw/<scorer>/<batch>.csv` — each batch as written by its scorer
- `prompts/` — the template and the five batch prompts as given

The Year column in the quarterly files holds the quarter label (for example `1990Q1`), the same form as the 2018Q1–2023Q4 Australian government sets in `analysis/kimi_scores_2026-11-14/Scoring/`. The quarterly files stay in this folder only, because the tools and `build_datasets_json.py` parse Year as a number. Tools that should show the quarters will need to read that label.

## Results in brief
- 1,184 rows, NA: none. No scorer used NA anywhere. On a contested, war-affected case that may reflect a narrow body of sources rather than confidence.
- System mean Node Value, annual mean of quarters: 1990 8.0, 1991 5.4, 1993 1.0 (low), 1995 4.2, 1998 3.0, 2000 4.8, 2003 6.3, 2005 7.4, 2008 6.0, 2009 3.9, 2011 7.8, 2013 6.4, 2014 1.9, 2016 5.3, 2019 7.4, 2021 7.9, 2022 6.5, 2023 7.6, 2025 6.7, 2026 6.2.
- Highest quarter 1990Q1 (9.2); lowest 1993Q4 (0.2), the hyperinflation peak. Flow is negative in most quarters from 1991Q4 to 1994Q4 (lowest −4.4 in 1993Q4), again in 1998Q3 (the rouble-crisis spillover) and in 2014Q4–2015Q1. Shield is negative in 2014Q1–Q3 (lowest −3.6 in 2014Q1). 27 node-quarters are negative in all.
- Decade means: 1990s 3.9, 2000s 6.0, 2010s 6.0, 2020s 7.0.
- Largest quarter steps: 2013Q4→2014Q1 −3.07 (Maidan, Crimea), 2008Q3→2008Q4 −2.81 (financial crisis), 2004Q4→2005Q1 +2.74, 2013Q3→2013Q4 −2.18, 2009Q4→2010Q1 +2.17. The full-scale invasion shows as 2021Q4→2022Q1 −1.71, and the scorers put 2023 above 2022.
- Disagreement: mean V_range 1.98 (Iceland 2.1, Sweden 1.9). Per-scorer mean V is tight (5.47–5.74). Widest cells are all in 2026 (Shield and Craft, V ranges of 5.5–6.5) and Craft in 2021Q2–Q4. Widest quarters: 2026Q1–Q4, then 2008Q3.

## Seams
- SEAM line: n_overlap_cells=640, mean_abs_diff=0.63, max_abs_diff=3. That is close to the Iran (0.56) and Thailand (0.68) batch runs.
- **1997Q4 join: likely artefact.** The step 1997Q3→1997Q4 is −1.97, the sixth largest of 147, and all five scorers scored 1997Q4 lower when it opened a new batch than when it closed the old one (level shifts −0.94 to −1.50). The next step is flat (−0.02). Nothing in late 1997 obviously warrants a two-point fall, so treat 1998–2004 as sitting up to about 1.3 lower than the earlier batch would have put it. Not corrected.
- **2004Q4 join: mixed.** Step in −0.65, then +2.74 into 2005Q1. The overlap quarter is the Orange Revolution, and four of five scorers scored it higher on re-scoring. The rise into 2005 fits Yushchenko taking office, but some of its size may come from the join.
- **2012Q4 and 2019Q4 joins:** steps of +0.44 and +0.61, ordinary for this series (median absolute quarter step 0.45, 90th percentile 1.35).
- **The year 2000: no seam.** 2000 sits inside one batch for every scorer. 1999Q4→2000Q1 is +0.84 (rank 35 of 147) and every scorer rises a little (+0.50 to +1.06); the annual Q4-to-Q4 step 1999→2000 is +0.52. The earlier `cleaned_datasets/Ukraine_ENS_1950_2026_cam5.csv` series jumps +3.0 from 1999 to 2000; this run does not reproduce that jump, which supports reading it as a file-join artefact in the older series.

## Against the earlier Ukraine series
Against `Ukraine_ENS_1950_2026_cam5.csv` over 1990–2026 (this run's Q4 values): correlation 0.70, mean system V 5.5 here vs 6.2 there. The main differences are the 2000 jump in the older series, its flat 2015–2021 plateau above 7.4, and wartime levels: the older series puts 2022–2026 at 5.6–5.8, this run at 6.2–7.6. Compare shapes, not levels.

## Prompt changes for the quarterly cadence
Only the time wording changed. Everything else is the v1.2-OPT text as used for Iceland:
- `start_year`/`end_year` became `start_quarter`/`end_quarter`, with a line saying the cadence is quarterly.
- TIME CONVENTION: each quarter represents condition on its last day (31 March, 30 June, 30 September, 31 December); quarter t is scored against the last day of quarter t−1.
- "years" became "quarters" in the interpolation, adjacent-evidence and header-repetition lines.
- OUTPUT FORMAT: the Year column holds the quarter label, for example 1990Q1.
- The prompt carries no Ukraine-specific instruction. The 1990–91 Ukrainian SSR quarters and the contested territories after 2014 fall under the prompt's general rules for transitions and contested polities.

## Cautions
- Quarterly scoring asks for a finer grain of evidence than the record often holds. About 40–60% of node-quarters repeat the previous quarter within a batch, which is expected at this cadence. Read single-quarter moves of under one point with care.
- 2026 is the widest-disagreement year in the run and 2026Q4 is incomplete.
- One scorer (u_h7, batch 1997Q4–2004Q4) said it wrote a small helper script to assemble its CSV and then deleted it. Its file passes the same checks as the others (full grid, integers 1–10, repetition rate in line with the other scorers), and it was kept.
- Status: standalone Claude run. The Q4 annual copy is in `datasets.json` and in `cleaned_datasets/cams_index.json` as "Ukraine (Claude m5n 1990-2026, Q4)". Not part of `core/data/cams-panel-48.json` or `JUNO_Unified_Dataset.csv`.
