# United Arab Emirates 2010Q1–2026Q4, quarterly — CAMNATIONSM5N run (Claude-only scores)

These are one model's reading: every pass was scored by Claude (Opus 5.5) subagents, not by human raters or other models. Treat as a Claude baseline for comparison, not a consensus. Scored 20 December 2026 (UTC).

This is the second quarterly nation run in this family, after Ukraine 1990Q1–2026Q4, and uses the same design. It was scored alongside Saudi Arabia, Iran and Israel over the same quarters, each in its own run.

## Method
- Skill: camnationsm5n. Scorer prompt: CAMS RAW SCORER: COUNTRIES v1.2-OPT with the quarterly time wording used for Ukraine. The only change from the Ukraine template is the country line (`country_or_polity: United Arab Emirates`). `prompts/scorer_prompt_quarterly_TEMPLATE.txt` holds the full text; the three batch prompts differ from it only in their start and end quarters.
- Five independent scorers. Scorer ids are opaque: S1=e_b4, S2=e_g8, S3=e_k2, S4=e_r6, S5=e_x3. None was told it was one of five.
- Each scorer covered 68 quarters in three batches, each batch in its own fresh subagent: 2010Q1–2015Q3, 2015Q3–2021Q2, 2021Q2–2026Q4. Each batch after the first opens on the last quarter of the batch before (overlap of one quarter), so every batch has a baseline quarter and the overlap gives a seam measure. The joins were placed away from the obvious breaks (2011, the 2014 oil-price fall, 2020, January 2022, 2026).
- 15 subagents in all. Each read its prompt file, wrote its CSV to `raw/<scorer>/<batch>.csv`, and was told not to read any other scoring output. They could use web search, as the prompt allows for recent periods. Each was asked to write the Society column as `UAE`, the label the repository's earlier UAE series uses; the prompt text itself was not changed for this.
- Aggregation: `aggregated/aggregate.py`, the Ukraine quarterly script (camnationsm5n steps A–F, half-up rounding) with the scorer ids, batches and quarter range changed. At each overlap quarter the later batch is kept and the same-scorer difference is recorded as the seam discrepancy.
- 2026Q4 was the quarter in progress at scoring time (20 December 2026); the prompt says to score evidence to date and not project to quarter-end.

## Files
- `aggregated/uae_2010Q1_2026Q4_block1_ensemble.csv` — Block 1, ensemble mean (C, K, S, A, Node Value, Bond Strength), 544 rows
- `aggregated/uae_2010Q1_2026Q4_block2_envelope.csv` — Block 2, envelope (per-dimension SD, V range, n_eff, NA rate, bond_n)
- Both envelope files (Block 2 here and the `cleaned_datasets/` ENV copy) carry this README as notes below the data, in the repository's standard form (`scripts/add_envelope_notes.py`): every notes row's first field starts with `#` and the other fields are empty, so the 544 (or 136) data rows above are unchanged. To read the data alone, drop rows whose first field starts with `#` (pandas: `df = df[~df.iloc[:, 0].astype(str).str.startswith('#')]`).
- `aggregated/uae_2010Q1_2026Q4_seam.txt` — SEAM line and the overlap discrepancy for each join and scorer
- `aggregated/seam_check.txt` — steps at each batch join, at each calendar-year turn, and the largest quarter-on-quarter steps
- `cleaned_datasets/UAE_ENS_2010_2026_Q4annual_claude_m5n.csv`, `cleaned_datasets/UAE_ENV_2010_2026_Q4annual_claude_m5n.csv` — the Q4 rows only, with the Year column as a plain year (Q4 = 31 December, the same date convention as the annual runs). Values are unchanged. These are the tool copies that the year-keyed index and `datasets.json` read.
- `aggregated/aggregate.py`, `aggregated/seam_check.py` — rebuild Block 1, Block 2 and the seam files; run from this folder (`python aggregated/aggregate.py`).
- `raw/<scorer>/<batch>.csv` — each batch as written by its scorer
- `prompts/` — the template and the three batch prompts as given

The Year column in the quarterly files holds the quarter label (for example `2010Q1`), as in the Ukraine quarterly run. The quarterly files stay in this folder only, because the tools and `build_datasets_json.py` parse Year as a number.

## Results in brief
- 544 rows, NA: none. No scorer used NA anywhere. The UAE is well documented for most of this period, but it publishes less independent data on some functions (security, courts, labour conditions) than many states, so a clean grid may partly reflect a narrow body of sources.
- System mean Node Value, annual mean of quarters: 2010 11.5, 2011 12.0, 2012 12.5, 2013 13.4, 2014 13.8, 2015 13.1, 2016 12.9, 2017 13.2, 2018 13.2, 2019 13.6, 2020 12.4, 2021 14.3, 2022 14.8, 2023 15.1, 2024 15.2, 2025 15.3, 2026 12.1.
- Range: lowest quarter 2010Q1 (11.0), highest 2024Q4 (15.5). Node Values run from 5.6 (Hands, 2020Q2) to 17.7 (Stewards, 2025Q2); no node-quarter is negative. Hands is the lowest node throughout (mean 9.5; Helm is highest at 15.4), which probably reflects the scorers' reading of migrant-labour precarity alongside high employment.
- Decade means: 2010s 12.9, 2020s 14.2.
- Largest quarter steps: 2025Q4→2026Q1 −3.99, 2019Q4→2020Q1 −1.49 (COVID-19), 2020Q2→2020Q3 +1.34 (reopening), 2020Q1→2020Q2 −0.90, 2015Q2→2015Q3 −0.85 (Shield, the Yemen war; see Seams), 2026Q3→2026Q4 +0.82, 2021Q4→2022Q1 −0.76 (the January 2022 drone and missile strikes on Abu Dhabi).
- 2026Q1: all five scorers, each working alone, drop by 3.5 to 4.7 points. Press reports from March 2026 describe the US–Israeli war on Iran, Iranian strikes on Gulf states including the UAE, drones near Dubai airport and disruption to Strait of Hormuz shipping. Flow takes by far the largest fall (17.6 to 7.6, Stress 8.8); Stewards, Hands and Craft each fall by about 3.5 to 4 points, Shield and Archive by about 2. The series recovers through 2026 (2026Q4 13.1) but stays below 2025.
- Disagreement: mean V_range 1.76 (Ukraine quarterly 1.98). Per-scorer mean V is tight (13.2–13.6). **Stewards splits the passes most** (mean V_range 2.04), with Hands close behind (2.03); Helm splits them least (1.11). By dimension, Stress has the widest spread (mean SD 0.40; the others 0.24–0.28). The widest single cells are Stewards and Flow in 2026 (V ranges up to 6.5), then Archive in 2010Q1–Q3. Widest quarters: 2026Q4, 2026Q2, then 2010Q1–Q3.

## Seams
- SEAM line: n_overlap_cells=320, mean_abs_diff=0.47, max_abs_diff=2. That is lower than Ukraine quarterly (0.63) and the Iran (0.56) and Thailand (0.68) batch runs.
- **2015Q3 join: mostly genuine, partly join.** The step 2015Q2→2015Q3 is −0.85, fifth largest of 67. The quarter holds the September 2015 missile strike in Marib, Yemen, that killed 45 Emirati soldiers, and Shield falls from 13.7 to 11.3. The same-scorer level shift at 2015Q3 averages −0.33 (two scorers about −0.6 to −0.9, three near zero), so roughly 0.5 of the step is in the earlier batch's own reading and roughly 0.3 comes from the join. The next step is flat (+0.07). Not corrected.
- **2021Q2 join: small.** Step +0.20 (rank 41 of 67), then +0.56. The level shift averages −0.33, so the join may hold 2021Q2 a little low. Ordinary for this series (median absolute quarter step 0.25, 90th percentile 0.76).
- No join falls at 2000 or at any calendar-year turn. The largest year-turn steps (2019Q4→2020Q1, 2021Q4→2022Q1, 2025Q4→2026Q1) all sit inside one batch for every scorer.

## Against the earlier UAE series
Against `data/nations/UAE_ENS.csv` (annual, 1970–2026) over 2010–2026, using this run's Q4 values: correlation 0.68. Levels differ a great deal (mean system V 20.5 there, 13.7 here), so compare shapes, not levels. Both rise into 2022–2025; the older series shows no fall in 2026, where this run puts 2026 (Q4) at 13.1 against 15.3 in 2025. Nothing in that series was changed.

## Cautions
- Quarterly scoring asks for a finer grain of evidence than the record often holds. 51–70% of node-quarters repeat the previous quarter within a batch, a little higher than Ukraine, which fits a stable state with few quarter-to-quarter changes. Read single-quarter moves of under one point with care.
- 2026 is the widest-disagreement year, and 2026Q4 is incomplete.
- The 2026 scores rest on reporting from a war that was still recent when the run was scored; later evidence may change them.
- Status: standalone Claude run. The Q4 annual copy is in `datasets.json` and in `cleaned_datasets/cams_index.json` as "UAE (Claude m5n 2010-2026, Q4)". Not part of `core/data/cams-panel-48.json` or `JUNO_Unified_Dataset.csv`.
