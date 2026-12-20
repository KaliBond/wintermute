# Saudi Arabia 2010Q1–2026Q4, quarterly — CAMNATIONSM5N run (Claude-only scores)

These are one model's reading: every pass was scored by Claude (Opus 5.5) subagents, not by human raters or other models. Treat as a Claude baseline for comparison, not a consensus. Scored 20 December 2026 (UTC).

This is the second quarterly nation run in this family, after Ukraine 1990Q1–2026Q4, and uses the same design. It was scored alongside quarterly runs for Iran, the UAE and Israel over the same span.

## Method
- Skill: camnationsm5n. Scorer prompt: CAMS RAW SCORER: COUNTRIES v1.2-OPT with the quarterly time wording used for Ukraine (see `ukraine_1990Q1_2026Q4/README.md`, "Prompt changes for the quarterly cadence"). The only change from the Ukraine prompt is the country line. `prompts/scorer_prompt_quarterly_TEMPLATE.txt` holds the full text. The prompt carries no Saudi-specific instruction.
- Five independent scorers. Scorer ids are opaque: S1=s_b4, S2=s_e2, S3=s_k6, S4=s_r1, S5=s_y9. None was told it was one of five.
- Each scorer covered 68 quarters in three batches, each batch in its own fresh subagent: 2010Q1–2015Q4, 2015Q4–2021Q2, 2021Q2–2026Q4. Each later batch opens on the last quarter of the batch before (overlap of one quarter), so every batch has a baseline quarter and the overlap gives a seam measure. The joins were placed away from the largest known events (the 2014–15 oil price fall, the 2017 succession, the 2020 pandemic).
- 15 subagents in all. Each read its prompt file and wrote its CSV to `raw/<scorer>/<batch>.csv`. They could use web search, as the prompt allows for recent periods.
- Aggregation: `aggregated/aggregate.py`, the Ukraine quarterly script (steps A–F, half-up rounding) with the scorer ids, batches and quarter range changed. At each overlap quarter the later batch is kept and the same-scorer difference is recorded as the seam discrepancy.
- 2026Q4 is the quarter in progress at scoring time (20 December 2026); the prompt says to score evidence to date and not project to quarter-end.

## Files
- `aggregated/saudi_arabia_2010Q1_2026Q4_block1_ensemble.csv` — Block 1, ensemble mean (C, K, S, A, Node Value, Bond Strength), 544 rows
- `aggregated/saudi_arabia_2010Q1_2026Q4_block2_envelope.csv` — Block 2, envelope (per-dimension SD, V range, n_eff, NA rate, bond_n)
- Both envelope files (Block 2 here and the `cleaned_datasets/` ENV copy) carry this README as notes below the data, in the repository's standard form (`scripts/add_envelope_notes.py`): every notes row's first field starts with `#` and the other fields are empty, so the 544 (or 136) data rows above are unchanged. To read the data alone, drop rows whose first field starts with `#` (pandas: `df = df[~df.iloc[:, 0].astype(str).str.startswith('#')]`).
- `aggregated/saudi_arabia_2010Q1_2026Q4_seam.txt` — SEAM line and the overlap discrepancy for each join and scorer
- `aggregated/seam_check.txt` — steps at each batch join and the largest quarter-on-quarter steps
- `cleaned_datasets/Saudi_Arabia_ENS_2010_2026_Q4annual_claude_m5n.csv`, `cleaned_datasets/Saudi_Arabia_ENV_2010_2026_Q4annual_claude_m5n.csv` — the Q4 rows only, with the Year column as a plain year (Q4 = 31 December, the annual runs' date). Values are unchanged. These are the tool copies that the year-keyed index and `datasets.json` read.
- `aggregated/aggregate.py`, `aggregated/seam_check.py` — rebuild Block 1, Block 2 and the seam files; run from this folder (`python aggregated/aggregate.py`).
- `raw/<scorer>/<batch>.csv` — each batch as written by its scorer
- `prompts/` — the template and the three batch prompts as given

The Year column in the quarterly files holds the quarter label (for example `2010Q1`), as in the Ukraine run. The quarterly files stay in this folder only, because the tools and `build_datasets_json.py` parse Year as a number.

## Results in brief
- 544 rows, NA: none. No scorer used NA anywhere.
- System mean Node Value, annual mean of quarters: 2010 10.7, 2011 10.5, 2012 10.7, 2013 10.7, 2014 10.6, 2015 9.5, 2016 8.8, 2017 9.0, 2018 8.5, 2019 9.4, 2020 9.3, 2021 11.7, 2022 13.1, 2023 13.6, 2024 13.3, 2025 13.3, 2026 10.3.
- The shape: a level plateau through 2014; a slide from 2015 (oil price fall, Yemen war, spending cuts) to a low in 2018 (lowest quarter 2018Q4, 7.7, the quarter of the Khashoggi killing, when Helm drops 3.5 points); a recovery from 2021 to a high in 2023 (highest quarter 2023Q2, 13.9); then a sharp fall in 2026.
- No negative node values. Node means across the run: Stewards 12.6, Helm 12.4, Flow 11.9, Archive 10.9, Craft 10.6, Lore 10.1, Shield 9.9, Hands 7.7. Hands is the lowest node throughout.
- Largest quarter steps: 2025Q4→2026Q1 −2.38, 2019Q4→2020Q1 −1.50 (pandemic and oil price war; Flow −4.5), 2016Q2→2016Q3 −1.47 (Hands, Flow and Craft down), 2018Q4→2019Q1 +1.39, 2021Q1→2021Q2 +1.35 (the batch join, see below), 2026Q2→2026Q3 −1.20, 2018Q3→2018Q4 −1.09.
- **2026.** All five scorers, each searching independently, drop the series in 2026Q1, by 2.0 to 2.6 points each: Flow −5.0, Shield −3.8, Helm −2.9, Craft −2.6. That fits contemporary reporting of a regional war in 2026, with disruption around Hormuz and attacks on Saudi oil sites and export routes through the year. 2026Q3 falls again (−1.20), led by Helm and Shield. 2026Q2–Q4 are the widest-disagreement quarters in the run, and 2026Q4 is incomplete.
- Decade means: 2010s 9.8, 2020s 12.1.

## Disagreement between passes
- Mean V_range 1.86 (Ukraine quarterly 1.98). Per-scorer mean V is tight (10.58–11.03).
- **Craft split the passes most**: mean V_range 2.90, against 1.4–1.7 for most nodes, and the widest Capacity spread of any node (mean K_sd 0.72; next Hands 0.41). The ten widest cells in the run are all Craft, in 2016–2019, with V ranges of 4.0–5.0: the passes read Vision 2030-era industrial and technical capacity very differently. Hands is second (mean V_range 2.43). Shield split them least (1.39).

## Seams
- SEAM line: n_overlap_cells=320, mean_abs_diff=0.57, max_abs_diff=3, close to Ukraine (0.63) and the earlier Iran batch run (0.56).
- **2015Q4 join: clean.** The step 2015Q3→2015Q4 is +0.15 (rank 47 of 67) and the next step −0.31. Level shifts by scorer at the overlap quarter run from −0.38 to +1.06, mean +0.23.
- **2021Q2 join: partly an artefact.** The step 2021Q1→2021Q2 is +1.35, the fifth largest of 67, and the next step is only +0.18. The mean level shift at the overlap quarter is +0.78, driven mostly by one scorer (s_y9, +2.75, with Shield and Craft re-scored much higher); s_k6 and s_r1 shifted by zero or less. Some rise in 2021 fits the oil price recovery, but treat about 0.8 of this step as coming from the join. Not corrected.
- The year 2000 is outside the range, so there is no 2000 check.

## Against the earlier Saudi series
Against `data/nations/Saudi_Arabia_ENS.csv` over 2010–2026 (this run's Q4 values): correlation 0.64, mean system V 10.8 here vs 13.7 there. Both rise from 2021 to a 2022–2025 high. The main differences: the older series stays near 12–13 through 2015–2018, where this run falls to 7.7–9.2, and it puts 2026 at its highest value (15.7), where this run falls to 10.2. Compare shapes, not levels. That file and `cleaned_datasets/Saudi_Arabia_cleaned.csv` are left as they were.

## Cautions
- Quarterly scoring asks for a finer grain of evidence than the record often holds. About 30–70% of node-quarters repeat the previous quarter within a batch, highest in the 2010–2015 batch. Read single-quarter moves of under one point with care.
- No NA anywhere. For a state whose fiscal, security and court data are often thin or late, that may reflect confidence drawn from a narrow body of sources more than full evidence.
- Scratch-folder overlap: several scorers used the same temporary folder on the shared machine. Three earlier-batch subagents (s_b4 for 2010Q1–2015Q4 and for 2015Q4–2021Q2, s_k6 for 2010Q1–2015Q4) reported that after writing their own file they saw another scorer's 2021Q2–2026Q4 rows there, and one (s_e2, 2015Q4–2021Q2) deleted that folder while cleaning up. Each said its file was written before it saw anything; no two raw files are identical, and every later-batch file is complete and valid. The batches that saw the other file cover different quarters from it, apart from the one-quarter overlap at 2021Q2. Kept as written.
- Status: standalone Claude run. The Q4 annual copy is in `datasets.json` and in `cleaned_datasets/cams_index.json` as "Saudi Arabia (Claude m5n 2010-2026, Q4)". Not part of `core/data/cams-panel-48.json` or `JUNO_Unified_Dataset.csv`.
