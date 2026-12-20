# Iran 2010Q1–2026Q4, quarterly — CAMNATIONSM5N run (Claude-only scores)

These are one model's reading: every pass was scored by Claude (Opus 5.5) subagents, not by human raters or other models. Treat as a Claude baseline for comparison, not a consensus. Scored 20 December 2026 (UTC).

This is the second quarterly nation run in this family, after `ukraine_1990Q1_2026Q4/`, and the same design. It was scored alongside quarterly 2010–2026 runs for Saudi Arabia, the UAE and Israel. It sits beside the yearly Iran series `iran_1880_2026/`, `iran_1800_2026/` and `iran_1800_2026_r2/` and replaces none of them.

## Method
- Skill: camnationsm5n. Scorer prompt: CAMS RAW SCORER: COUNTRIES v1.2-OPT, the Ukraine quarterly prompt with the country set to Iran, plus a short SOCIETY DEFINITION section (below). `prompts/scorer_prompt_quarterly_TEMPLATE.txt` holds the full text.
- Five independent scorers. Scorer ids are opaque: S1=q_b3, S2=q_e6, S3=q_j9, S4=q_n2, S5=q_t5. None was told it was one of five, none was given a summary of Iranian history, and none could see other CAMS scores or the earlier Iran runs.
- Each scorer covered 68 quarters in three batches, each batch in its own fresh subagent: 2010Q1–2016Q4, 2016Q4–2021Q4, 2021Q4–2026Q4. Each batch after the first opens on the last quarter of the batch before (overlap of one quarter), so every batch has a baseline quarter and the overlap gives a seam measure. The joins were placed in quarters away from the big Iranian breaks of the period (2012 sanctions, 2013 election, 2015–16 nuclear deal, 2018 US withdrawal, 2019 fuel protests, 2022 protests, 2025–26).
- 15 subagents in all. Each read its prompt file and wrote its CSV to `raw/<scorer>/<batch>.csv`. Web search was allowed by the prompt; all five 2021Q4–2026Q4 batches used it, two of the 2016Q4–2021Q4 batches used it briefly, and the 2010Q1–2016Q4 batches scored from corpus knowledge.
- Aggregation: `aggregated/aggregate.py` (the Ukraine quarterly script, steps A–F, half-up rounding). At each overlap quarter the later batch is kept and the same-scorer difference is recorded as the seam discrepancy.
- 2026Q4 is the quarter in progress at scoring time (20 December 2026); the prompt says to score evidence to date and not project to quarter-end.

## Society definition (appended to the prompt)
"Iran" in every row: the Islamic Republic of Iran within its recognised borders, scored on the operative institutional layer for each node. Nothing else run-specific was added.

## Files
- `aggregated/iran_2010Q1_2026Q4_block1_ensemble.csv` — Block 1, ensemble mean (C, K, S, A, Node Value, Bond Strength), 544 rows
- `aggregated/iran_2010Q1_2026Q4_block2_envelope.csv` — Block 2, envelope (per-dimension SD, V range, n_eff, NA rate, bond_n)
- Both envelope files (Block 2 here and the `cleaned_datasets/` ENV copy) carry this README as notes below the data, in the repository's standard form (`scripts/add_envelope_notes.py`): every notes row's first field starts with `#` and the other fields are empty, so the 544 (or 136) data rows above are unchanged. To read the data alone, drop rows whose first field starts with `#` (pandas: `df = df[~df.iloc[:, 0].astype(str).str.startswith('#')]`).
- `aggregated/iran_2010Q1_2026Q4_seam.txt` — SEAM line and the overlap discrepancy for each join and scorer
- `aggregated/seam_check.txt` — steps at each batch join and the largest quarter-on-quarter steps
- `cleaned_datasets/Iran_ENS_2010_2026_Q4annual_claude_m5n.csv`, `cleaned_datasets/Iran_ENV_2010_2026_Q4annual_claude_m5n.csv` — the Q4 rows only, with the Year column as a plain year (Q4 = 31 December, the annual runs' date). Values are unchanged. These are the tool copies that the year-keyed index and `datasets.json` read.
- `aggregated/aggregate.py`, `aggregated/seam_check.py` — rebuild Block 1, Block 2 and the seam files; run from this folder (`python aggregated/aggregate.py`).
- `raw/<scorer>/<batch>.csv` — each batch as written by its scorer
- `prompts/` — the template and the three batch prompts as given

As in the Ukraine run, the Year column in the quarterly files holds the quarter label (for example `2010Q1`). The quarterly files stay in this folder, because the tools and `build_datasets_json.py` parse Year as a number.

## Results in brief
- 544 rows, NA: none. No scorer used NA anywhere. For a heavily sanctioned state whose record is dominated by outside reporting, that may reflect a narrow body of sources rather than confidence.
- Range of the system mean Node Value: highest 2017Q2 (8.9), lowest 2026Q4 (−0.9). Annual means of quarters: 2010 7.8, 2011 6.9, 2012 4.6, 2013 5.4, 2014 7.8, 2015 7.6, 2016 8.2, 2017 8.6, 2018 6.1, 2019 5.5, 2020 3.9, 2021 4.9, 2022 5.4, 2023 5.4, 2024 5.0, 2025 3.0, 2026 −0.3.
- The shape: a fall through 2012 (2012Q4 3.4), a recovery from mid-2013 to a plateau over 2014–2017, a fall from 2018 (2018Q2–Q3), lows in 2020, then a lower band in 2022–2024 and a steep fall through 2025 into 2026.
- Largest quarter steps: 2025Q4→2026Q1 −2.84, 2021Q3→2021Q4 +2.09 (the batch join, see Seams), 2013Q1→Q2 +1.39, 2013Q2→Q3 +1.35, 2024Q3→Q4 −1.31, 2019Q3→Q4 −1.29, 2012Q2→Q3 −1.26.
- Node means over the run: Shield 9.1, Archive 7.0, Craft 6.7, Helm 5.9, Lore 5.2, Stewards 4.2, Hands 3.6, Flow 3.4. 23 node-quarters are negative: Flow in 2012Q4, 2020Q3 and 2025Q4, and Flow, Stewards, Hands, Lore, Craft and Helm in 2026 (lowest Flow −4.7 in 2026Q4). Shield and Archive stay positive throughout.
- Disagreement: mean V_range 1.90 (Ukraine quarterly 1.98). Per-scorer mean V 5.19–6.00.
- **The node that split the passes most is Craft**: mean V_range 2.88, with the highest Capacity and Abstraction SDs of any node; its widest cells are 2019Q3–2020Q4 (V from 4–5 up to 8.5–9.5) and 2024Q4–2025Q1 (2 to 7). Next are Stewards (2.32; widest in 2025–2026) and Archive (2.06). Helm (1.32) and Shield (1.39) split the passes least. Widest quarters: 2026Q3, 2025Q1, 2022Q4, 2026Q4.

## Seams
- SEAM line: n_overlap_cells=320, mean_abs_diff=0.65, max_abs_diff=2 (Ukraine quarterly 0.63).
- **2016Q4 join: ordinary.** Step in +0.75 (rank 21 of 67), next step +0.07. The scorers' level shifts at the overlap are mixed (−0.44 to +0.56, mean +0.21).
- **2021Q4 join: likely artefact.** The step 2021Q3→2021Q4 is +2.09, the second largest of 67, and all five scorers scored 2021Q4 higher when it opened the third batch than when it closed the second (level shifts +0.88 to +2.50, mean +1.91). The shift is largest in Shield (+3.7), Stewards (+2.9), Hands (+2.3) and Lore (+2.0). The next step is flat (+0.23). Nothing in late 2021 obviously warrants a two-point rise, and the yearly r2 series rises only +0.76 from 2020 to 2021. The series then falls back through 2022 (Q2 −0.93, Q3 −0.92, Q4 −1.05), so treat 2021Q4–2022Q2 as sitting high; by 2022Q4 the gap to the yearly series is back to its usual size. Not corrected.
- Median absolute quarter step 0.51, 90th percentile 1.26.

## Against the yearly r2 series (Q4 values vs `iran_1800_2026_r2`, 2010–2026)
- System V correlation 0.97; node-year correlation 0.93. The two runs agree closely on shape.
- This run sits higher: mean system V 5.39 here vs 4.05 there (mean absolute gap 1.39). Most of the gap is in Archive (6.9 vs 4.1) and Shield (8.9 vs 6.5); Flow agrees (2.9 vs 2.8).
- The gap is largest in 2010 (+2.55), 2021 (+2.56, the join above), 2016 (+2.41) and 2013–2015 (about +2); it narrows after 2021 (2022 +0.70, 2024 +0.51, 2025 +0.40) and reverses in 2026 (−0.86 here vs −0.55). Compare shapes, not levels.

## Cautions
- Quarterly scoring asks for a finer grain of evidence than the record often holds. 39–59% of node-quarters repeat the previous quarter within a batch, about the Ukraine rate. Read single-quarter moves of under one point with care.
- 2025–2026 hold the widest disagreement in the run and 2026Q4 is incomplete.
- Status: standalone Claude run. The Q4 annual copy is in `datasets.json` and in `cleaned_datasets/cams_index.json` as "Iran (Claude m5n 2010-2026, Q4)". Not part of `core/data/cams-panel-48.json` or `JUNO_Unified_Dataset.csv`.
