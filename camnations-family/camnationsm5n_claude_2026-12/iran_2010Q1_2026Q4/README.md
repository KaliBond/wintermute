# Iran 2010Q1–2026Q4, quarterly — CAMNATIONSM5N run (Claude-only scores), single-pass re-score

These are one model's reading: every pass was scored by Claude (Opus 5.5) subagents, not by human raters or other models. Treat as a Claude baseline for comparison, not a consensus. Scored 20 December 2026 (UTC).

**This is a single-pass re-score.** It replaces a batched run of the same day (three batches per pass, joined at 2016Q4 and 2021Q4), whose 2021Q4 join produced a +2.09 step that all five passes shared. Kari asked for all four quarterly 2010–2026 runs (Iran, Israel, Saudi Arabia, UAE) to be re-scored with each pass covering every quarter in one go, so this run has no batch joins. What changed against the batched run is set out under "Against the batched run" below. The batched files are not kept in the repository.

This is the second quarterly nation run in this family, after `ukraine_1990Q1_2026Q4/`. It sits beside the yearly Iran series `iran_1880_2026/`, `iran_1800_2026/` and `iran_1800_2026_r2/` and replaces none of them.

## Method
- Skill: camnationsm5n. Scorer prompt: CAMS RAW SCORER: COUNTRIES v1.2-OPT, the Ukraine quarterly prompt with the country set to Iran, plus a short SOCIETY DEFINITION section (below). `prompts/scorer_prompt_2010Q1_2026Q4.txt` is the prompt as given; `prompts/scorer_prompt_quarterly_TEMPLATE.txt` is the same text with the quarters as placeholders.
- Five independent scorers. Scorer ids are opaque: S1=s_c2, S2=s_g8, S3=s_k5, S4=s_r1, S5=s_v6. None was told it was one of five, none was given a summary of Iranian history, and none could see other CAMS scores, the earlier Iran runs or the batched run.
- Each scorer was one fresh subagent that scored all 68 quarters, 2010Q1 to 2026Q4, in quarter order, each quarter against the one before, and wrote `raw/<scorer>/2010Q1_2026Q4.csv` (544 rows). There are no batch joins and no overlap quarters.
- Web search was allowed by the prompt, as in the Ukraine run.
- Aggregation: `aggregated/aggregate.py` (the Ukraine quarterly script, steps A–F, half-up rounding), with one batch per scorer.
- 2026Q4 is the quarter in progress at scoring time (20 December 2026); the prompt says to score evidence to date and not project to quarter-end.

## Society definition (appended to the prompt)
"Iran" in every row: the Islamic Republic of Iran within its recognised borders, scored on the operative institutional layer for each node. Nothing else run-specific was added.

## Files
- `aggregated/iran_2010Q1_2026Q4_block1_ensemble.csv` — Block 1, ensemble mean (C, K, S, A, Node Value, Bond Strength), 544 rows
- `aggregated/iran_2010Q1_2026Q4_block2_envelope.csv` — Block 2, envelope (per-dimension SD, V range, n_eff, NA rate, bond_n)
- Both envelope files (Block 2 here and the `cleaned_datasets/` ENV copy) carry this README as notes below the data, in the repository's standard form (`scripts/add_envelope_notes.py`): every notes row's first field starts with `#` and the other fields are empty, so the 544 (or 136) data rows above are unchanged. To read the data alone, drop rows whose first field starts with `#` (pandas: `df = df[~df.iloc[:, 0].astype(str).str.startswith('#')]`).
- `aggregated/step_check.txt` — the steps at the old join quarters, the largest quarter steps with how many passes share each, the comparison with the batched run and with the yearly r2 series, and summary figures; `aggregated/step_check.py` rebuilds it
- `cleaned_datasets/Iran_ENS_2010_2026_Q4annual_claude_m5n.csv`, `cleaned_datasets/Iran_ENV_2010_2026_Q4annual_claude_m5n.csv` — the Q4 rows only, with the Year column as a plain year (Q4 = 31 December, the annual runs' date). Values are unchanged. These are the tool copies that the year-keyed index and `datasets.json` read.
- `aggregated/aggregate.py` — rebuilds Block 1 and Block 2; run from this folder (`python aggregated/aggregate.py`).
- `raw/<scorer>/2010Q1_2026Q4.csv` — each pass as written by its scorer
- `prompts/` — the prompt as given and the template

As in the Ukraine run, the Year column in the quarterly files holds the quarter label (for example `2010Q1`). The quarterly files stay in this folder, because the tools and `build_datasets_json.py` parse Year as a number.

## Results in brief
- 544 rows, NA: none. No scorer used NA anywhere. For a heavily sanctioned state whose record is dominated by outside reporting, that may reflect a narrow body of sources rather than confidence.
- Range of the system mean Node Value: highest 2016Q1 (9.1), lowest 2026Q1 (−1.3). Annual means of quarters: 2010 7.6, 2011 6.8, 2012 5.5, 2013 6.2, 2014 8.1, 2015 8.2, 2016 9.0, 2017 8.3, 2018 5.3, 2019 4.5, 2020 3.3, 2021 4.0, 2022 3.8, 2023 3.9, 2024 3.6, 2025 1.9, 2026 −1.0.
- The shape: a dip in 2012, a recovery from mid-2013 to a peak in 2016, a fall from late 2017 through 2018, lows in 2019–2020, a flat low band in 2021–2024, then a steep fall through 2025 into 2026.
- Largest quarter steps, all shared by all five passes: 2025Q4→2026Q1 −2.65, 2019Q3→Q4 −1.53, 2017Q3→Q4 −1.30, 2013Q2→Q3 +1.22, 2018Q1→Q2 −1.20, 2024Q3→Q4 −1.02, 2020Q1→Q2 +1.01. Median absolute quarter step 0.29, 90th percentile 1.01.
- Node means over the run: Shield 8.8, Archive 6.2, Helm 5.9, Craft 5.6, Lore 5.0, Stewards 3.9, Hands 3.3, Flow 3.1. 28 node-quarters are negative: Flow in 2020Q3 and through 2025, Lore in 2022Q4, and Lore, Stewards, Craft, Hands and Flow in every quarter of 2026 (lowest Flow −4.5 in 2026Q4). Shield and Archive stay positive throughout.
- Disagreement: mean V_range 2.01 (batched run 1.90, Ukraine quarterly 1.98). Per-scorer mean V 4.86–5.62.
- **The node that split the passes most is Shield**: mean V_range 2.76, with wide cells both in 2010 (V from 8 to 12) and in 2026 (−2 to 3.5). Next are Stewards (2.40; widest in 2022Q1–Q3 and 2026) and then Helm, Craft and Flow (2.01 each). Hands (1.54) split the passes least. The widest single cell is Craft in 2026Q3 (−4.5 to 2.5). Widest quarters: 2026Q3, 2026Q4, 2026Q1.

## Steps and the old join quarters
- No batch joins, so no seam measure. Every one of the 15 largest steps is shared by all five passes.
- **2021Q4:** the step 2021Q3→2021Q4 is +0.21 (rank 45 of 67), against +2.09 in the batched run; scorers range from 0.00 to +0.50. The step into 2022Q1 is +0.33. The batched run's jump at 2021Q4 was an artefact of the join, as suspected.
- **2016Q4:** +0.25 (rank 39), against +0.75 in the batched run.

## Against the batched run
- System V correlation 0.95; mean 5.24 here vs 5.63 batched.
- 2010Q1–2016Q3: 0.45 higher here. 2016Q4–2021Q3: 0.53 lower here. 2021Q4–2022Q2: 2.05 lower here, which removes the batched run's high plateau after its 2021Q4 join. 2022Q3–2026Q4: 1.18 lower here, so the re-score puts the whole recent period lower, not only the quarters next to the join.
- The single passes are smoother: median quarter step 0.29 against 0.51, and 58–66% of node-quarters repeat the previous quarter, against 39–59% in the batched passes.
- The node that split the passes most changed from Craft (batched) to Shield.

## Against the yearly r2 series (Q4 values vs `iran_1800_2026_r2`, 2010–2026)
- System V correlation 0.96; node-year correlation 0.93. The two runs agree closely on shape.
- This run sits higher on average: mean system V 5.00 here vs 4.05 there (mean absolute gap 1.24). The gap sits almost entirely before 2018: about +1.4 to +2.8 in 2010–2017 (largest +2.84 in 2013 and +2.73 in 2016). From 2018 the two runs are within 0.75 of each other, and this run sits slightly below r2 in 2019, 2022 and 2024–2026 (2026: −1.18 here vs −0.55).
- By node the gap is largest in Archive (6.2 vs 4.1) and Shield (8.6 vs 6.5); Flow (2.9 vs 2.8), Hands and Craft agree within about half a point. Compare shapes, not levels.

## Cautions
- Quarterly scoring asks for a finer grain of evidence than the record often holds, and one long pass may smooth more than shorter batches: the repetition rate here is 58–66%. Read single-quarter moves of under one point with care.
- 2026 holds the widest disagreement in the run and 2026Q4 is incomplete.
- Status: standalone Claude run. The Q4 annual copy is in `datasets.json` and in `cleaned_datasets/cams_index.json` as "Iran (Claude m5n 2010-2026, Q4)". Not part of `core/data/cams-panel-48.json` or `JUNO_Unified_Dataset.csv`.
