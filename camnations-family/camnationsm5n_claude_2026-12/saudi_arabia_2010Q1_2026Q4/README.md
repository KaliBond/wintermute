# Saudi Arabia 2010Q1–2026Q4, quarterly — CAMNATIONSM5N run (Claude-only scores, single-pass re-score)

These are one model's reading: every pass was scored by Claude (Opus 5.5) subagents, not by human raters or other models. Treat as a Claude baseline for comparison, not a consensus. Scored 20 December 2026 (UTC).

**This is a single-pass re-score. It replaced an earlier batched run of the same span.** In the first run each scorer covered the 68 quarters in three batches, and the join at 2021Q2 added about 0.8 of a point that came from the batching, not from Saudi Arabia. Kari asked for a re-score with each pass covering all 68 quarters in one go, so this run has no batch joins. The batched run's files are in commit 9f2527c of this branch's history; "Against the batched run" below compares the two.

This is one of four quarterly runs over 2010–2026 (Saudi Arabia, Iran, the UAE, Israel), after Ukraine 1990Q1–2026Q4, and uses the same scorer prompt.

## Method
- Skill: camnationsm5n. Scorer prompt: CAMS RAW SCORER: COUNTRIES v1.2-OPT with the quarterly time wording used for Ukraine (see `ukraine_1990Q1_2026Q4/README.md`, "Prompt changes for the quarterly cadence"). The only change from the Ukraine prompt is the country line. `prompts/scorer_prompt_quarterly_TEMPLATE.txt` holds the full text, and `prompts/scorer_prompt_2010Q1_2026Q4.txt` is the prompt as given. It carries no Saudi-specific instruction.
- Five independent scorers. Scorer ids are opaque: S1=s_b4, S2=s_e2, S3=s_k6, S4=s_r1, S5=s_y9 (the same ids as the batched run, but fresh subagents that did not see it). None was told it was one of five.
- Each scorer scored all 68 quarters, 2010Q1 to 2026Q4, in one pass, in its own fresh subagent with its own scratch folder. Each was told not to open the other scorers' files or the batched run. They could use web search, as the prompt allows for recent periods.
- Aggregation: `aggregated/aggregate.py`, the Ukraine quarterly script (steps A–F, half-up rounding) with one input file per scorer and no overlap step.
- 2026Q4 is the quarter in progress at scoring time (20 December 2026); the prompt says to score evidence to date and not project to quarter-end.

## Files
- `aggregated/saudi_arabia_2010Q1_2026Q4_block1_ensemble.csv` — Block 1, ensemble mean (C, K, S, A, Node Value, Bond Strength), 544 rows
- `aggregated/saudi_arabia_2010Q1_2026Q4_block2_envelope.csv` — Block 2, envelope (per-dimension SD, V range, n_eff, NA rate, bond_n)
- Both envelope files (Block 2 here and the `cleaned_datasets/` ENV copy) carry this README as notes below the data, in the repository's standard form (`scripts/add_envelope_notes.py`): every notes row's first field starts with `#` and the other fields are empty, so the 544 (or 136) data rows above are unchanged. To read the data alone, drop rows whose first field starts with `#` (pandas: `df = df[~df.iloc[:, 0].astype(str).str.startswith('#')]`).
- `aggregated/step_check.txt` — the largest quarter-on-quarter steps, the two quarters where the batched run had joins, and the level against the batched run
- `cleaned_datasets/Saudi_Arabia_ENS_2010_2026_Q4annual_claude_m5n.csv`, `cleaned_datasets/Saudi_Arabia_ENV_2010_2026_Q4annual_claude_m5n.csv` — the Q4 rows only, with the Year column as a plain year (Q4 = 31 December, the annual runs' date). Values are unchanged. These are the tool copies that the year-keyed index and `datasets.json` read.
- `aggregated/aggregate.py`, `aggregated/step_check.py` — rebuild Block 1, Block 2 and the step check; run from this folder (`python aggregated/aggregate.py`). `step_check.py` also reads the batched run from a `superseded_batched/` folder, which is not in the repository.
- `raw/<scorer>/2010Q1_2026Q4.csv` — each pass as written by its scorer
- `prompts/` — the template and the prompt as given

The Year column in the quarterly files holds the quarter label (for example `2010Q1`), as in the Ukraine run. The quarterly files stay in this folder only, because the tools and `build_datasets_json.py` parse Year as a number.

## Results in brief
- 544 rows, NA: none. No scorer used NA anywhere.
- System mean Node Value, annual mean of quarters: 2010 10.7, 2011 10.5, 2012 10.6, 2013 10.6, 2014 10.4, 2015 9.3, 2016 8.6, 2017 8.9, 2018 8.8, 2019 9.5, 2020 9.6, 2021 11.4, 2022 12.5, 2023 12.8, 2024 12.5, 2025 12.3, 2026 9.8.
- The shape: a level plateau through 2014; a slide from 2015 (oil price fall, Yemen war, spending cuts) to a low in 2016–2018 (lowest quarter 2016Q3, 8.1); a rise from 2021 to a high in 2023 (highest quarter 2023Q2, 13.1); then a sharp fall in 2026.
- No negative node values. Node means across the run: Flow 12.3, Helm 12.2, Stewards 12.2, Craft 10.9, Archive 10.3, Shield 9.3, Lore 9.2, Hands 7.8. Hands is the lowest node throughout.
- Largest quarter steps, all with five of five scorers moving the same way: 2025Q4→2026Q1 −2.12 (Flow −5.2, Helm −2.8, Craft −2.8, Shield −2.3); 2019Q3→2019Q4 +1.14 (recovery after the Abqaiq attack; Stewards and Shield up about 2); 2019Q4→2020Q1 −1.10 (pandemic and oil price war; Flow −4.1); 2017Q3→2017Q4 −1.09 (the November 2017 detentions: Stewards −5.1, Archive −3.1); 2018Q3→2018Q4 −1.01 (the Khashoggi killing: Helm −3.3).
- **2026.** All five scorers, each searching independently, drop the series in 2026Q1, and 2026Q3 falls again (−0.68, four of five). The scorers report a US–Israeli war on Iran from late February 2026, Iranian strikes on Saudi oil sites and the closing of Hormuz, then Houthi attacks on Saudi shipping and on Riyadh in the second half of the year, and a fall in GDP in Q2 and Q3. 2026Q4 is incomplete.
- Decade means: 2010s 9.8, 2020s 11.6.

## Disagreement between passes
- Mean V_range 3.01, wider than the batched run (1.86) and Ukraine quarterly (1.98). Per-scorer mean V runs from 9.72 (s_b4) to 11.41 (s_r1). Scoring 68 quarters in one go let each scorer hold its own level for the whole run, so the passes differ more in level, while they agree closely on when things changed (every one of the 15 largest steps has at least four of five scorers moving the same way).
- **Lore split the passes most**: mean V_range 5.01, against 1.8–3.5 for the other nodes, with the widest Coherence spread (mean C_sd 0.83). One scorer (s_b4) keeps Lore low and flat (about 6.5 before 2021 and 6.2 after), while the other four see it rise after 2021 by 2 to 2.5 points. The widest cells in the run are Lore in 2022–2025, with V ranges of 7.5. Hands, Craft and Archive come next (about 3.5). Shield split them least (1.83).

## Steps and the old joins
- There are no batch joins. The step check looks for genuine step changes only; see `aggregated/step_check.txt`.
- **2021Q2.** The step 2021Q1→2021Q2 is now +0.41 (rank 19 of 67), against +1.35 in the batched run. All five scorers move up by 0.38 to 0.50, so a small rise there is genuine (oil price recovery and the end of lockdowns). The rest of the old step came from the join, which matches the batched run's estimate of about 0.8 of a point.
- **2015Q4.** The step 2015Q3→2015Q4 is −0.06 (rank 56 of 67), against +0.15 in the batched run. That join was clean then and there is nothing there now.
- The year 2000 is outside the range, so there is no 2000 check.

## Against the batched run
- The two quarterly series correlate at 0.99 and have the same shape.
- Level, single-pass minus batched: 2010Q1–2015Q3 −0.10, 2015Q4–2021Q1 +0.09, 2021Q2–2026Q4 −0.72. So the re-score leaves 2010–2021 where it was and lowers 2021–2026 by about the size of the old join artefact. The 2022–2025 high is now 12.3–12.8 a year instead of 13.1–13.6.
- The 2018 low is a little higher (8.8 against 8.5), and the lowest quarter moves from 2018Q4 (7.7) to 2016Q3 (8.1). The 2026 fall is a little smaller (−2.12 against −2.38).
- The node that split the passes most changed from Craft (batched) to Lore (single-pass), and the passes spread more widely overall (see above).

## Against the earlier Saudi series
Against `data/nations/Saudi_Arabia_ENS.csv` over 2010–2026 (this run's Q4 values): correlation 0.55, mean system V 10.5 here vs 13.7 there. Both rise from 2021 to a 2022–2025 high. The main differences: the older series stays near 12–13 through 2015–2018, where this run falls to 8.1–8.9, and it puts 2026 at its highest value (15.7), where this run falls to 9.6. Compare shapes, not levels. That file and `cleaned_datasets/Saudi_Arabia_cleaned.csv` are left as they were.

## Cautions
- Quarterly scoring asks for a finer grain of evidence than the record often holds. About 57–73% of node-quarters repeat the previous quarter, depending on the scorer. Read single-quarter moves of under one point with care.
- No NA anywhere. For a state whose fiscal, security and court data are often thin or late, that may reflect confidence drawn from a narrow body of sources more than full evidence.
- Each pass gives 544 rows from one context, which is a long scoring job. The passes look complete and varied (no two files are the same, and none is a flat or patterned series), but a long single pass may lean on its own earlier quarters more than a short batch does. The repeat rates are similar to the batched run's.
- The batched run had a scratch-folder overlap between scorers. This re-score gave each scorer its own folder, and none reported seeing another scorer's work.
- Status: standalone Claude run. The Q4 annual copy is in `datasets.json` and in `cleaned_datasets/cams_index.json` as "Saudi Arabia (Claude m5n 2010-2026, Q4)". Not part of `core/data/cams-panel-48.json` or `JUNO_Unified_Dataset.csv`.
