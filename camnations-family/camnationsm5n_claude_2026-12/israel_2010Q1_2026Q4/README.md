# Israel 2010Q1–2026Q4, quarterly — CAMNATIONSM5N run (Claude-only scores)

These are one model's reading: every pass was scored by Claude (Opus 5.5) subagents, not by human raters or other models. Treat as a Claude baseline for comparison, not a consensus. Scored 20 December 2026 (UTC).

**A single-pass re-score replaced the batched run.** The first version of this run, scored the same day, had each pass split into three batches, and both batch joins (2015Q4 and 2021Q4) came out as upward artefacts. At Kari's request every pass was scored again, this time in one subagent across all 68 quarters with no batch joins, using the same prompt and the same society definition. The files in this folder are the single-pass run. "Against the batched run" below says what changed.

It was run alongside quarterly runs for Saudi Arabia, Iran and the UAE over the same quarters, and follows the Ukraine 1990Q1–2026Q4 quarterly design except for the batching.

## Method
- Skill: camnationsm5n. Scorer prompt: CAMS RAW SCORER: COUNTRIES v1.2-OPT with the quarterly time wording used for Ukraine (see the Ukraine README, "Prompt changes for the quarterly cadence"), the country set to Israel, and one run-specific section, SOCIETY DEFINITION, added at the end. `prompts/scorer_prompt_quarterly_TEMPLATE.txt` holds the full text; `prompts/scorer_prompt_2010Q1_2026Q4.txt` is the prompt as given, with start 2010Q1 and end 2026Q4.
- Five independent scorers, new ids for the re-score: S1=y_c1, S2=y_f4, S3=y_m7, S4=y_r8, S5=y_w2. None was told it was one of five, and none saw the batched run's files.
- Each scorer covered all 68 quarters in one fresh subagent and wrote its CSV to `raw/<scorer>/2010Q1_2026Q4.csv` (544 rows). There are no batches, so there is no overlap quarter and no seam measure.
- Web search was allowed by the prompt. All five report using it for 2026, and one also for 2025; 2010–2025 was otherwise scored from the model's own knowledge.
- All five built their CSV with a small helper script kept outside the project folder (not saved here). One scorer says its script only holds the scores it chose by hand. All files pass the same checks (exact header, full quarter-by-node grid, integers 1–10).
- Aggregation: `aggregated/aggregate.py` (the Ukraine quarterly script, steps B–F, half-up rounding; step A, the overlap rule, does not arise).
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
- `aggregated/israel_2010Q1_2026Q4_seam.txt` — SEAM line (n/a for a single pass)
- `aggregated/seam_check.txt` — steps at the old join quarters, at the major event quarters, the largest quarter steps, and the annual comparison with the batched run
- `cleaned_datasets/Israel_ENS_2010_2026_Q4annual_claude_m5n.csv`, `cleaned_datasets/Israel_ENV_2010_2026_Q4annual_claude_m5n.csv` — the Q4 rows only, with the Year column as a plain year (Q4 = 31 December, the same date convention as the annual runs). Values are unchanged. These are the tool copies that the year-keyed index and `datasets.json` read.
- `aggregated/aggregate.py`, `aggregated/seam_check.py` — rebuild Block 1, Block 2 and the check files; run from this folder (`python aggregated/aggregate.py`). The check script compares against the batched run when its files are present beside it; they are kept in the project folder, not in this repository.
- `raw/<scorer>/2010Q1_2026Q4.csv` — each pass as written by its scorer
- `prompts/` — the template and the prompt as given

The Year column in the quarterly files holds the quarter label (for example `2010Q1`), as in the Ukraine run.

## Results in brief
- 544 rows, NA: none. No scorer used NA anywhere.
- System mean Node Value, annual mean of quarters: 2010 12.8, 2011 12.1, 2012 12.2, 2013 12.8, 2014 12.3, 2015 12.1, 2016 12.3, 2017 12.5, 2018 12.1, 2019 11.5, 2020 9.0, 2021 11.3, 2022 11.8, 2023 8.0, 2024 7.6, 2025 8.4, 2026 8.9.
- So the 2010s hold a near-level plateau around 12 to 13, a dip in 2020, a recovery in 2021–2022, and a lower level from 2023 on, near 8 to 9.
- Highest quarter 2013Q4 (13.1); lowest 2023Q4 (6.6). No node-quarter is negative.
- Largest quarter steps: 2022Q4→2023Q1 −3.00 (the judicial overhaul crisis; Helm 9.0→2.6, Archive 10.3→6.1, all five scorers −2.4 to −3.7), 2019Q4→2020Q1 −2.65 (COVID-19 plus the third election in a year; Hands 11.4→4.2, Flow 14.8→9.2), 2025Q3→2025Q4 +1.91 (the October 2025 Gaza ceasefire), 2021Q2→2021Q3 +1.47 (the new government after four elections), 2023Q3→2023Q4 −1.47 (the 7 October attack and the war; Hands 9.8→3.8, Flow 11.4→7.6), 2025Q4→2026Q1 −1.38, 2014Q2→2014Q3 −1.33 (the 2014 Gaza war).
- As in the batched run, the scorers put the deepest single break at 2023Q1, the judicial crisis, not at October 2023, which falls a further −1.47 from a level that was already low.
- Node means over the run: Craft 14.4 and Flow 13.0 highest, Helm 7.5 lowest. Helm Q4 values fall to 3.4 in 2019, 3.0 in 2020 and 2.4 in 2023, and sit near 4 to 5 from 2024 to 2026.
- For 2026 the scorers report, from web search, a war with Iran in the first half of the year, a Knesset dissolution in July, an election on 27 October and a new government under Eisenkot sworn in on 10 December. These claims were not checked here.

## Which node split the passes most
- Mean V range by node: Helm 3.20, Archive 2.84, Flow 2.74, Lore 2.70, Shield 2.47, Stewards 2.35, Craft 2.07, Hands 2.07. Helm (the government and its coalition politics) and Archive (courts and the legal order, the centre of the 2023 dispute) split the passes most.
- Overall mean V range 2.56, wider than the batched run (1.99), Ukraine (1.98) and Sweden (1.9). The passes also differ more in overall level: per-scorer mean V runs from 10.09 (y_c1) to 11.59 (y_f4), against 10.56–11.10 in the batched run. Part of the batched run's tightness was probably each batch's shorter span.
- Widest cells: Helm in 2024Q3–2025Q1 (V −0.5 to 6.0), Helm in 2011Q2, Hands in 2020Q1, and Stewards through 2021Q1–Q3 (10.5 to 16.0).

## Steps and the old join quarters
- No batch joins, so no seam line. Median absolute quarter step 0.27; 90th percentile 1.33.
- At the two quarters where the batched run joined, the single-pass series shows no break:
  - 2015Q3→2015Q4: −0.07 (rank 57 of 67), scorers −0.38 to +0.25. The batched run had +1.04 here.
  - 2021Q3→2021Q4: +0.70 (rank 15 of 67), then −0.19. The batched run had +2.38. Three of five scorers rise about 1 point here and two stay flat, and the rise follows the +1.47 of 2021Q3, as the Bennett–Lapid government settles in and passes the first budget since 2018 (November 2021). Read it as part of that recovery, not as an artefact.

## Against the batched run
- **The upward shift is gone.** In the batched run the first batch (2010–2015) sat low against the rest, so the 2016–2026 quarters looked raised. The single-pass run puts 2010–2015 at 12.4 on average, against 11.6 in the batched run, and 2016–2019 at the same level. Mean over the batched run's three spans, single against batched: 2010Q1–2015Q3 12.40 against 11.63; 2015Q4–2021Q3 11.41 against 11.12; 2021Q4–2026Q4 9.11 against 9.45.
- Annual differences (single minus batched): 2010–2015 +0.4 to +1.0; 2016–2021 −0.0 to +0.6; 2022–2026 −0.5 to 0.0. So the change is a lift of the early years and a slight lowering of the late years, which together take out most of the step the joins put in. The 2010s and the 2020s can now be compared directly.
- The shape is otherwise very close: quarterly correlation with the batched series 0.96. The same breaks lead in both (2023Q1, 2020Q1, 2025Q4, 2021Q3, 2023Q4, 2014Q3), and 2023Q4 is the low in both.
- The highest quarter moves from 2021Q4 (13.4, a join quarter) to 2013Q4 (13.1).

## Against the earlier Israel series
Against `data/nations/Israel_v12opt_block1.csv` (annual, 1950–2025) over 2010–2025, using this run's Q4 values: correlation 0.92 (0.80 for the batched run); mean system V 11.2 here against 8.4 there. Both series fall from 2019 and put 2023 lowest, but the older series falls much further (2.7 in 2023, 3.8 in 2024–2025) where this run reads 6.6, 8.2 and 9.4. Compare shapes, not levels.

## Cautions
- Quarterly scoring asks for a finer grain of evidence than the record often holds. Read single-quarter moves of under one point with care.
- The passes disagree more than in most runs, above all on Helm in 2024–2025. Use the envelope file's V range alongside the means.
- 2026 is scored from recent reporting found by web search, and 2026Q4 is incomplete.
- The run scores Israel's institutions only, as set out under "How the society is bounded". It is not a measure of the West Bank or Gaza.
- Status: standalone Claude run. The Q4 annual copy is in `datasets.json` and in `cleaned_datasets/cams_index.json` as "Israel (Claude m5n 2010-2026, Q4)". Not part of `core/data/cams-panel-48.json` or `JUNO_Unified_Dataset.csv`.
