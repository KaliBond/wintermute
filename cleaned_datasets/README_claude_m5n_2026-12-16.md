# Claude-only CAMNATIONSM5N runs added 16 Dec 2026

These eight series were scored by Claude alone: five independent Claude (Opus 5.5) passes per country, each in a fresh context, using the camnationsm5n skill and the CAMS RAW SCORER: COUNTRIES v1.2-OPT prompt verbatim. They are one model's reading of the historical record, not a consensus of human raters or of several models. Treat them as a Claude baseline to compare against the other runs for the same country.

The ENS file is the ensemble mean (Block 1) and the ENV file is the envelope across the five passes (Block 2). Both are copied unchanged from the scoring output; only the file names changed. `ingest_dec2026_societies.py` adds each ENS file to `cams_index.json` as its own labelled entry, beside any older series for the same country.

Full provenance for each run (README, the five raw passes, prompts, aggregation scripts and seam checks) is in `camnations-family/camnationsm5n_claude_2026-12/`.

| Tool entry | ENS file | ENV file | Scored (UTC) | How the years were run |
|---|---|---|---|---|
| Sweden (Claude m5n 1880-2026) | Sweden_ENS_1880_2026_claude_m5n.csv | Sweden_ENV_1880_2026_claude_m5n.csv | 15–16 Dec 2026 | Version 2. 1880–1999 in 25-year batches with one overlap year; 2000–2026 re-scored as one batch |
| Denmark (Claude m5n 1880-2026) | Denmark_ENS_1880_2026_claude_m5n.csv | Denmark_ENV_1880_2026_claude_m5n.csv | 16 Dec 2026 | Each pass scored all years in one continuous run |
| Iceland (Claude m5n 1880-2026) | Iceland_ENS_1880_2026_claude_m5n.csv | Iceland_ENV_1880_2026_claude_m5n.csv | 16 Dec 2026 | One continuous run per pass |
| Iceland (Claude m5n 1990-2026) | Iceland_ENS_1990_2026_claude_m5n.csv | Iceland_ENV_1990_2026_claude_m5n.csv | 16 Dec 2026 | One continuous run per pass; earlier run, superseded by 1880–2026 |
| Estonia (Claude m5n 1950-2025) | Estonia_ENS_1950_2025_claude_m5n.csv | Estonia_ENV_1950_2025_claude_m5n.csv | 16 Dec 2026 | One continuous run per pass |
| Iran (Claude m5n 1880-2026) | Iran_ENS_1880_2026_claude_m5n.csv | Iran_ENV_1880_2026_claude_m5n.csv | 15–16 Dec 2026 | Six overlapping year batches; later batch kept at each overlap |
| Iraq (Claude m5n 1880-2026) | Iraq_ENS_1880_2026_claude_m5n.csv | Iraq_ENV_1880_2026_claude_m5n.csv | 15–16 Dec 2026 | Six overlapping year batches; later batch kept at each overlap |
| Thailand (Claude m5n 1890-2026) | Thailand_ENS_1890_2026_claude_m5n.csv | Thailand_ENV_1890_2026_claude_m5n.csv | 15–16 Dec 2026 | Six overlapping year batches; later batch kept at each overlap |

## Read before citing

- **Sweden, batch seam.** The first version had a +3.2 step at 2004 where two batches met; it was a batch artefact. Version 2 (used here) re-scored 2000–2026 in one batch, which removed it. A smaller +1.4 step remains from 1999 to 2000 at the new join. 2000 was the top of the IT boom, so part of that step may be real; how much is not known.
- **Iran, Iraq and Thailand, batch seams.** These were scored in six overlapping year batches, so there may be small breaks where batches meet. The scoring chat reported a mean overlap difference of 0.56 for Iran and 0.68 for Thailand.
- **Thailand, NA cells.** 1915 (Stewards, Craft) and 1916 (Stewards) are NA in the ENS file. The index needs all eight nodes with numbers in every year, so 1915 and 1916 are left out of the Thailand index entry; the CSV keeps them.
- **Denmark.** One pass left 2026 NA for Lore, Stewards, Hands and Archive (the year in progress); those four cells average the other four passes. One pass (d_v6) sits low throughout, mostly on Stewards and Flow after 2008, and was kept as the method says.
- **Iceland.** 1880–1918 is scored on the operative institutional layer under Danish rule. One pass (j_e8) sits high throughout. The 1929→1930 drop falls at a part-file boundary, but all five passes fall and the fall deepens in 1931, so it reads as the depression, not a seam. The 1990–2026 run tracks the 1880–2026 run closely (correlation 0.99) and sits about 0.8 lower; it is kept as a separate entry for comparison.
- **Estonia across 1991.** 1950–1991 is the Estonian SSR. The scored society is Estonia throughout, with no break in the series. For the Soviet years each node is scored on the operative institutional layer performing that function in Estonia (for example Union and republic organs for Helm and Shield, local population and enterprises for Hands and Craft). 1991 is scored as a transition, not an automatic crisis. Read levels across 1991 with care: before it, Helm and Shield measure institutions directed largely from Moscow; after it, Estonia's own state. No cell is NA, which on a contested case may reflect a narrow body of sources rather than confidence. The 1999→2000 part-file boundary shows a +1.1 rise; it is flagged in the run's README and was not corrected.
- **Not in the 48-society panel.** These entries are in the Explorer-family tools' index and in `datasets.json` only. `core/data/cams-panel-48.json` is unchanged.
