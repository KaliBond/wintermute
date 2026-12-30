# Denmark 1880–2026 — CAMNATIONSM5N run (Claude-only scores)

These are one model's reading: every pass was scored by Claude (Opus 5.5) subagents, not by human raters or other models. Treat as a Claude baseline for comparison, not a consensus.

## Method
- Skill: camnationsm5n, scorer prompt CAMS RAW SCORER: COUNTRIES v1.2-OPT, verbatim (prompts/scorer_prompt_1880_2026.txt; the Sweden prompt with country and years changed).
- Change from Sweden, to avoid batch seams: each of the five scorers scored all of 1880–2026 in ONE continuous context, in year order, so every year is anchored on the year before it. Output was written as six part files (1880–1904, 1905–1929, 1930–1954, 1955–1979, 1980–2004, 2005–2026) only because it is long; raw/<id>/1880_2026.csv joins them.
- 5 fresh subagent contexts. None was told it was one of five. Scorer ids are opaque: S1=d_f3, S2=d_n7, S3=d_c5, S4=d_j2, S5=d_v6.
- Aggregation: steps A–F of the skill's aggregation prompt, run as aggregated/aggregate.py (same code as Sweden's aggregate_v2.py, half-up rounding). With no overlap years, Step A and the SEAM statistic have nothing to measure; aggregated/seam_check.txt tests the part boundaries instead.

## Files
- aggregated/denmark_1880_2026_block1_ensemble.csv — Block 1
- aggregated/denmark_1880_2026_block2_envelope.csv — Block 2
- aggregated/seam_check.txt — boundary step test and the largest year-on-year steps
- aggregated/denmark_1880_2026_seam.txt — SEAM line (n/a, no overlaps)
- raw/<scorer>/ — each pass as written (part files and the joined file)

## Results in brief
- 5880 rows. NA: 16 cells, all from d_f3 for 2026 (Lore, Stewards, Hands, Archive; the year in progress). Those four node-years have n_eff 4; means still computed (≥3 rule).
- System mean Node Value: low 1944 (3.4, occupation), high 2002 (12.6). Big moves: 1940 −4.1 (occupation), 1943 −2.0 (end of the cooperation policy), 1945 +3.4 (liberation), 1908 −1.7 (Alberti scandal), 1917–22 (war shortages, 1920 Easter Crisis, 1922 Landmandsbanken), 1931–32 depression, 1973–74 (oil shock, landslide election), 1994 +1.5 recovery, 2008 −1.4 (banking crisis: Stewards and Flow).
- Seams: none. Every part-boundary step is small (|ensemble step| ≤ 0.25; ranks 72–133 of 146 steps) and the five scorers' boundary steps go both ways.
- Disagreement is wider than Sweden's (mean V_range 2.9 vs 1.9). Most of it is one pass: d_v6 sits low for the whole run (mean V 9.1 vs 10.2–11.0 for the others), most of all for Stewards and Flow after 2008. Dropping d_v6 would raise the ensemble about 0.3 on average (0.4 after 1946, up to 0.66 in 2020). Kept in, per the skill.
- Trade-off of the continuous design: it removes batch seams, but a scorer's own level is never re-anchored, so a persistent per-pass offset shows up as spread instead of as a step. Batched Sweden and continuous Denmark levels are therefore not strictly comparable; shapes are.
