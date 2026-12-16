# Iceland 1990–2026 — CAMNATIONSM5N run (Claude-only scores)

These are one model's reading: every pass was scored by Claude (Opus 5.5) subagents, not by human raters or other models. Treat as a Claude baseline for comparison, not a consensus.

## Method
- Same design as denmark_1880_2026. Skill: camnationsm5n, scorer prompt CAMS RAW SCORER: COUNTRIES v1.2-OPT, verbatim (prompts/scorer_prompt_1990_2026.txt; the Denmark prompt with country and start year changed).
- Each of five fresh subagents scored all of 1990–2026 in ONE continuous context, in year order. At 296 rows the output fits one file per scorer (raw/<id>/1990_2026.csv); some passes may have saved it in two writes (1990–2008, 2009–2026), so 2009 is tested as a possible break.
- None was told it was one of five. Scorer ids are opaque: S1=i_k4, S2=i_r8, S3=i_b2, S4=i_t9, S5=i_m6.
- Aggregation: aggregated/aggregate.py (Denmark's script, steps A–F, half-up rounding). No overlap years, so the SEAM statistic is n/a; aggregated/seam_check.txt tests the possible write break and lists the largest year steps.

## Files
- aggregated/iceland_1990_2026_block1_ensemble.csv — Block 1
- aggregated/iceland_1990_2026_block2_envelope.csv — Block 2
- aggregated/seam_check.txt — break test and largest year-on-year steps
- aggregated/iceland_1990_2026_seam.txt — SEAM line (n/a, no overlaps)
- raw/<scorer>/1990_2026.csv — each pass as written

## Results in brief
- 296 rows, NA: none (all five passes scored every cell, 2026 included).
- System mean Node Value: high 1999 (13.1), low 2008 (3.9). 2007→2008 is −6.5, by far the largest step; every pass puts 2008 lowest (3.1–4.4). Stewards and Flow go negative in 2008 (−3.4, −3.3), Helm falls to 1.2. Recovery is steady: 2009 4.7, 2010 6.2, 2013 9.5, back to about 10.5 by 2015. 2020s run 10.0–11.4.
- Decade means: 1990s 11.7, 2000s 10.3, 2010s 9.5, 2020s 10.6.
- Seams: none. The 2008→2009 step (+0.81) is ordinary (rank 12 of 36), and all five passes move the same way there, as expected in the first recovery year.
- Disagreement: mean V_range 2.1 (Denmark 2.9, Sweden 1.9). Per-pass mean V is tight (10.1–10.9), so no single pass sits apart as d_v6 did for Denmark. Widest cells: Lore 2023–24 (V 7.0 to 13.5; i_r8 high, i_b2 low) and Shield 2016–19 (8.5 to 12.5; i_r8 low, i_t9 high). Widest years: 2006–07, the run-up to the crash.
- Against Denmark over the same years: Iceland system V averages 10.5 vs 11.5, correlation 0.62. Denmark's run is continuous from 1880, so compare shapes, not levels.
