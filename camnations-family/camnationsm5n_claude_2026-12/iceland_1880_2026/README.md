# Iceland 1880–2026 — CAMNATIONSM5N run (Claude-only scores)

These are one model's reading: every pass was scored by Claude (Opus 5.5) subagents, not by human raters or other models. Treat as a Claude baseline for comparison, not a consensus.

## Method
- Same design as denmark_1880_2026. Prompt: CAMS RAW SCORER: COUNTRIES v1.2-OPT, verbatim (prompts/scorer_prompt_1880_2026.txt; the Denmark prompt with the country changed). Scorers were reminded to score the operative institutional layer under Danish rule.
- Re-scored whole rather than adding 1880–1989 to the earlier 1990–2026 run, because a separate run joined at 1990 would put a re-anchoring seam there. The 1990–2026 run (../iceland_1990_2026) is kept for comparison.
- Each of five fresh subagents scored all of 1880–2026 in one continuous context, in year order, writing six part files (1880–1904 … 2005–2026); raw/<id>/1880_2026.csv joins them. Opaque ids: S1=j_a3, S2=j_h7, S3=j_q5, S4=j_w2, S5=j_e8.
- Aggregation: aggregated/aggregate.py (Denmark's script, steps A–F, half-up rounding). aggregated/seam_check.txt tests the part boundaries.

## Files
- aggregated/iceland_1880_2026_block1_ensemble.csv — Block 1
- aggregated/iceland_1880_2026_block2_envelope.csv — Block 2
- aggregated/seam_check.txt — boundary step test and largest year steps
- aggregated/iceland_1880_2026_seam.txt — SEAM line (n/a, no overlaps)
- raw/<scorer>/ — each pass as written (part files and the joined file)

## Results in brief
- 1176 rows, NA: none.
- System mean Node Value: low 1882 (4.4), high 1999–2000 (13.3). Decade means rise from 5.3 (1880s) to 9.0 (1920s), dip to 7.6 (1930s), then 9.6 (1940s–50s), 11.3 (1960s), 12.4 (1990s), 10.3 (2010s), 11.2 (2020s).
- Largest steps: 2008 −6.3 (banking collapse; Stewards −1.4, Flow −1.8, Helm 2.9), 1967 −2.1, 1931 −2.0 and 1930 −1.1 (depression), 1944 +1.9 (republic), 1919 +1.8 (after a 1918 dip to 6.8; sovereignty took effect 1 Dec 1918), 1990 +1.4, 2010 +1.35.
- Seams: none. Four part boundaries are ordinary steps (ranks 48–138 of 146). 1929→1930 is larger (−1.14, rank 9) but all five passes fall, and the fall deepens in 1931 inside the same part file, so it reads as the depression, not a seam.
- Disagreement: mean V_range 2.7 (Denmark 2.9). It grows over time: 1.8 before 1918, 3.2 after 1990. Widest node is Lore (3.45), most of all 2008–2010 and 2014–2026. Pass j_e8 sits high throughout (mean V 10.4 vs 8.6–9.4; after 1990, 12.7 vs 10.3–11.3), most of all on Lore. Dropping it would lower the ensemble about 0.26. Kept in, per the skill.
- Against the separate 1990–2026 run: correlation 0.99 over 1990–2026; this run sits 0.8 higher on average (11.3 vs 10.5), partly from j_e8. Shapes agree; levels differ, as expected from separate continuous runs.
