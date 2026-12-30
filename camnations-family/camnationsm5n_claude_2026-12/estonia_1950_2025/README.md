# Estonia 1950–2025 — CAMNATIONSM5N run (Claude-only scores)

These are one model's reading: every pass was scored by Claude (Opus 5.5) subagents, not by human raters or other models. Treat as a Claude baseline for comparison, not a consensus.

## Method
- Same design as denmark_1880_2026 and iceland_1880_2026. Prompt: CAMS RAW SCORER: COUNTRIES v1.2-OPT, verbatim (prompts/scorer_prompt_1950_2025.txt; the Iceland prompt with country and years changed).
- Each of five fresh subagents scored all of 1950–2025 in one continuous context, in year order, writing three part files (1950–1974, 1975–1999, 2000–2025); raw/<id>/1950_2025.csv joins them. No scorer was told it was one of five, and none was given a summary of Estonian history. Opaque ids: S1=e_k4, S2=e_p9, S3=e_d2, S4=e_t6, S5=e_x3.
- Aggregation: aggregated/aggregate.py (the Iceland script, steps A–F, half-up rounding). aggregated/seam_check.txt tests the part boundaries.

## The society across 1991
- 1950–1991 is the Estonian SSR under Soviet rule; independence was restored on 20 August 1991.
- The scored society is Estonia, its territory and population, for every year, so the Society column reads "Estonia" throughout and the series runs on through 1991 with no break.
- For the Soviet years scorers were told to apply the instrument's own rule for occupied societies: score the operative institutional layer performing each function in Estonia. That layer can differ by node (for example Union and republic organs for Helm and Shield, the local population and enterprises for Hands and Craft). This was the only note added outside the verbatim prompt.
- 1991 is scored as a transition under the rubric's TRANSITIONS rule, not as an automatic crisis, and each year is anchored on 31 December of the year before, so 1992 is scored against the end-1991 state. Values for 1991 describe the state at 31 December 1991.
- Read levels across 1991 with care: before it, Helm and Shield measure institutions directed largely from Moscow; after it, Estonia's own state. The series compares how well each function was performed in Estonia, not the same institutions.
- No cell was scored NA, so the evidence gate passed everywhere, Soviet years included. The skill's caution applies: low NA with tight spread on a contested case can reflect a corpus drawn from few vantages (Soviet official statistics, Western and émigré accounts) rather than true confidence.

## Files
- aggregated/estonia_1950_2025_block1_ensemble.csv — Block 1 (with Node Value and Bond Strength)
- aggregated/estonia_1950_2025_block2_envelope.csv — Block 2
- aggregated/seam_check.txt — boundary step test and largest year steps
- aggregated/estonia_1950_2025_seam.txt — SEAM line (n/a, no overlaps)
- raw/<scorer>/ — each pass as written (part files and the joined file)

## Results in brief
- 608 rows, NA: none.
- System mean Node Value: low 1991 (3.5), high 2017 (12.7). Decade means: 1950s 7.5, 1960s 10.5, 1970s 10.7, 1980s 8.4, 1990s 7.0, 2000s 11.2, 2010s 12.0, 2020s 10.7.
- Shape: 1950 starts low (5.0) and climbs through the 1950s (1953 flat overall, with Helm −1.0 and Shield −1.6; 1954 +1.2, led by Helm and Shield; 1957 +1.3). A Soviet-era plateau near 11 in 1966–1976, then a slow decline from 1977 that steepens 1987–1991 (1988 −0.6 with Lore +2.1, 1989 −1.1, 1990 −1.8). Trough 1990–1992. Recovery 1993 +1.6 and 1994 +1.5 (Flow up in 1992–93; Shield +3.7 in 1994). Rise to 12.5 in 2004 (+0.9; Shield +2.0, Helm +1.4). 2007 −1.3 (Lore −2.8, Shield −2.1), 2008 −0.4, 2009 −1.85 (Hands −5.2, Craft −2.6), 2010 +1.65, 2011 +1.4. A second high 2013–2018 (12.2–12.7), then easing: 2019 −0.9, 2022 −1.0 (Flow −3.2, Craft −2.2, Hands −2.0), 2024 10.0, 2025 10.3.
- Seams: the 1974→1975 boundary is an ordinary step (−0.21, rank 51 of 75). The 1999→2000 boundary is large (+1.11, rank 10); all five passes rise (+0.69 to +1.81), led by Flow, Craft and Stewards, and the rise continues within the same part file through 2004. That fits recovery from the 1999 recession, but a re-anchoring effect at the file break cannot be ruled out, most of all for e_p9 (+1.81). Flagged, not corrected.
- Disagreement: mean V_range 2.49 (Iceland 2.7, Denmark 2.9). It grows over time: 2.30 for 1950–1987, 2.58 for 1988–1994, 2.70 for 1995–2025. Widest nodes Craft (3.24) and Lore (2.93); tightest Archive (1.97) and Shield (1.99). Widest cells: Craft 2022 (6.5), Craft 2008 (5.5), Craft and Flow 1989 (5.0), Lore 2006–07 and 2016–20 (5.0).
- Passes: e_t6 sits high (mean V 10.4 vs 9.1–9.8), most of all on Craft (+1.6), Lore and Hands (+1.0); e_d2 sits low (9.1), most of all on Craft (−1.4) and Lore (−1.2). Dropping e_t6 would lower the ensemble 0.18 on average; dropping e_d2 would raise it 0.15. Neither is as far apart as Iceland's j_e8. All kept, per the skill.
