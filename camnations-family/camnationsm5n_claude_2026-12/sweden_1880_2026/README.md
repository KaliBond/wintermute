# Sweden 1880–2026 — CAMNATIONSM5N run (Claude-only scores)

These are one model's reading: every pass was scored by Claude (Opus 5.5) subagents, not by human raters or other models. Treat as a Claude baseline for comparison, not a consensus.

## Method
- Skill: camnationsm5n, scorer prompt CAMS RAW SCORER: COUNTRIES v1.2-OPT, verbatim. Defaults: batch_size 25, overlap 1, signature off.
- Batches: 1880–1904, 1904–1929, 1929–1954, 1954–1979, 1979–2004, 2004–2026 (overlap years 1904, 1929, 1954, 1979, 2004).
- 30 fresh subagent contexts (5 scorers x 6 batches). Each saw only its batch's scorer prompt file; none was told it was one of five. Scorer ids in raw/ are opaque: S1=s_q4, S2=s_m8, S3=s_t2, S4=s_h6, S5=s_b9.
- Aggregation: steps A–F of the skill's aggregation prompt, run as aggregated/aggregate.py (rounding half-up; Node Value and Bond Strength computed from the rounded ensemble means). prompts/aggregation_prompt_filled.txt holds the prompt with all five outputs pasted.
- SEAM n_overlap_cells counts scorer x overlap-year x node x dimension cells (5x5x8x4 = 800).

## Files
- aggregated/sweden_1880_2026_block1_ensemble.csv — Block 1
- aggregated/sweden_1880_2026_block2_envelope.csv — Block 2
- aggregated/sweden_1880_2026_seam.txt — SEAM line
- aggregated/seam_cells.csv — every overlap-cell discrepancy
- raw/<scorer>/<batch>.csv — each pass as returned
- prompts/ — the six scorer prompts and the filled aggregation prompt

## Caveats
- NA_rate is 0.00 everywhere: every scorer passed the evidence gate on every node-year. For Sweden (a dense, well-recorded case) this is plausible, but per the skill's corpus-independence warning, low NA plus tight SD is not by itself a confidence signal.
- 2004 seam: all five scorers put the 2004–2026 batch at a higher level than the 1979–2004 batch scored 2004 (system mean V 11.7 in the earlier batch vs 14.7 in the later). The +3.2 step from 2003 to 2004 in Block 1 is therefore at least partly a batch artefact (large seam, small envelope: the skill's "do not cite" quadrant). Stewards and Flow carry most of it.

## Version 2 (16 Dec 2026): 2000–2026 re-scored as one batch
- Five fresh scorer contexts scored 2000–2026 in one unbroken batch (prompts/scorer_prompt_2000_2026_rerun.txt; raw_rerun/). No NA.
- aggregated_v2/ joins 1880–1999 from the original run with 2000–2026 from the re-run (overlap 2000–2004 kept from the re-run, per step A). Re-run ids pair with the originals as S1=r_k3 ... S5=r_z8; the pairing is nominal, since every batch was a fresh context.
- Result: inside the continuous batch, the 2003→2004 system step is −0.1 (was +3.2). The 2004 jump was a batch artefact. 2005–2026 levels agree closely with the original run (mean system V 12.3 vs 12.5).
- A smaller step remains at the new join: 1999→2000 is +1.4 (the re-run's first year, scored without a 1999 anchor). Part may be real (2000 is the IT-boom peak, then 2001 falls 1.1), but it cannot be separated from batch offset. The original 1979–2004 batch scored 2000–2004 about 1.5–2 points lower than the re-run did.
- Use aggregated_v2/ as the current dataset. aggregated/ (v1) is kept for comparison.
