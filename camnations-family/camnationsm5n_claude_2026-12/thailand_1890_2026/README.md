# Thailand 1890–2026 — Claude-only CAMS run (batch method)

Scored by Claude (Opus 5.5) with the camnationsm5n skill and the CAMS RAW SCORER:
COUNTRIES v1.2-OPT prompt, in Kari's claude.ai chat "Thailand 1890 to 2926 score"
(Iran, Iraq and Thailand were all run there, 15–16 Dec 2026, UTC). No human scorer took part.

## How the years were run
Five independent scoring passes. Each pass covered the years in six overlapping
batches, not one continuous run. Where batches overlap, the later batch's score is
kept. A node-year mean needs at least three of the five passes; fewer gives NA.

## Files
- `aggregated/thailand_1890_2026_block1_ensemble.csv` — Block 1, ensemble mean (C, K, S, A, Node Value, Bond Strength)
- `aggregated/thailand_1890_2026_block2_envelope.csv` — Block 2, envelope (per-dimension SD, V range, n_eff, NA rate)
- `aggregated/agg.py` — the script that built the two blocks from the five passes

The raw per-pass batch files stayed in that chat and are not copied here.

## Read before citing
- Batch seams: years at batch boundaries can step because a new batch started, not
  because anything happened. Check Block 2 and the year-on-year jumps at the overlaps.
- The chat reported a mean overlap difference of about 0.68 between batches.
- 12 cells are NA (1915 Stewards and Craft, 1916 Stewards). The tools' index needs all
  eight nodes, so 1915 and 1916 are left out of the index; the CSVs keep them.
- These files match the copies Kari uploaded on 16 Dec 2026 row for row.
- In the tools this run is the index entry "Thailand (Claude m5n 1890-2026)". It is not
  part of the shared 48-society panel.
