# North and South compared: Vietnam 1954-1975 and Korea 1945-2026

A side-by-side reading of the four CAMNATIONSM5N runs scored on 25 December 2026 for the two divided countries, built on 26 December 2026. The runs are in `camnations-family/camnationsm5n_claude_2026-12/`: `north_vietnam_1945_1975`, `south_vietnam_1954_1975`, `north_korea_1945_2026` and `south_korea_1945_2026` (PRs 193, 192, 195 and 194). Nothing in those runs is changed here.

## Method
- Inputs: the ensemble means of raw Coherence, Capacity, Stress and Abstraction in each run's `aggregated/*_block1_ensemble.csv`. No run has an NA cell.
- Node Value is recomputed as C + K - S + 0.5A. It matches the stored Node Values exactly.
- Bonds. The stored Bond Strength in all four runs is the older product formula, mean over j of (0.6 Ci Cj + 0.4 Ai Aj) x exp(-(Si+Sj)/20), which is unbounded (2 to 29 in these runs). It is not JUNO v1.2. Every bond and system diagnostic here is recomputed with JUNO v1.2-Final: q = (0.6C + 0.4A)/10, Bij = sqrt(qi qj) x 2^(-(Si+Sj)/10), Bond Strength = mean of the seven Bij, then B_mean, lam2, HA_coupling, JUNO_v12, sigma_V, the FC2 tiers and the 5-basin attractor. The node files keep both bond columns.
- The band in each chart is the lowest and highest system mean Node Value among the five passes, from each run's raw pass files.
- Period labels. Vietnam: 1946-53 war with France, 1955-59 two states, 1960-64 insurgency, 1965-72 US combat war, 1973-74 after the Paris Agreement, 1975 end. Korea: 1945-47 occupation zones, 1948-49 two states, 1950-53 Korean War, then 1954-60, 1961-79, 1980-90, 1991-99, 2000-11, 2012-26.

## Files
- `vietnam_system_aligned.csv`, `korea_system_aligned.csv`: one row per year, North (`_N`) and South (`_S`) side by side, with period label and North minus South gaps.
- `vietnam_nodes_aligned.csv`, `korea_nodes_aligned.csv`: one row per year and node, with raw means, Node Value, both bond values, and North minus South gaps for every dimension.
- `vietnam_north_south_comparison.png`, `korea_north_south_comparison.png`: system Node Value with the pass band, JUNO v1.2 system bond, and a node-by-year heatmap of the gap.
- `divcmp.py`, `analyse.py`, `chart.py`: run in that order from any folder (`python3 divcmp.py && python3 analyse.py && python3 chart.py`; needs pandas, numpy and matplotlib). They read the four runs from this repository and rewrite the files in this folder.

## Main findings
- **Vietnam, shared years 1954-1975.** The two sides are about level in 1955-59 (gap +0.3 on average), and the South is ahead in 1956 (by 1.6). From 1960 the gap opens. It is widest in 1963-64 and 1973-75 (North ahead by 8.7 in 1974), and narrows in 1967 and 1970-72. Helm and Shield drive the gap; Flow is nearly level. The two series move against each other (r = -0.20).
- **Korea, shared years 1945-2026.** The North leads from 1945 to 1990, by up to 9.0 in 1960. The Korean War pulls both sides down and shrinks the gap to about 2, with Capacity level (mean Capacity gap 0.18 in 1950-53). The lines cross in 1991, and the famine takes the North to 1.2 in 1996-97. Since then the South leads on Craft and Flow by 6 to 9 points, while the North still leads on Helm and Shield, more so after 2012. After 1991 the South falls below the North only in 2016 and 2024, both years of political crisis in the South.
- **What the gap is made of.** In both pairs the North's lead is mainly Coherence (about +1.6 to +2.5 per node over the shared years). Capacity favours South Korea from 1991.

## Cautions
- The two Vietnam runs define their societies differently. North Vietnam scores the DRV alone, with the NLF and PRG excluded. South Vietnam scores the whole southern zone with the NLF and PRG as a rival layer inside it, which under the prompt's contested-polity rule lowers Coherence and raises Stress. Part of the wartime gap comes from this design choice. A matched treatment would be needed before reading the gap as a finding.
- Evidence is thin for North Vietnam, and for North Korea from the 1960s to the 1990s, where passes repeated the previous year for about half of node-years. Close agreement between passes reflects a shared source base, not independent confirmation.
- A closed state leaves less record of its own strain than an open one, so stress in the South is more visible to scorers than stress in the North.
- CAMS Coherence rewards tight coordination of a function. A high Coherence score is not a measure of welfare or consent.
- B_mean is below the JUNO v1.2 threshold of 0.35 in every year for all four societies, so FC2 Tier 2 is on throughout and does not separate the two sides here. Compare B_mean levels instead.
- 2026 is provisional in both Korea runs.
- No CAMN16 Korea series exists in the repository, so none is set beside these.
