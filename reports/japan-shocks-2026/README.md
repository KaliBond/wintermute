# Japan 1850-2026 under One Ruler — report bundle

Compiled 2 December 2026 from the CAMS m5n Japan ensemble (Block 1 means, Block 2 envelope,
1850-2026, annual). The report compares Japan's major physical, economic and strategic shocks on
one scored ruler and positions the present configuration against its nearest historical
analogues. CAMS is used strictly as a comparative and descriptive instrument; no deeper
theoretical claim is required for the findings, and none is made.

## Contents

| File | Role |
|---|---|
| `REPORT.md` | Canonical report (markdown). Figure references resolve after step 3 below. |
| `REPORT.html` | Web page in the house style of the CAMS national report template (rebuilt 5 December 2026); same findings and text as `REPORT.md`, reordered into the template sections. |
| `make_japan_house_figures.py` | Regenerates the six SVG figures on the web page and `japan_shock_locus_delta.csv` / `japan_house_summary.json` from the Block CSVs (run from the repo root). |
| `japan_fig1..6_*.svg` | Figures for the web page: node values, bond strength, scoring dimensions, annual change, system trajectory, analogues. |
| `japan_cams_analysis.py` | Consolidated reproducible analysis: canonical verification, system metrics, episodes, pathology signatures, shock table, analogue search, figures. Inline asserts reproduce every headline number. |
| `japan_shock_comparison.csv` | Table 1 of the report, frozen (twelve shocks, 1904-2020). |
| `japan_analogues.csv` | Full analogue distance table, 1850-2013, four distance definitions. |
| `japan_stress_episodes.csv` | LAPH stress episodes (canonical extraction). |
| `japan_pathology_signatures.csv` | Per-year pathology flags. |
| `japan_praetorian_eras.csv` | Praetorian-flag era comparison (Table 3). |
| `japan_2020shock_recovery.csv` | 2020-26 recovery leaders by node. |
| `japan_block2_vrange_by_decade.csv` | Cross-agent contestation context (Block 2 envelope). |

## Provenance and inputs

Inputs are the m5n ensemble blocks `Japan_CAMS_m5n_1850-2026_block1.csv` (ensemble means,
1,416 rows) and `_block2.csv` (cross-agent envelope), produced by the CAMNATIONSMFIN3 /
KSCORESv1 scoring protocol. They extend the repository's earlier Japan panel
("Japan 1850 2025 (2).csv") to 2026. Keep the input blocks alongside this folder (or pass their
paths as arguments) when reproducing.

## Reproduction

1. Place the two Block CSVs in this folder (or anywhere; pass paths as argv).
2. `python3 japan_cams_analysis.py <block1> <block2> <outdir>` — all asserts must pass.
3. The script regenerates the figures referenced by `REPORT.md`
   (`japan_cams_figure.png`, `japan_analogue_profiles.png`) and the full metric table
   (`japan_cams_metrics.csv`, 177 rows x 30 columns), which is intentionally not committed
   here: it is a deterministic script output, and the API write path for this commit is
   text-only. The rendered PDF copy of the report is likewise produced locally from
   `REPORT.html`.

## Status and limits

Exploratory descriptive report; no predictive gate has been run or is claimed. Single
five-agent scoring ensemble; Block 2 envelope bounds but does not eliminate scorer-class risk.
Fertility figures are external vital statistics (MHLW; Iwasawa & Kaneko 2010; JIL 2026), cited
in the report. The fertility-leading observation is a registered speculation, one society and
one cycle, not a finding.
