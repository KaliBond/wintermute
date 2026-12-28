# CAMS bound panel: ten societies, 1976 to 2026

Built 29 December 2026 (Sydney) at Kari's request: one bound dataset from ten sets, using only societies whose ENS (ensemble mean) and ENV (envelope) files both cover the last fifty years. The window is 1976 to 2026, yearly, eight nodes per year.

## The ten

All ten come from the same December 2026 design (CAMNATIONSM5N, five separate Claude passes per society, each pass scoring 1800 to 2026 in year order, aggregated with the steps A to F script). Keeping to one design means levels can be compared across the ten.

| Society | Region | Source ENS (cleaned_datasets/) |
|---|---|---|
| USA | North America | USA_ENS_1800_2026_claude_m5n.csv |
| China | East Asia | China_ENS_1800_2026_claude_m5n.csv |
| Vietnam | Southeast Asia | Vietnam_ENS_1800_2026_claude_m5n.csv |
| Australia | Oceania | Australia_ENS_1800_2026_claude_m5n.csv |
| Russia | Eurasia | Russia_ENS_1800_2026_claude_m5n.csv |
| Germany | Western and Central Europe | Germany_ENS_1800_2026_claude_m5n.csv |
| Türkiye | Eastern Mediterranean | Turkiye_ENS_1800_2026_claude_m5n.csv |
| Iran | West Asia | Iran_ENS_1800_2026_claude_m5n_r2.csv (run 2) |
| Egypt | North Africa | Egypt_ENS_1800_2026_claude_m5n.csv |
| South Africa | Southern Africa | SouthAfrica_ENS_1800_2026_claude_m5n.csv |

Each ENV is the matching `_ENV_` file. Why these ten: they are the newest yearly runs of the one design, and they spread across nine regions. Where a society had more than one qualifying run, the December single-design run was used (for Iran, run 2, the newer of the two).

## Which sets qualified and were left out

An inventory of every ENS/ENV pair in `cleaned_datasets/` and `data/nations/` (the pairs listed in `data/ENVELOPE_STATUS.md`) found 88 pairs with every year 1976 to 2026, all eight nodes, no NA in C, K, S or A, and an envelope covering exactly the same rows. They cover about 50 societies. Left out:

- **Same December design, not picked to keep the regional spread:** Afghanistan, Austria, Greece, Lebanon, New Zealand, North Korea, South Korea, Syria (1800 to 2026); Denmark, Iceland, Iraq, Sweden (1880 to 2026); Italy (1861 to 2026); Thailand (1890 to 2026).
- **Revised setup or newer scorer model (Opus 5.6, 27 December):** Ireland, Latvia, Lithuania, Netherlands, Portugal, Spain, Denmark, and the China and Egypt reruns. Their own README says their levels should not be ranked against the December runs, so they are not mixed in here.
- **Older methods (canonical v2.3 `_cleaned`, cam5, camnations5):** Argentina, Cambodia, Chile, Colombia, DR Congo, Ethiopia, France, India, Japan, Laos, Mauritania, Mongolia, Nigeria, Norway, Poland, United Kingdom, Ukraine, plus older series for several of the ten.
- **Not qualifying:** the GDR series (ends 1990), the South and North Vietnam division runs (end 1975), and the quarterly 2010 to 2026 runs (start 2010).

There is no Latin American or South Asian society in the December design, so the panel has none. Argentina, Chile, Colombia and India qualify only from older methods and could be swapped in, with the caveat that their levels come from a different instrument.

## Files

- `CAMS_panel10_1976_2026_ENS.csv`: 4,080 rows (10 societies x 51 years x 8 nodes). Columns `Society, Year, Node, Coherence, Capacity, Stress, Abstraction, Node Value, Bond Strength`. Nodes in the order Helm, Shield, Lore, Stewards, Craft, Hands, Archive, Flow. Raw scores copied unchanged.
- `CAMS_panel10_1976_2026_ENV.csv`: 4,080 rows, the same keys, columns `C_sd, K_sd, S_sd, A_sd, V_range, V_min, V_max, n_eff, NA_rate, bond_n` copied unchanged. This README and every source envelope's own notes follow the data as `#` rows. To load only the data, drop rows whose first field starts with `#`.
- `CAMS_panel10_1976_2026_system_juno_v12.csv`: 510 rows, one per society-year: JUNO v1.2-Final diagnostics (B_mean, lam2, HA_coupling, JUNO_v12, V_mean, V_min, sigma_V, FC2 tiers, attractor basin) plus `V_range_mean`, the mean scorer range over the eight nodes.
- `CAMS_panel10_1976_2026_summary.csv`: per society, mean, minimum and maximum of the system score (V_mean, the mean of the eight Node Values) over 1976 to 2026, with the years of the minimum and maximum, the mean JUNO v1.2 bond (B_mean) and the mean scorer range.
- `checks.txt`: per society, year gaps, NA cells, the Node Value check, the steps at part-file boundaries inside the window, and the three largest year steps.
- `build_panel.py`: rebuilds all of the above from the source files.

## What was recomputed

- **Node Value** was recomputed as C + K - S + 0.5A (one decimal) and checked against the source: every one of the 4,080 rows matches.
- **Bond Strength** is JUNO v1.2-Final (bounded 0 to 1, four decimals), recomputed from the raw scores. The source files store Bond Strength from the older unbounded product formula, which is not comparable with v1.2, so those values are not carried over. The source files keep them.
- Tier 3 of FC2 uses the absolute change in sigma_V greater than 0.5, as in the cams-calc implementation, and is False in 1976 for every society because the window starts there.

## System score, 1976 to 2026

| Society | Mean | Min (year) | Max (year) |
|---|---|---|---|
| Australia | 11.28 | 9.25 (1991) | 12.91 (2004) |
| Germany | 11.26 | 8.57 (2024) | 13.12 (1978) |
| USA | 11.01 | 7.51 (2020) | 13.90 (1997) |
| China | 9.61 | 1.95 (1976) | 11.83 (2017) |
| South Africa | 8.16 | 5.71 (2023) | 10.04 (2004) |
| Vietnam | 7.70 | 2.76 (1979) | 11.12 (2026) |
| Egypt | 7.12 | 2.95 (2012) | 8.41 (1976) |
| Russia | 6.92 | 0.79 (1998) | 11.05 (1976) |
| Türkiye | 5.98 | 2.05 (1979) | 9.28 (2005) |
| Iran | 4.42 | -0.55 (2026) | 7.34 (1976) |

## Gaps, NA and seams in the window

- No year gaps and no NA cells in any of the ten.
- Part-file boundaries inside the window, as V_mean steps ranked among the 50 year steps of that society: two are large and both were already flagged in their source READMEs.
  - **Russia 1999 to 2000, +2.20 (rank 4 of 50).** It sits inside the 1999 to 2001 recovery after the 1998 default, but a re-anchoring effect at the file break cannot be ruled out.
  - **USA 1999 to 2000, -1.18 (rank 8 of 50).** All five passes fall; the source reads it as fitting the dot-com peak and the contested election, again with a file effect not ruled out.
  - The rest are ordinary or small: Vietnam 2000 +0.68 (rank 10, read as genuine in its source), Germany 1985 +0.75 and 2012 +0.60, Iran 2014 +0.74, Türkiye 2010 +0.80, China 2000 +0.46, Iran 1993 -0.29, South Africa 2013 +0.27, Australia 1985 -0.12 and 2012 0.00, Egypt 2000 -0.08, Türkiye 1985 -0.01.
- 2026 is the year in progress at scoring time in every source, so 2026 values are provisional. Several societies drop in 2026 (Iran -2.46, Australia -1.43).
- Society definitions over the window follow each source (for example China is the PRC with Hong Kong from 1997 and Macau from 1999, not Taiwan; Germany is the Federal Republic, with the GDR outside until 1990). See each society's notes in the ENV file.
- The scorers are all Claude models trained on overlapping text, so agreement between passes shows reproducibility, not full independence.
