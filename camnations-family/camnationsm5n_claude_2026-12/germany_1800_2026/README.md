# Germany 1800–2026, yearly — CAMNATIONSM5N run (Claude-only scores), with a GDR 1949–1990 side series

These are one model's reading: every pass was scored by Claude subagents, not by human raters or other models. Treat as a Claude baseline for comparison, not a consensus. Scored 17 December 2026 (UTC).

## Method
- Same design as `usa_1800_2026` in `camnations-family/camnationsm5n_claude_2026-12/`. Prompt: CAMS RAW SCORER: COUNTRIES v1.2-OPT, verbatim (the USA prompt with the country changed), plus one appended section, SOCIETY DEFINITION, which sets out what "Germany" means in each period (below). `prompts/scorer_prompt_1800_2026.txt` holds the full text.
- Five fresh subagents each scored all of 1800–2026 in one continuous context, in year order, writing eight part files; `raw/<id>/1800_2026.csv` joins them (1,816 rows each). No scorer was told it was one of five, none was given a summary of German history, and none could see other CAMS scores. Opaque ids: S1=g_c3, S2=g_f6, S3=g_k1, S4=g_q7, S5=g_v2.
- Part boundaries were placed at 1828, 1860, 1886, 1925, 1958, 1985 and 2012: away from 2000 and, as far as possible, away from the big German breaks, so that the year 2000 and the regime changes all sit inside a part file.
- Web search was allowed by the prompt. All five passes report using it only for 2025–2026.
- Aggregation: `aggregated/aggregate.py` (the USA script, steps A–F, half-up rounding, generalised to run either series). `aggregated/seam_check.py` writes `seam_check.txt`.

## How the society is defined over time
The Society column reads "Germany" throughout and the series runs unbroken. What is scored changes with the state:
- **1800–1870, before a nation-state.** The lands and population that formed the German Empire of 1871, taken as one institutional field: the Holy Roman Empire's German territories to 1806, the Confederation of the Rhine and the French-occupied or French-allied states 1806–1813, the German Confederation 1815–1866, the North German Confederation and the southern states 1867–1870. The Habsburg lands are outside the scored society. Scorers applied the prompt's rule for fragmented polities (score the dominant or most coherent actor for each function) and were told that a fragmented field may genuinely read as low Coherence. French control in 1806–1813 falls under the rule for occupied societies. Read pre-1871 levels as a reading of a field of states, not of one state.
- **1871–1944.** The German state as it stood at 31 December each year: the Empire, the Weimar Republic and the National Socialist state, including territory annexed into the Reich. No adjustment for territorial change.
- **1945–1948.** Occupied Germany as a whole, all four zones. The rule for occupied societies applies: Allied military government and the Control Council where they performed a function, German Land and local administrations, firms and population where they did.
- **1949–1989.** The Federal Republic (West Germany, with its ties to West Berlin), chosen as the state with legal continuity into united Germany: unification in 1990 was the GDR's accession to the Federal Republic. The GDR is therefore not in the main series. So that East Germany is not simply dropped, it was scored separately (next section).
- **1990–2026.** The united Federal Republic. 1990 is scored at 31 December 1990, after unification on 3 October, so the five new Länder are inside the 1990 row.
- 2026 is the year in progress (scored 17 December 2026, evidence to date).

## GDR 1949–1990 side series
- Five further fresh subagents (d_a4, d_e9, d_j2, d_n5, d_t8) scored the German Democratic Republic, 1949–1990, with the same v1.2-OPT prompt (`prompts/scorer_prompt_gdr_1949_1990.txt`). They did not see the Germany scores, so the GDR is not anchored on the FRG reading. Society column "GDR". 1990 is scored as the former GDR's institutions, territory and population at 31 December 1990.
- 336 rows, no NA. Mean V_range 2.43. Per-scorer system curves correlate 0.95–0.99; d_a4 sits lowest (mean V 7.8 against 8.9–9.3).
- System mean Node Value: 1949 5.3, 1953 2.7 (the June uprising), 1954 6.5, a rise to 10.3–11.7 in 1963–1976 (peak 1973–74, 11.7; dip in 1970 to 9.6), a slow slide through the 1980s (8.9–10.3), 1988 7.2, **1989 0.5** (the collapse, step −6.7), 1990 4.2.
- Node levels: Shield highest (11.2), then Craft (10.1) and Archive (10.0); Flow (6.6) and Stewards (6.8) lowest, which fits a planned economy with no private asset class.
- Against the FRG over 1949–1990 the GDR runs 1.6 to 4.6 lower by decade (closest in the 1970s), and the two curves correlate only 0.40: they move to different rhythms.

## Files
- `aggregated/germany_1800_2026_block1_ensemble.csv` — Block 1, ensemble mean (C, K, S, A, Node Value, Bond Strength), 1,816 rows
- `aggregated/germany_1800_2026_block2_envelope.csv` — Block 2, envelope (per-dimension SD, V range, n_eff, NA rate, bond_n)
- `cleaned_datasets/Germany_ENS_1800_2026_claude_m5n.csv`, `Germany_ENV_1800_2026_claude_m5n.csv` (repo root) — the same two blocks under tool-style names
- `aggregated/gdr_1949_1990_block1_ensemble.csv`, `gdr_1949_1990_block2_envelope.csv`, with tool-style copies `cleaned_datasets/GDR_ENS_1949_1990_claude_m5n.csv` and `GDR_ENV_1949_1990_claude_m5n.csv`
- Both envelope files for each series (Block 2 here and the `cleaned_datasets/` ENV copy) carry this README as notes below the data, in the form `scripts/add_envelope_notes.py` writes: a `#` break row, then one row per README line whose first field starts with `#` and whose other fields are empty. The 1,816 (Germany) or 336 (GDR) data rows above are unchanged. To read the data alone, skip rows whose first field starts with `#` (pandas: `df = df[~df.iloc[:, 0].astype(str).str.startswith('#')]`).
- `aggregated/seam_check.txt` — steps at every part boundary, at 2000, at the definition changes, and the largest year steps
- `aggregated/germany_1800_2026_seam.txt`, `gdr_1949_1990_seam.txt` — SEAM lines (n/a, no overlaps)
- `raw/<scorer>/` — each Germany pass as written (part files and the joined file); `raw_gdr/<scorer>/1949_1990.csv` — each GDR pass
- `prompts/` — both prompts as given

## Results in brief (Germany)
- 1,816 rows, NA: none. No pass used NA anywhere.
- System mean Node Value, decade means: 1800s 4.7, 1810s 5.5, 1820s 7.7, 1830s 8.3, 1840s 7.5, 1850s 8.5, 1860s 9.8, 1870s 11.0, 1880s 12.5, 1890s 13.1, 1900s 13.6, 1910s 9.3, 1920s 6.9, 1930s 6.7, 1940s 3.9, 1950s 11.5, 1960s 13.0, 1970s 12.5, 1980s 12.3, 1990s 10.7, 2000s 11.4, 2010s 11.5, 2020s 9.3.
- Lowest years: 1945 (−0.9), 1946 (0.6), 1923 (0.7), 1944 (1.3), 1947 (1.4), 1918 and 1806 (1.9). Highest: 1903–04 (13.9) and 1898 (13.8), with 1960 (13.7) close behind.
- Shape: Napoleonic collapse in 1806 (−3.3, Shield and Helm negative), recovery after 1815 and a slow climb through the Zollverein decades, broken by 1848 (−3.0, trough 3.5). A step up with the North German Confederation (1867 +2.2) and the Empire (1871 12.2), then a long plateau of 12.3–13.9 from 1882 to 1913. The world war (1914 −2.5, 1916 −2.5, 1918 −3.9, trough 1.9), the hyperinflation (1923 −3.6, to 0.7) and the stabilisation (1924 +6.3, the largest step in the run). Depression to 1932 (2.0), then 1933 +3.9, a rearmament plateau of 7.4–8.8 in 1934–1940, and collapse to 1945. Currency reform and the Federal Republic: 1948 +2.6, 1949 +3.8. The Wirtschaftswunder high of 12.1–13.7 from 1957 to 1971, a gentle 1970s–80s easing (11.2–13.1), unification 1990 −2.2 and 1991 −1.0 (Stewards, Craft and Hands lead it: the absorption of the eastern economy), a 2006–07 high (12.8–12.9), the 2008 fall (−1.5), and a slide from 2015 (−2.1) to the 2024 low of 8.6, with 2025–26 at 9.5–9.8.
- 33 node-years are negative, led by Flow 1945 (−4.6), Flow 1946 (−4.0), Hands 1945 (−3.3), Helm 1918 (−3.2) and Flow 1923 (−3.1).
- Node levels over the whole run: Archive highest (mean Node Value 11.8), then Craft (11.5) and Flow (10.3); Hands lowest (7.2), then Helm (8.2).
- Disagreement: mean V_range 2.43 (USA 2.37, Estonia 2.49). It peaks in 1914–1948 (3.06) and is lowest after 1990 (2.15). The widest cells are almost all **Lore in the National Socialist years** (1934–1942, V ranges 6.5–8.5, 1940 the widest cell in the run): the passes read the regime's propaganda and university system very differently on Capacity and Coherence. Next widest: Flow 1923 and 1940, Shield 1866, Craft 1932.
- Passes: the five system curves correlate 0.98–0.99. Mean V by pass: g_f6 8.9, g_k1 9.2, g_c3 and g_v2 9.8, g_q7 10.5, so g_q7 reads a little high throughout. Repetition of the prior year's four scores: 45–50% of node-years, the same range as the other continuous runs. All five kept, per the skill.

## Seams
- SEAM line: n_overlap_cells=0 (continuous passes, no overlap to measure).
- **The year 2000: no seam.** 2000 sits inside one part file for every pass. 1999→2000 is +0.64 (rank 75 of 226) and every pass rises a little (+0.44 to +0.81); 2000→2001 is −0.97, led by Lore (−3.0, the PISA shock) and Shield, which fits events. The older `cleaned_datasets/Germany_ENS_1880_2026_cleaned.csv` falls −1.39 at 1999→2000 and recovers in 2001; this run does not reproduce that drop, which supports reading it as a join artefact in the older series.
- **1925 boundary: probably genuine, size uncertain.** 1924→1925 is +2.20 (rank 15). All five passes rise (+1.6 to +2.9) and every node moves up, Stewards (+3.8) and Craft (+3.3) most. That fits Dawes Plan credit and the 1925 recovery after stabilisation, and 1925→1926 is flat (+0.1). But it is the one part boundary with a large step, so some re-anchoring when the new file began cannot be ruled out. Flagged, not corrected. (I placed that boundary badly: the mid-1920s were not a quiet stretch.)
- **Other part boundaries are ordinary:** 1828 +0.03, 1860 +0.55, 1886 +0.14, 1958 +0.01, 1985 +0.75, 2012 +0.60 (ranks 63–219; median absolute year step 0.42, 90th percentile 1.80).
- **Definition changes.** 1945→1946 +1.5, 1948→1949 +3.8 (rank 4) and 1989→1990 −2.2 (rank 16) are each both a historical event and a change in what is scored (occupied Germany to the FRG; FRG to united Germany). The direction fits events in each case (currency reform and the Basic Law; the cost of absorbing the GDR economy), but read the size of these steps as partly definitional.

## Against the earlier Germany series
Against `cleaned_datasets/Germany_ENS_1880_2026_cleaned.csv` over 1880–2026: correlation 0.88, mean system V 10.6 here vs 11.3 there. The largest difference is the National Socialist period: the older series puts 1935–1940 at 13.8–15.1, at or above the Imperial and post-war highs; this run puts it at 7.7–8.8, well below both. The older series also has the 1999→2000 drop noted above. Compare shapes, not levels.

## Cautions
- Pre-1871 values score a field of states under the fragmented-polity rule, not a single state, and 1806–1813 is partly an occupied reading.
- 1949–1989 is West Germany only. For East Germany use the GDR side series; the two are separate societies in that period and should not be averaged.
- Nazi-era Lore is the least settled reading in the run (V ranges up to 8.5).
- 2026 is incomplete. Some passes cite news from autumn 2026 found by web search; those items were not checked here.
- Status: standalone Claude run. Not part of `core/data/cams-panel-48.json` or `JUNO_Unified_Dataset.csv`, Listed in `datasets.json` (family "Claude") and in `cleaned_datasets/cams_index.json` as "Germany (Claude m5n 1800-2026)" and "GDR (Claude m5n 1949-1990)".
