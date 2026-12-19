# Austria 1800–2026, yearly — CAMNATIONSM5N run (Claude-only scores)

These are one model's reading: every pass was scored by Claude subagents, not by human raters or other models. Treat as a Claude baseline for comparison, not a consensus. Scored 18 December 2026 (UTC).

## Method
- Same design as `germany_1800_2026` and `usa_1800_2026` in `camnations-family/camnationsm5n_claude_2026-12/`. Prompt: CAMS RAW SCORER: COUNTRIES v1.2-OPT, verbatim (the Germany prompt with the country changed), plus one appended section, SOCIETY DEFINITION, which sets out what "Austria" means in each period (below). `prompts/scorer_prompt_1800_2026.txt` holds the full text.
- Five fresh subagents each scored all of 1800–2026 in one continuous context, in year order, writing nine part files; `raw/<id>/1800_2026.csv` joins them (1,816 rows each). No scorer was told it was one of five, none was given a summary of Austrian history, and none could see other CAMS scores. Opaque ids: S1=a_b2, S2=a_d7, S3=a_h4, S4=a_m9, S5=a_s6.
- Part boundaries were placed at 1828, 1853, 1880, 1904, 1926, 1960, 1985 and 2012: away from 2000 and from the big Austrian breaks (1805, 1809, 1848, 1859, 1866–67, 1914, 1918, 1934, 1938, 1945, 1955, 1995), so that the year 2000 and the regime changes all sit inside a part file.
- Web search was allowed by the prompt. All five passes report using it only for 2025–2026 (one pass for 2026 only).
- Pass a_h4 kept its working grid (one line per year, eight groups of four scores) in `raw/a_h4/work/` with the small script that turned it into CSV. The CSV values are the grid values; the grid is kept for provenance.
- Aggregation: `aggregated/aggregate.py` (the Germany script, steps A–F, half-up rounding). `aggregated/seam_check.py` writes `seam_check.txt`.

## How the society is defined over time
The Society column reads "Austria" throughout and the series runs unbroken. What is scored changes with the state. This is a default chosen for this run; other choices are defensible and are noted under Cautions.
- **1800–1917, the Habsburg monarchy as a whole.** The composite monarchy governed from Vienna: the hereditary lands to 1804, the Austrian Empire 1804–1867 (including the Kingdom of Hungary and the Italian crown lands it held in each year), and Austria-Hungary 1867–1918 scored as the Dual Monarchy as a whole (common monarch, army, foreign policy and finances, plus the Austrian and Hungarian governments). Borders as they stood each year (losses of 1805, 1809, 1859 and 1866; Bosnia from 1878/1908), with no adjustment for territorial change. Scorers were told a composite monarchy may genuinely read as divided on Coherence. The French occupations of Vienna in 1805 and 1809 fall under the rule for occupied societies.
- **1918.** Scored at 31 December 1918 as the Republic of German-Austria, the rump state proclaimed on 12 November, after the monarchy dissolved. So 1917→1918 is both the collapse and a change in what is scored.
- **1919–1937.** The Republic of Austria within its post-1919 borders: the First Republic, then from 1933–34 the authoritarian Federal State.
- **1938–1944, the Anschluss years.** The territory and population of Austria inside the German Reich, not the Reich as a whole. Each node is scored on the operative layer in Austria, as for an annexed society: Reich ministries, the Nazi party, Reich military and police where they did the work; Reichsgau and local administration, firms, universities, churches and population where they did.
- **1945–1954.** Four-power Allied occupation, with the Austrian federal government restored in 1945. The rule for occupied societies applies: Allied Commission and occupying forces where they performed a function, Austrian federal, Land and local institutions, firms and population where they did.
- **1955–2026.** The sovereign Second Republic (State Treaty 1955; EU member from 1995).
- 2026 is the year in progress (scored 18 December 2026, evidence to date).

## Files
- `aggregated/austria_1800_2026_block1_ensemble.csv` — Block 1, ensemble mean (C, K, S, A, Node Value, Bond Strength), 1,816 rows
- `aggregated/austria_1800_2026_block2_envelope.csv` — Block 2, envelope (per-dimension SD, V range, n_eff, NA rate, bond_n)
- `aggregated/Austria_ENS_1800_2026_claude_m5n.csv`, `Austria_ENV_1800_2026_claude_m5n.csv` — the same two blocks under the tool-style names used in `cleaned_datasets/`
- Both envelope files (Block 2 here and the `cleaned_datasets/` ENV copy) carry this README as notes below the data: each note line is one quoted cell in the first column that starts with `#`, so the 1,816 data rows above are unchanged. To read the data alone, drop rows whose first field starts with `#` (pandas: `df = df[~df['Society'].str.startswith('#')]`).
- `aggregated/seam_check.txt` — steps at every part boundary, at 2000, at the definition changes, and the largest year steps
- `aggregated/austria_1800_2026_seam.txt` — SEAM line (n/a, no overlaps)
- `raw/<scorer>/` — each pass as written (part files and the joined file)
- `prompts/` — the prompt as given

## Results in brief
- 1,816 rows, NA: none. No pass used NA anywhere.
- System mean Node Value, decade means: 1800s 6.6, 1810s 7.5, 1820s 9.6, 1830s 9.3, 1840s 7.3, 1850s 8.1, 1860s 7.8, 1870s 9.0, 1880s 10.0, 1890s 10.1, 1900s 9.9, 1910s 5.8, 1920s 5.1, 1930s 3.5, 1940s 4.3, 1950s 10.1, 1960s 12.0, 1970s 12.4, 1980s 10.6, 1990s 11.4, 2000s 11.1, 2010s 10.2, 2020s 8.9.
- By period: monarchy to 1866 7.9; Dual Monarchy 1867–1913 9.7; First World War 1914–1918 3.5; interwar republic 1919–1937 4.1; Anschluss years 1938–1944 4.4; occupation 1945–1954 6.6; Second Republic 1955–2026 11.1 (12.0 to 1979, 10.5 since).
- Lowest years: 1918 (0.7), 1945 (0.8), 1944 (1.2), 1848 (1.8), 1934 (1.9), 1917 (2.0). Highest: 1972 (12.6), then 1971, 1976 and 1979 (12.5): the Kreisky years.
- Shape: Napoleonic defeats in 1805 (−4.0) and 1809 (−3.6), recovery after 1814 to a long Metternich plateau of 9.0–9.8 (1818–1843, apart from a dip in 1831), the slide into 1848 (−4.5, the largest step in the run; Helm and Flow negative) and the neo-absolutist recovery (1850 +3.4). Defeats in 1859 (−3.3) and 1866 (−2.3), then the Compromise (1867 +3.1) and a Dual Monarchy plateau of 9.6–10.8 broken by the 1873 crash (−3.0) and the 1897 Badeni crisis (−2.0). The world war takes the system from 8.6 (1913) to 0.7 (1918). The interwar republic never recovers: a high of 6.3 after the Geneva loans and the schilling (1925), then the Creditanstalt crash (1931, 2.2), the civil war and the authoritarian state (1934, 1.9). The 1930s are the lowest decade in the run. After 1945 a steady climb to a 1960–1979 plateau of 11.6–12.6, an easing in 1980–86 (the nationalised-industry crisis and the Waldheim affair; 1986 9.1), a 1990s–2007 band of 10.7–11.8, the 2008–09 crisis (9.3), the 2015 low (8.9), the 2020 pandemic (−2.2, to 8.2) and 2023–24 at 8.6–8.9, with 2025–26 at 9.1–9.3.
- 31 node-years are negative, led by Flow 1921 (−3.2), Flow 1918 and 1945 (−3.1), Flow 1919 (−2.5), Flow 1811 (−2.4, the state bankruptcy), Flow 1931 (−2.4) and Stewards 1945 (−2.4). Flow, the currency and banking node, carries most of Austria's breakdowns.
- Node levels over the whole run: Archive highest (mean Node Value 11.1), then Craft (10.1); Hands lowest (7.6), then Shield (7.7). The bureaucracy and legal continuity read as Austria's steadiest institution across every regime.
- Disagreement: mean V_range 2.01 (Germany 2.43, USA 2.37), lower than the other continuous runs. It is lowest in 1800–1866 (1.69), peaks in 1914–1955 (2.50) and above all in 1938–1944 (4.29). By node over the whole run, **Lore** splits the passes most (mean V_range 2.49), then Archive (2.16), Stewards and Flow (2.09). The widest cells (V range 7.0) are Lore 1938–1942, Stewards 1939–1944 and Archive 1941: the passes read the Anschluss years very differently, some scoring the Reich's coercive and administrative machinery as capable and coherent, others scoring the purge of universities, press and churches and the expropriation of Jewish property as collapse of those nodes in Austria. Outside the war years the widest are Flow 2020 (6.0) and Lore 1914–15 (5.5).
- In the Anschluss years the ensemble puts Helm and Shield high (Shield 9.0–9.8 in 1938–1941) and Lore and Stewards very low (Lore 0.8–2.2): the system mean rises in 1938 (+0.75) only because the passes split, three up and two down.
- Passes: the five system curves correlate 0.95–0.98. Mean V by pass: a_s6 8.4, a_h4 8.6, a_d7 8.7, a_b2 8.9, a_m9 9.0. Repetition of the prior year's four scores: 51–60% of node-years, a little higher than the Germany run (45–50%). All five kept, per the skill.

## Seams
- SEAM line: n_overlap_cells=0 (continuous passes, no overlap to measure).
- **The year 2000: no seam.** 2000 sits inside one part file for every pass. 1999→2000 is −0.44 (rank 100 of 226) and every pass falls a little (−0.25 to −0.69), which fits the ÖVP–FPÖ coalition and the EU-14 measures that year; 2000→2001 is +0.55.
- **Part boundaries are ordinary:** 1828 +0.03, 1853 −0.03, 1880 +0.29, 1904 −0.03, 1926 −0.11, 1960 +0.30, 2012 +0.03 (ranks 126–212; median absolute year step 0.38, 90th percentile 1.70).
- **1985 boundary: probably genuine.** 1984→1985 is −0.72 (rank 62). Four passes fall (−0.5 to −1.4) and one rises (+0.1). The fall is in Stewards (−3.4) and Craft (−2.6), which fits the 1985 losses of the nationalised steel group and the end of the state-industry model, and 1986 falls further (−0.5, Lore, the Waldheim affair) inside the same part file. Flagged, not corrected.
- **Definition changes.** 1917→1918 −1.4 and 1918→1919 +1.5 (empire to rump republic), 1937→1938 +0.75 (republic to annexed territory, passes split), 1944→1945 −0.3 (passes split) and 1945→1946 +2.3 (rank 12), 1954→1955 +0.8. Each is both a historical event and a change in what is scored; read their size as partly definitional.

## Cautions
- 1800–1917 scores the whole Habsburg monarchy, Hungary included. A reader who wants only the Austrian half (Cisleithania) after 1867 should treat this series as wider than that. The Hungarian half's institutions are inside the scores.
- 1938–1944 scores Austria as annexed territory, not the German Reich; the Anschluss years are the least settled reading in the run (V ranges up to 7.0).
- There is no earlier Austria series in `cleaned_datasets/` or `cams_index.json` to compare against; this is the first.
- 2026 is incomplete. Some passes cite figures from 2026 found by web search; those items were not checked here.
- Status: standalone Claude run. Not part of `core/data/cams-panel-48.json` or `JUNO_Unified_Dataset.csv`.
