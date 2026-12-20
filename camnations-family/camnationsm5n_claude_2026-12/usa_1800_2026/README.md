# USA 1800–2026 — CAMNATIONSM5N run (Claude-only scores)

These are one model's reading: every pass was scored by Claude (Opus 5.5) subagents, not by human raters or other models. Treat as a Claude baseline for comparison, not a consensus.

## Method
- Same design as denmark_1880_2026, iceland_1880_2026 and estonia_1950_2025. Prompt: CAMS RAW SCORER: COUNTRIES v1.2-OPT, verbatim (prompts/scorer_prompt_1800_2026.txt; the Estonia prompt with country and years changed).
- Each of five fresh subagents scored all of 1800–2026 in one continuous context, in year order, writing nine part files (1800–1824, 1825–1849, 1850–1874, 1875–1899, 1900–1924, 1925–1949, 1950–1974, 1975–1999, 2000–2026); raw/<id>/1800_2026.csv joins them (1816 rows each). No scorer was told it was one of five, and none was given a summary of US history. Opaque ids: S1=u_b4, S2=u_g8, S3=u_m2, S4=u_r6, S5=u_x9.
- Aggregation: aggregated/aggregate.py (the Denmark script, steps A–F, half-up rounding). aggregated/seam_check.txt tests the part boundaries.

## How the society is defined over time
- The scored society is the United States: the federal polity and the territory and population under its sovereignty as it stood at 31 December of each year. The Society column reads "USA" throughout and the series runs unbroken while the territory grows (Louisiana Purchase 1803, Florida 1819, Texas 1845, Oregon 1846, the Mexican Cession 1848, Alaska 1867, Hawaii 1898, and so on). No adjustment is made for territorial change. This was the only note added outside the verbatim prompt.
- Civil War, 1861–1865: scorers were told to apply the instrument's own SPECIAL CASES rule for fragmented or contested polities, which says to score the dominant or most institutionally coherent actor performing each function. In practice that is the Union. So the war years mostly describe Union institutions under mobilisation, not the whole pre-war country: the system value bottoms in the secession winter (1860 and 1861, 4.6) and then rises through the war (1862 +1.8, 1864 8.0) as Union Helm, Shield and Flow build capacity. Read 1861–1865 levels with that in mind. Reconstruction (1865–1877) shows the widest disagreement in the run, on Stewards (V_range 7.0 in 1865–66): the passes read the destruction of slave-based planter wealth very differently.
- Native nations, and peoples in territories before statehood, are inside the polity only as far as the federal institutions reached them; the instrument scores institutional function, so their own polities are not scored here.
- 2026 is the year in progress at the scorers' knowledge cutoff; it is scored only from evidence through mid-2026, per the prompt's TIME CONVENTION.

## Files
- aggregated/usa_1800_2026_block1_ensemble.csv — Block 1 (ensemble C, K, S, A, Node Value, Bond Strength)
- aggregated/usa_1800_2026_block2_envelope.csv — Block 2 (spread between the five passes)
- aggregated/seam_check.txt — boundary step test and largest year steps
- aggregated/usa_1800_2026_seam.txt — SEAM line (n/a, no overlaps)
- raw/<scorer>/ — each pass as written (part files and the joined file)

## Results in brief
- 1816 rows. NA: 20 raw cells, all in 2026 (u_x9: Lore; u_r6: Lore, Stewards, Craft, Hands). In the ensemble no cell is NA; 2026 Lore rests on 3 passes and 2026 Stewards, Craft and Hands on 4 (≥3 rule).
- System mean Node Value: low 1814 (3.9, War of 1812, Washington burned), high 1955–56 and 1964 (14.2). Decade means: 1800s 8.0, 1810s 7.1, 1820s 8.8, 1830s 7.3, 1840s 7.5, 1850s 7.7, 1860s 6.9, 1870s 7.8, 1880s 10.0, 1890s 9.1, 1900s 11.6, 1910s 11.2, 1920s 11.0, 1930s 8.4, 1940s 12.4, 1950s 13.3, 1960s 13.0, 1970s 10.1, 1980s 11.2, 1990s 12.6, 2000s 11.2, 2010s 10.7, 2020s 9.1.
- Shape: the nineteenth century runs low (7–9) and is punctuated by financial panics, each led by Stewards and Flow: 1819 −2.3, 1837 −2.2 (trough 1841, 5.4), 1857 −2.2, 1873 −2.5, 1893 −2.6. A step up to ~10 after 1879, then a long plateau of 11–12 from 1900 to 1928. Depression: 1929 −2.0 (Stewards −6.0, Flow −6.8), trough 1932 (4.6), 1933 +3.2 (Helm +8.8, the New Deal start). Wartime and post-war high 1942–1966 (11.7–14.2), the run's peak. Decline 1967–1980: 1968 −1.8, 1973 −2.1 (Helm −6.6, Watergate and the oil shock), low 1980 (8.8). Recovery to a second high in 1996–1999 (13.2–13.9). Then a slow slide: 2008 −2.2 (Stewards −5.5, Flow −6.8), 2020 −3.0 (Hands −7.6, pandemic), 2025 −2.1 (Flow −4.6, Archive −3.5, Hands −2.6), 2026 8.7.
- Largest single steps: 1815 +3.8 (end of the War of 1812, Helm +7.6, Flow +7.8), 1933 +3.2, 2020 −3.0, 1893 −2.6, 1873 −2.5, 1897 +2.3, 1819 −2.3, 1837 −2.2, 2008 −2.2, 1857 −2.2, 1919 −2.1 (Helm −7.7, Wilson's collapse and the treaty fight), 2025 −2.1.
- Seams: six of eight part boundaries are ordinary steps (ranks 100–213 of 226). 1949→1950 (−0.76, rank 70) is driven by Shield −3.0 and Lore −2.3, which fits the Korean War and the Red Scare, so it reads as genuine. 1999→2000 is larger (−1.17, rank 39): all five passes fall (−0.75 to −2.12), led by Helm, Stewards, Archive and Flow, which fits the dot-com peak and the contested 2000 election, and Stewards and Flow keep falling in 2001 inside the same file. A re-anchoring effect at the file break cannot be ruled out, most of all for u_r6 (−2.12). Flagged, not corrected.
- Disagreement: mean V_range 2.37 (Estonia 2.49, Iceland 2.7, Denmark 2.9), so the tightest of the continuous runs. Unlike Iceland and Estonia it does not grow over time: 2.35 for 1800–1860, 2.69 for the Civil War, 2.46 for 1866–1913, 2.45 for 1914–1945, 2.33 for 1946–1990, 2.21 for 1991–2026. Widest node Hands (2.86), then Lore (2.62); tightest Flow (1.96) and Craft (2.09). Widest cells: Stewards 1865–68 (6–7), Stewards 1842 (6), Helm 1925–28 and 1905 (5.5), Lore 1898 and Hands 1866 (5.5).
- Passes: the five system curves correlate 0.92–0.98 with each other. No outlier pass: mean V 9.67–10.14. u_m2 sits slightly high (Lore +1.2, Stewards +1.1, Hands +0.5 over the mean of the others) and repeats the prior year's scores most often (66% of node-years unchanged, the same rate as Denmark's passes; the others 33–54%). u_r6 scores Hands higher (8.5 vs 6.8–7.8) and Craft lower. Dropping any one pass moves the ensemble by 0.07 or less on average. All kept, per the skill.
- Node levels over the whole run: Craft highest (mean Node Value 12.5), then Archive (10.9) and Flow (10.6); Hands lowest (7.4), then Helm (8.6) and Lore (8.7).

## Model interpretations
- `interpretations/README.md` — model-attributed narrative and visual readings of the shared trajectory. These are interpretive overlays, not new scores or a multi-model consensus. The first contribution is Kimi's Zeitgeist narrative, panoramic triptych, and canonical evidence plots. Other models' interpretations will be added separately.
