# Japan 1850-2026 under One Ruler

## Comparing physical, economic and strategic shocks with the CAMS instrument

**Kari Freyr McKern, Neural Nations Research**
**Dataset:** Japan CAMS m5n ensemble, Block 1 means and Block 2 envelope, 1850-2026 (annual, 177 society-years)
**Status:** Exploratory descriptive report. No predictive claims are made or implied.
**Compiled:** 2 December 2026

---

## 1. Executive summary

This report puts Japan's modern history, from the bakumatsu crisis to the present, on a single
scored ruler and uses it to compare the country's major shocks: earthquakes and pandemics
(physical and exogenous), financial ruptures (economic), and war and militarisation (strategic).
The instrument is CAMS, the Complex Adaptive Model of Societies, used here strictly as a
comparative and descriptive tool. Nothing in this report depends on any deeper theoretical claim:
the value lies in having one consistent measure across 177 years, against which events of very
different kinds can be placed side by side.

Headline findings:

1. **Recovery lag is a property of the system's state when the shock hits, not of the shock's physical size.** The 1923 Great Kanto earthquake (V-system fall of 3.62 in one year) was followed by full recovery in one year. The 1995 Kobe earthquake (fall of 1.82, half the size) took seventeen years to regain its pre-shock level, because it struck a system already wounded by the 1990 financial rupture.
2. **The 1990 bubble rupture is the only shock in 177 years that has never healed.** Three cyclical recoveries since have each stopped at the same ceiling. The system value plateau that held from the 1960s to the 1980s (mean 15.2) has not been regained in thirty-six years.
3. **Shock type has a consistent anatomical signature.** Physical shocks strike the material nodes (Craft, Hands). Economic shocks strike Flow, or the executive Helm when legitimacy is contested. Strategic shocks strike Shield and Helm. COVID-19 struck everything at once but left Shield untouched, which is one reason it rebounded quickly.
4. **The COVID-19 shock (2020) is scored as the second-largest single-year fall in the record, after 1945.** It exceeds the bubble rupture, the 1973 oil shock and the 1931 financial crisis.
5. **Today's configuration is a post-shock consolidation signature, most closely resembling 2002-2006,** with 1880-81 and 1952-54 as the same family's deeper members. The late-1920s, the standard cautionary comparison, matches the present static profile but fails the trajectory test: it was a high system beginning to slide, whereas Japan now is a system climbing back.
6. **Japan is not praetorian.** The scoring flag for military ascendancy fires, but the magnitude gap to the 1931-45 configuration is an order of magnitude (defence node premium over the executive of +0.35 now, against +4.25 then).
7. **The unmoved variable is the fiscal-demographic interface.** The Stewards node has sat at or near the bottom of the ranking continuously since the late 1990s, through all three recoveries. Abenomics lifted the financial and trade nodes to their best sustained levels in 35 years and did not move it. Fertility, the upstream slow variable, fell to a record low of 1.14 in 2025.

## 2. The instrument, and what it does not claim

CAMS scores a society on eight functions, treated as a descriptive grammar rather than a theory
of natural kinds: **Helm** (executive direction), **Shield** (security and coercion), **Lore**
(shared meaning), **Stewards** (the fiscal and institutional interface between state and economy),
**Craft** (production of knowledge and technique), **Flow** (exchange, trade, finance), **Hands**
(the material and human labour base) and **Archive** (memory and record). Each node is scored per
year on four dimensions: Coherence, Capacity, Stress and Abstraction (0-10). From these readings a
canonical arithmetic derives a node value (V = C + K - S + 0.5A), pairwise bond strengths, and
system metrics: the mean and spread of V, the weakest node, aggregate bond strength, algebraic
connectivity, a memory-resilience index (eta_floor), and the dispersion of node growth rates (omega).

Readers need accept none of the framework's theoretical ambitions to use this report. Three
disciplinary points are stated up front, because they bound every claim made here:

- **The eight nodes are a working grammar, not a proven architecture.** Independent ablation work
  has shown that functionally coarser partitions preserve most crisis-attribution behaviour; the
  eight-function partition is retained as a well-motivated descriptive scheme, and organismic
  language is heuristic only.
- **The metrics are descriptive, not predictive.** No early-warning property is claimed for any
  operator. Spectral connectivity (lambda2) has already failed partial falsification as a universal
  warning signal and is used here only as a consistency measure.
- **The scoring is an ensemble product, not ground truth.** This Japan panel is the mean of a
  five-agent scoring ensemble (Block 1). A companion envelope (Block 2) records the cross-agent
  spread and is used only to judge how contested each year's scoring is.

What remains, once the deeper claims are bracketed, is a comparative instrument with three
practical virtues: it is **consistent** (one rubric applied across 177 years), it is **auditable**
(every figure in this report regenerates from the raw CSVs by a single script with inline
asserts), and it is **indifferent to shock type** (an earthquake, a bank crisis and a lost war are
scored by the same functions, which is precisely what makes them comparable).

## 3. Data and verification

- **Input:** `Japan_CAMS_m5n_1850-2026_block1.csv` (ensemble means, 1,416 rows: 177 years x 8 nodes)
  and `Japan_CAMS_m5n_1850-2026_block2.csv` (cross-agent envelope). The m5n ensemble blocks were
  produced by the CAMNATIONSMFIN3/KSCORESv1 scoring protocol; they are newer than the Japan panel
  previously held in this repository ("Japan 1850 2025 (2).csv") and extend it to 2026.
- **Canonical verification (mandatory):** stored node values were recomputed from raw
  Coherence/Capacity/Stress/Abstraction readings; maximum deviation 3.6e-15, that is, the file is
  canonically computed. All derived quantities in this report were recomputed from the raw
  dimensions, not read from any stored column.
- **Present state definition:** the mean of 2023-2026 (2025 and 2026 are near-identical; the
  present window is a recovery plateau).
- **Analogue search:** all years 1850-2013, ranked by distance to the present state under four
  definitions, each z-scored over the full history: (A) the eight-node V profile; (B) a system
  metrics vector; (C) the full 32-dimension C/K/S/A vector; (D) the V profile plus the preceding
  five-year trajectory (state and direction). Definition D is the primary analogue criterion
  because a lookalike should share the state's texture *and* its momentum.
- **Contestation:** mean cross-agent V spread in 2026 (2.69) sits above the 2020s decade mean
  (2.12) but well inside the historical range; the 2020 shock year itself was scored with
  unusually *low* contestation (1.69), meaning the pandemic drop is an ensemble consensus, not an
  artefact of one agent.

Every table and figure in this report is reproduced by `japan_cams_analysis.py` (this folder),
which recomputes the verification line, all metrics, the episodes, the signatures, the shock table,
the analogue rankings and both figures, and asserts the headline values inline.

## 4. The long arc, 1850-2026

The trajectory (Figure 1) falls into seven regimes:

1. **Bakumatsu crisis (1850-1868).** System value around 3-4, every year
   crisis-flagged, the executive function weakest. A contained collapse: the coercive function
   (Shield) outranked the executive throughout, the classical signature of a state losing its
   monopoly on force.
2. **Meiji climb (1868-1900).** Sustained build to a system value near 14.4 by the 1890s; the
   archive-memory function leads from the 1870s onward.
3. **Taisho plateau and early slide (1900-1930).** A slow decline from 14.2 to 8.8 over three
   decades; the 1918 shock (rice riots, Siberian intervention) carried a Stewards locus, and the
   pre-1918 level was not regained until 1955.
4. **Imperial overreach and collapse (1931-1945).** The financial crisis of 1931 opened a slide
   whose anatomy changed over time: executive-led at first (Helm locus, failure of civilian
   control), material-flow-led at the Pacific war's onset (1941, Flow locus), and finally a
   coercive-system collapse (1945, Shield locus, system value -1.38, weakest node -4.1). 1945 is
   the only freeze in the record: the one year the entire fabric scored at or below zero. The
   Meiji restoration, the country's other total regime change, never approached the freeze band;
   1868 was already a rebound year (+3.11). The difference: 1868 was a handover with memory
   functions intact; 1945 was annihilation of the whole wiring.
5. **The 1955 system (1950-1989).** Recovery to the highest sustained levels in the record
   (1960s-1980s mean 15.2), with Shield paradoxically the *bottom* node through 1950-80: the
   scored fingerprint of the post-war settlement.
6. **Rupture and the lost decades (1990-2011).** The 1990 fall (-4.40) dropped the system to a
   new plateau around 11, interrupted by the 1995 Kobe earthquake and the 2007-09 global
   financial crisis, and closing with the 2011 Tohoku shock (-2.98).
7. **Abenomics elevation, COVID shock, present consolidation (2012-2026).** The 2012 rebound
   (+7.41) is the second-largest single-year rise in the record (after 1946's +8.61). The
   2014-2019 plateau (mean 13.65) was the strongest sustained level since the bubble. COVID-19
   knocked the system back to a texture resembling the 2000s; the present plateau (2023-26 mean
   12.06) sits between the lost-decades level and the 2010s elevation.

**Figure 1. Japan 1850-2026: system value, weakest node, bond structure, resilience index, rate dispersion, and the eight node series.**
![Japan CAMS trajectory, 1850-2026](japan_cams_figure.png)

## 5. Comparing the shocks

Table 1 places twelve major shocks side by side. Columns: the single-year change in system value
(dV mean), rate dispersion omega (desynchronisation), the failure locus (node with the largest
single-year drop, the T-M3 damage convention), and the recovery lag (years until the pre-shock
system value was regained; -1 means not regained by 2026).

**Table 1. Twelve shocks, 1904-2020, on one ruler**

| Year | Event | Type | dV mean | omega | Failure locus | Locus dV | V min | Years to regain |
|---|---|---|---|---|---|---|---|---|
| 1904 | Russo-Japanese war onset | Strategic | -1.95 | 0.67 | Shield | -2.7 | 8.5 | 2 |
| 1918 | WWI aftermath (rice riots, Siberian intervention) | Strategic-economic | -2.77 | 1.47 | Stewards | -5.3 | 7.0 | 37 |
| 1923 | Great Kanto earthquake | Physical | -3.62 | 1.14 | Craft | -4.7 | 3.6 | 1 |
| 1931 | Showa financial crisis | Economic | -3.69 | 2.02 | Helm | -6.0 | 7.0 | 24 |
| 1941 | Pacific war onset | Strategic | -3.45 | 1.87 | Flow | -7.2 | -0.3 | n/a (wartime run) |
| 1945 | Surrender; occupation begins | Strategic | -5.25 | 2.45 | Shield | -10.0 | -4.1 | 1 (vs 1944) |
| 1973 | First oil shock | Economic | -3.86 | 1.63 | Flow | -7.3 | 10.3 | 16 |
| 1990 | Asset bubble rupture | Economic | -4.40 | 2.14 | Flow | -7.2 | 10.2 | never |
| 1995 | Kobe earthquake | Physical | -1.82 | 0.70 | Flow | -3.1 | 8.7 | 17 |
| 2007 | Global financial crisis onset | Economic | -2.85 | 1.61 | Helm | -5.7 | 7.0 | 5 |
| 2011 | Tohoku earthquake / Fukushima | Physical | -2.98 | 1.02 | Hands | -4.4 | 2.5 | 1 |
| 2020 | COVID-19 pandemic | Exogenous systemic | -4.71 | 2.25 | Flow | -8.9 | 6.8 | open (6 yrs, not yet) |

*Sources: all columns computed from `japan_cams_metrics.csv` by `japan_cams_analysis.py`; the frozen table is `japan_shock_comparison.csv`.*

Five comparative observations follow.

### 5.1 Physical shocks: recovery belongs to the system, not the earthquake

The three earthquake columns give the cleanest controlled comparison in the whole record. The
Kanto earthquake of 1923 was by any physical measure one of the worst urban disasters of the
twentieth century, yet the system's value regained its pre-shock level in one year and
overshot it the next (7.2 to 12.9). Kobe 1995 was far smaller physically but took seventeen
years to regain its 1994 level, and it regained it only via the Abenomics rebound. Tohoku 2011,
with a nuclear meltdown attached, regained in one year, again by overshoot (6.1 to 13.5 in 2012).
The variable that explains the recovery lag is the state of the system before impact: 1923 and
2011 hit sound systems; 1995 hit one already broken in 1990. Disaster economics in Japan is not
about the disaster.

Both 1923 and 2011 also carry the panel's rarest pathology flag: Mythic-Material decoupling,
where the meaning function reads strong while the material base reads critical. These are the
only two such years in 177. Whether or not one invests in the framework's vocabulary, a scoring
scheme that isolates exactly the two great catastrophe years, and no others, is tracking
something real.

### 5.2 Economic shocks: endogenous ruptures heal slowly, if at all

The four economic shocks order themselves by recoverability: 2007 (absorbed in five years, via
the coming rebound), 1973 (sixteen years), 1931 (twenty-four years, and only through the
post-war reconstruction), 1990 (never). Two features distinguish the slow ones. First, their
failure locus is Flow in the cases where the wound is to the economy's circulatory system (1973,
1990), and Helm where legitimacy is contested (1931, 2007). Second, the two that healed slowest
were endogenous: the system did not merely absorb a blow, it discovered something false in its
own wiring. The 1990 rupture remains unique: a -4.40 single-year fall with no war, larger than
1931, larger than 1973, and a ceiling afterward that three recoveries have failed to break. On
this ruler, "lost decades" is not rhetoric; it is a level shift that has persisted for
thirty-six years.

### 5.3 Strategic shocks: coercive collapse is the deepest wound, and the fastest rebound

The war shocks show the opposite profile. 1945 is the deepest single-year fall in the record
(-5.25), the only freeze, and the largest failure-locus drop (Shield -10.0). Yet measured against
its 1944 (already collapsed) baseline, the system rebounded immediately, and within a decade it
had built the 1955 system, the strongest sustained configuration Japan has ever scored. Strategic
collapse destroyed everything and therefore rebuilt everything; economic rupture destroyed one
thing and quietly demoted the ceiling. The 1918 case warns against reading war shocks as always
benign in sequel: that shock's 1917 level was not regained for thirty-seven years, because it
opened not a rebuild but the Taisho slide.

### 5.4 The exogenous systemic shock: COVID-19

The pandemic year scores -4.71, second only to 1945, with the acute desynchronisation reading
(omega 2.25) also second only to 1945 (2.45). Its anatomy differs from both economic and
strategic shocks: every node fell together, with Flow hardest (-8.9), Shield barely scratched
(-1.4). A simultaneous external stop touches the coercive function last, and the executive and
meaning functions weathered it well. Six years on, the pre-shock level has not been regained,
but the recovery has been led by the material layer (Craft +5.0, Flow +4.5, Hands +4.3 from 2020
to 2026), which is where a trade-and-tourism economy would be expected to heal first.

### 5.5 The anatomy, summarised

Across all twelve shocks, failure locus maps consistently onto shock type: physical shocks hit
the material nodes (Craft 1923, Hands 2011), economic ruptures hit Flow or Helm, strategic
collapses hit Shield and Helm, and the pandemic hit everything at once with Shield last. Rate
dispersion (omega) orders the shocks by system-wide coordination breakdown: 1945 (2.45) > 2020
(2.25) > 1990 (2.14) > 1931 (2.02) > 1941 (1.87) > everything else. The two highest readings are
a war that destroyed the state and a virus that merely stopped the economy for a season; that
they nearly share a tier is itself informative about what omega measures: simultaneity, not
severity.

## 6. The present: a consolidation signature

**Table 2. State + momentum distance from 2023-26 to the nearest past years (top 12 of 1855-2013)**

| Rank | Year | State dist | Momentum dist | Sum |
|---|---|---|---|---|
| 1 | 2003 | 0.486 | 0.939 | 1.425 |
| 2 | 2004 | 0.573 | 1.081 | 1.654 |
| 3 | 2005 | 0.658 | 1.019 | 1.677 |
| 4 | 1880 | 0.744 | 1.276 | 2.019 |
| 5 | 2002 | 0.391 | 1.697 | 2.088 |
| 6 | 1954 | 1.471 | 0.630 | 2.100 |
| 7 | 2001 | 0.521 | 1.715 | 2.236 |
| 8 | 1881 | 0.823 | 1.546 | 2.369 |
| 9 | 1952 | 1.485 | 0.984 | 2.470 |
| 10 | 1953 | 1.504 | 0.996 | 2.500 |
| 11 | 1927 | 0.892 | 1.764 | 2.656 |
| 12 | 1925 | 0.967 | 1.738 | 2.705 |

The result is stable across all four distance definitions: the present is scored most like
**2002-2006**, the post-financial-crisis consolidation, with the late-Meiji consolidation
(1880-81) and the post-occupation consolidation (1952-54) as the same family's deeper members.
Three of the four best analogues preceded long stable expansions. The cautionary member, late
Taisho (1925-27), deserves precision: it matches the present static profile respectably but fails
the momentum test, because it was a high system starting to slide, not a shocked system climbing
back. On state alone, 1929-30 scores nearly as well as 2002; it is trajectory, not shape, that
excludes the 1930s. This is the report's clearest demonstration of why an analogue method needs
direction as well as position: "same shape" without "same direction" is how the 1930s get
misinvoked.

**Figure 2. Left: today's node profile against the four nearest analogue windows. Right: the state-momentum map of the 40 nearest years.**
![Analogue profiles and map](japan_analogue_profiles.png)

**Is Japan praetorian? No.** The framework's praetorian flag (coercive function outranking both
the executive and the fiscal interface) fires in 2025-26, as it also fired through 1998-2011 and
2020-22. But the flag's magnitude is an order of magnitude below its 1931-45 archetype:

| Era | Shield premium over Helm | Mean Helm V | Mean max stress |
|---|---|---|---|
| 1931-1945 | +4.25 | 5.27 | 7.51 |
| 1998-2011 | +0.11 | 10.24 | 5.44 |
| 2020-2022 | +1.17 | 9.60 | 5.60 |
| 2025-2026 | +0.35 | 11.40 | 4.40 |

The 1930s flag described a broken executive (V below 6 for a decade) under severe stress. The
current flag is a ranking inversion among healthy nodes. It is worth annual re-examination,
because the scoring ensemble has read the decade of defence normalisation as Shield steadily
outranking a stagnant political executive; it is not worth alarm.

**Node texture, 2026:** Archive strongest (14.9), Craft next (14.0), the executive and security
cluster at 11-12, Stewards weakest (10.2). Stewards has been at or near the bottom continuously
since the late 1990s: the fiscal weight of an ageing society is the unmoved variable of the whole
panel, the one node that none of the three post-1990 recoveries lifted.

## 7. Abenomics and fertility: the fast loop and the slow loop

The Abenomics decade (2013-2019) is scored as a genuine but cyclical reflation. The 2012 rebound
is the second-largest single-year rise in the record; the 2014-19 plateau (mean 13.65) was the
strongest sustained level since the bubble; and the elevation was carried by Flow (peaking 16.1),
Archive (16.5) and Craft (15.7), the nodes that monetary easing, a cheap yen and the tourism boom
would be expected to light up. Hands plateaued around 12.2-12.5 and Stewards around 11.0-11.7,
gains of roughly a point and a half over the 2000s; both gave the gains back after 2020. The
third arrow, structural reform, shows up as marginal in the scoring.

Fertility tracks the same arc from outside the model: TFR bottomed at 1.26 in 2005 (then a record
low), recovered to 1.45 by 2015 at the top of the Abenomics elevation, then relapsed: 1.30 by
2021, 1.20 in 2023, 1.15 in 2024 and a record low 1.14 in 2025, with births around 671,000, the
lowest since records began in 1899 (Ministry of Health, Labour and Welfare vital statistics, as
reported June 2025 and November 2026). Demographers' decompositions of the 2005-08 upturn
attribute roughly 70% of it to women in their thirties and forties catching up on births delayed
in the 1990s: tempo, not a quantum shift in family formation (Iwasawa & Kaneko, 2010). The
Abe-era policy round set an explicit "Desired Fertility Rate of 1.8" target and passed the 2018
work-style reform legislation; neither bent the curve (Japan Institute for Labour Policy and
Training, 2026).

Two observations join the threads. First, the fertility decline resumed in 2016, three years
before the CAMS plateau showed any stress: if the pattern held elsewhere, fertility would be a
candidate leading indicator, but one society and one cycle earn it only the status of a
registered speculation. Second, in the model's own terms, Abenomics was a fast-loop success and
fertility is a slow-loop variable. Monetary policy can lift Flow; it cannot print the households
whose formation decides fertility and whose taxes carry Stewards. A preliminary counter-signal
exists: births in the first half of 2026 rose 0.4%, the first increase in eleven years, following
two consecutive annual rises in marriages (MHLW preliminary data, November 2026); the ministry
declines to call the full year. If it survives revision, the watch item is whether Hands and
Stewards finally move with it.

## 8. What the instrument adds

Listed in decreasing order of significance, and stated modestly, because most items converge with
what careful historians of Japan already believe. The additive value is ordering, magnitude and
exclusion, not new facts.

1. The 1990 rupture as a system wound comparable to catastrophe, with a thirty-six-year
   unhealed ceiling.
2. A reproducible basis for refusing the 1930s comparison, and a positive identification of
   what the present instead resembles (2002-06, the consolidation attractor).
3. Location of the forward constraint: the fiscal-demographic interface, unmoved by three
   recoveries and untouched by the Abenomics instruments.
4. A shock hierarchy most readers would not guess (2020 > 1990 > 1973 > 1931 in single-year
   magnitude) and a recovery-lag ordering that separates exogenous from endogenous wounds.
5. Construct anchors: the catastrophe signature fires exactly in 1923 and 2011; the crisis-flag
   list maps the standard periodisation with no farcical inclusions.
6. The post-war settlement's unwinding as a single node's century-long inversion (Shield from
   post-war bottom to marginal top).
7. A registered speculation: fertility leading the system by two to four years.

## 9. Limits

- Descriptive throughout; no predictive gate has been run or is claimed.
- One scorer-ensemble (five agents, Block 1 means); the Block 2 envelope bounds but does not
  eliminate scorer-class risk.
- The analogue distances use defensible but chosen definitions (z-scored Euclidean, equal
  weights, five-year momentum); the 2000s-family result is robust to variants, the exact rankings
  are not sacred.
- The fertility join is post hoc and ecological; CAMS scores no demographic variable directly.
- The historical pre-1950 readings are ensemble judgements about thin evidence, as the protocol
  itself specifies; annual resolution cannot separate lead from lag at fine scales.

## 10. Reproduction

`japan_cams_analysis.py` (this folder) regenerates every figure, table and headline number in
this report from the two Block CSVs, with the expected values asserted inline. Derived data
shipped here: `japan_cams_metrics.csv` (177 years of system metrics), `japan_analogues.csv`
(full distance table), `japan_shock_comparison.csv` (Table 1, frozen), plus the supporting
episode/signature/recovery CSVs listed in the folder. Inputs are the m5n ensemble Blocks 1-2
(1850-2026); the analysis depends only on the raw C/K/S/A readings.

## References

- Iwasawa, M., & Kaneko, R. (2010). *Explanations for regional fertility reversal after 2005 in
  Japan: Demographic, socio-economic and cultural factors.* UNECE Work Session on Demographic
  Projections, Lisbon, 28-30 April 2010.
- Japan Institute for Labour Policy and Training. (2026). Looking back on 30 years of measures to
  address the declining birthrate. *Japan Labor Issues, 10*(58), Summer 2026.
- Ministry of Health, Labour and Welfare. (2025; 2026). *Vital statistics of Japan* (confirmed
  reports 2024; preliminary reports 2025-2026). Tokyo: MHLW.
- McKern, K. F. (2026). *CAMS/JUNO framework, v1.0-Final / v1.1: Canonical operators, schemas and
  validation ledger.* KaliBond/wintermute repository, `juno/` and framework documentation.
- The Japan Times. (2026, November 28). Number of births in Japan rises for the first time in
  11 years.
