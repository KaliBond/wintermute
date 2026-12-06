# Sweet Sixteen: the CAMN16 scoring method and its construct validity

Dec 6, 2026 · @Kari McKern

## Summary

CAMN16 ("Sweet Sixteen") scores a society on 16 era-relative metrics and
3 fixed-scale metrics, five independent raters at a time. Across about
21,000 scores on 221 polity-years, its fixed-scale capacity measure
tracks Seshat's independently coded social complexity at r = 0.85–0.90,
within every region tested.

That is the finding: structural capacity rated from the historical
record is a valid proxy, in the way tree rings are a valid proxy for
climate. The stress metrics are not yet valid in the same sense. Fiscal
strain tracks Roman coin debasement, but no better than general decline
does; environmental pressure and external threat fail their external
checks. The instrument therefore measures structure well and
narrative-sensitive load less well, and the boundary between the two is
itself a result.

This document sets out the method, the corpus, reliability, the
construct-validity evidence and the revisions it implies.

## The instrument

Each polity-year is scored 1–10 on a 4 × 4 grid of relative metrics,
plus three absolute metrics on a fixed 1–9 scale.

| Dimension     | Metric 1             | Metric 2                    | Metric 3                                 | Metric 4                      |
|---------------|----------------------|-----------------------------|------------------------------------------|-------------------------------|
| Coherence (C) | C1 Cultural cohesion | C2 Institutional alignment  | C3 Social trust                          | C4 Identity stability         |
| Capacity (K)  | K1 Economic surplus  | K2 Institutional complexity | K3 Technical and intellectual production | K4 Abstract organisation      |
| Activity (A)  | A1 Adaptability      | A2 External influence       | A3 Strategic coordination                | A4 Social mobility            |
| Stress (S)    | S1 Internal division | S2 Environmental pressure   | S3 External threat                       | S4 Fiscal and resource strain |
| Absolute      | K1a Surplus share    | K2a Office differentiation  | K4a Symbolic systems                     |                               |

Every metric has anchors at 2 (low), 5 (typical for the era band) and 8
(high). The absolute metrics are anchored on fixed thresholds, such as
K1a = 7 for 25–35% full-time specialists, so they compare across eras.

Three design rules matter most:

- **Stress is exposure, not resilience.** S1–S4 score pressure faced,
  high = more pressure. An older CAMS prompt scored Stress as
  resilience; mixing the two builds a false Stress–Coherence correlation
  into the data.

- **Relative and absolute capacity are kept apart.** K1–K4 say how a
  society compares with its contemporaries; Kabs = mean(K1a, K2a, K4a)
  carries the long-run trend.

- **No composite health score.** Outputs are the 19 metric means, the
  four dimension means, metabolic margin MM = K − S, and Kabs.

## Procedure

Five raters score every case independently, and their scores are
averaged. In the runs reported here each rater was a fresh agent that
read only its own prompt file: Opus, Sonnet, Haiku and the default model
twice.

1.  **Define cases.** Either one polity over a span (25-year steps, the
    end year always included) or a list of polity-years. Each case
    carries an era band.

2.  **Calibrate to era peers.** The prompt names the peers of each era
    band (for example, classical agrarian: Rome, Parthia and Sasanians,
    Kushan, Gupta). Raters place each case against two named peers; a
    typical peer scores 5.

3.  **Shuffle.** Each of the five passes uses its own metric order and
    case order, and scores one metric across all cases before the next,
    to limit halo.

4.  **Gate on evidence.** Every score carries a tier (A direct, B
    consensus, C inference). NA is stated as expected where evidence is
    thin, and is never filled in.

5.  **No hindsight.** Each case is scored only as it was at that date,
    without the polity's later fate.

6.  **Aggregate.** Per case and metric: mean, sample SD, min, max and
    the number of raters who scored it. Notes never contain commas;
    malformed rows are repaired by joining surplus fields into the note.

Each run writes three files: **ENS** (one row per case: the 19 means,
dimension means, MM, Kabs), **ENV** (spread, range and rater count per
metric, NA rate, share of tier-C scores) and **passes** (every raw score
with its rater and model).

## Corpus scored

Four runs, all scored on 6 December 2026, make up the evidence base.

| Run                   | Cases           | Span          | Scores | Notes                                                                                                      |
|-----------------------|-----------------|---------------|--------|------------------------------------------------------------------------------------------------------------|
| Rome                  | 22 slices       | 27 BCE–476    | 2,090  | Also scored once inline by one model, and in a blind arm (6 slices + 2 decoys)                             |
| Eight more empires    | 112 slices      | 750–1922      | 10,640 | Song, Abbasid, Inca, Ottoman, Mughal, Aztec, Mali, Russia                                                  |
| China, all regimes    | 65 polity-years | 1700 BCE–2020 | 6,175  | 8 origin states, 42 unified-dynasty slices, 15 division-period states; first run with era-peer calibration |
| Origins, four regions | 22 polity-years | 3300–1000 BCE | 2,090  | China, Mesopotamia, Egypt, Indus                                                                           |

All raters were Anthropic models. No run used raters from other vendors,
and the blind arm failed (see Limits).

## Reliability and structure

Raters agree closely, and the instrument measures two separate things
rather than one size axis.

- **Agreement.** Mean SD between the five raters is 0.50–0.59 points per
  metric in every run. Their trajectories correlate at r = 0.83–0.95 per
  metric (Rome).

- **Two dimensions across societies.** Pooled over 9 empires and 134
  slices, PC1 carries 57% of variance and PC2 17%, and two components
  pass parallel analysis. The China run (65 polity-years) gives 50% and
  18%.

- **The second dimension is load.** It sets all four Stress metrics with
  administrative and symbolic capacity (K2–K4, A2) against legitimacy
  and adaptability (C2, A1). Its loadings were the same at 5, 8 and 9
  societies, and inside China.

Within one empire's history, dimensions tend to move together as it
rises and falls. Rome's trajectory sits well past the 70% collapse line;
Mughal and Mali only graze it:

<img src="media/image1.png" style="width:6in;height:3.33036in"
alt="CAMN16 five-rater ensemble means, 7 empires with 9+ slices; Aztec and Inca (5 slices) omitted" />

CAMN16 five-rater ensemble means, 7 empires with 9+ slices; Aztec and
Inca (5 slices) omitted

Rome's outlier status points to a strong single "decline and fall" story
in the raters, not a property of the instrument: the same raters and
rules give 48–62% for four other empires.

## Construct validity as a finding

CAMN16's fixed-scale capacity measure is valid by both standard
criteria; its stress metrics are not yet. Each metric was tested against
an external series coded independently of the raters, by two criteria:

- **Convergent:** the metric tracks its own series.

- **Discriminant:** it tracks that series better than unrelated metrics
  do. Without this, a metric may simply be riding the general rise and
  fall.

<img src="media/image2.png" style="width:6in;height:3.40178in"
alt="Calibration runs, 6 December 2026: Seshat SPC (wintermute seshat_data.json), Klio coin tables, Ge et al. 2003, Xu et al. urbanisation, Brecke Conflict Catalog" />

Calibration runs, 6 December 2026: Seshat SPC (wintermute
seshat_data.json), Klio coin tables, Ge et al. 2003, Xu et al.
urbanisation, Brecke Conflict Catalog

Capacity passes both tests in two separate corpora. Fiscal strain tracks
Roman debasement, but abstract organisation (K4) tracks it slightly
better, and once the overall margin is controlled S4 adds nothing
(partial r = 0.11). Internal division passes modestly and consistently,
positive in all four empires tested. Surplus share, environmental
pressure and external threat fail.

### Capacity tracks independently coded complexity

Seshat codes social complexity from archaeological and historical
variables, with no reference to CAMS. Rated capacity follows it closely:

<img src="media/image3.png" style="width:6in;height:3.60714in"
alt="Origins CAMN16 run (Kabs) against Seshat SPC by NGA: Middle Yellow River, Southern Mesopotamia, Upper Egypt, Kachi Plain; Liangzhu omitted (no Seshat value)" />

Origins CAMN16 run (Kabs) against Seshat SPC by NGA: Middle Yellow
River, Southern Mesopotamia, Upper Egypt, Kachi Plain; Liangzhu omitted
(no Seshat value)

The relationship holds within each region, not just between them: r =
0.94 in China, 0.89 in Egypt, 0.83 in Mesopotamia and 1.00 across four
Indus phases. Seshat independently confirms the Indus collapse that the
raters scored (SPC 5.48 to 3.60). In the China run, Kabs tracks Seshat
at r = 0.85 over 56 slices, while relative Coherence and Activity do not
(r −0.05 and −0.07): the split between absolute and relative metrics
works as designed.

### Where narrative enters: fiscal strain

Roman coin fineness is a physical record of fiscal stress. The raters
never saw it, yet their scores follow it overall:

<img src="media/image4.png" style="width:6in;height:3.45536in"
alt="Coin fineness: Klio (University of Oregon) debasement tables, Augustus about 95–98%; S4: Rome CAMN16 five-rater ensemble" />

Coin fineness: Klio (University of Oregon) debasement tables, Augustus
about 95–98%; S4: Rome CAMN16 five-rater ensemble

The misses are telling. By 148 CE the denarius had already fallen to
83.5% silver, but the raters scored fiscal strain at its lowest. Under
Severus (198 CE) fineness was 56.5%, yet strain was scored only 5.6. The
raters followed the political narrative of an Antonine golden age and a
Severan restoration; the coins show strain building earlier. The pace of
debasement is not tracked at all (ρ = 0.28).

Two further results show the same pattern. Environmental pressure
ignores reconstructed temperature (r = −0.09), yet temperature
correlates with rated capacity (r = +0.49): warm intervals line up with
strong dynasties. The climate signal is in the data, but in the wrong
metric. External threat fails against war counts because counts measure
belligerence: Russia's many large wars of expansion coincide with low
rated threat (ρ = −0.60).

### Why this is a finding, not only a check

The pattern divides the metrics by what leaves durable traces. Offices,
records, coinage, cities and monuments survive as physical and
documentary evidence, and capacity rated from them converges with
independent coding. Pressure, legitimacy and threat are mostly inferred
from narrated episodes, and those ratings carry the narrative's emphasis
and timing. Rating a society from its record therefore works like a
climate proxy for structure, and like a reading of the historiography
for load. The practical consequence is a mixed instrument: rated
capacity, with load metrics anchored to measured series wherever such
series exist.

**Sources:** [Klio debasement
tables](https://klio.uoregon.edu/maps/re/debasement2.htm) · [Ge et al.
2003,
NOAA](https://www.ncei.noaa.gov/pub/data/paleo/historical/china/china_winter_temp-30yr-noaa.txt)
· [Xu, van Leeuwen and van Zanden, Urbanization in
China](https://dspace.library.uu.nl/bitstream/1874/325230/1/CG.pdf) ·
[Brecke, Conflict
Catalog](https://brecke.inta.gatech.edu/research/conflict) · Seshat SPC
from the wintermute repository (seshat_data.json)

## Limits

The raters read a record written by historians, so narrative can enter
the scores. These are the points where it was seen to enter, or could:

- **Names cannot yet be hidden.** In the Rome blind arm, all 40 identity
  guesses were correct, most to within a few years. Narrative dossiers
  written by a model that knows the case leak through signature events.
  The named-minus-blind gap (+0.39) is therefore not evidence about name
  bias.

- **One vendor.** Five Anthropic models agree closely (trajectory r
  0.83–0.95 between raters), but they may share priors. Raters from
  other vendors have not been run.

- **Strong stories flatten profiles.** Rome's scored trajectory is
  unusually one-dimensional: 79% of variance on the first component,
  against 48–72% for the other empires.

- **Calm narratives hide strain.** Roman fiscal strain was scored lowest
  (3.2) in 148 CE, when the denarius was already sliding to 83.5%
  silver.

- **Source perspective.** Liao, Western Xia and Jin score 2–3.6 points
  lower on cultural cohesion than the nearest Chinese dynasty, possibly
  reflecting Song-centred sources.

- **Joining runs.** Erlitou and the Shang score about 0.4 higher on Kabs
  in the origins run than in the China run. Separate runs need shared
  anchor cases before they are combined.

- **Design choices.** Late dynasty slices were placed near each
  dynasty's end, which builds some within-dynasty decline into the
  sample.

## Protocol revisions and next tests

The validity results change what the protocol should claim and how the
weak metrics are handled.

**Revisions already made**

- Era-peer calibration: era-band means fell from up to 7.5 to 4.7–5.8,
  and r(Kabs, K) from 0.76 to 0.45.

- NA stated as expected for thin evidence: NA rose from 0% in nine
  empires to 11–16% in early and origin cases.

- No commas in notes, automatic row repair, and row counts generated
  from the case list.

**Proposed revisions**

- Report Kabs and K2a as validated; report S2, S3, S4 and pre-modern K1a
  as provisional until anchored.

- Anchor the weak metrics to measured series where one exists: coin
  fineness for S4, temperature or harvest series for S2, urbanisation
  for K1a, invasion-coded wars for S3. Either supply the series to
  raters as evidence, or replace the rated value with the measured one.

- Add a discriminant matrix to every run that has an external series.

- Make a re-identification check mandatory before any blind arm, and
  build blind cases as structured feature lists (coarse bands, no events
  or dates).

- Score shared anchor cases in every run so runs can be joined.

**Next tests**

- Raters from other vendors (GPT, Gemini, DeepSeek, Qwen) on Rome and
  China.

- A leak-checked blind arm on Liao, Western Xia and Jin against Song.

- The 40-society dimensionality test of Taxonomy Protocol v2 (two
  components found so far; three required).

- External threat against wars coded for invasion of home territory.

## CAMS crosswalk (added 6 Dec 2026)

- CAMS Coherence ≈ Sweet Sixteen C
- CAMS Capacity ≈ K1–K3
- CAMS Abstraction ≈ K4 and K4a
- CAMS Stress ≈ S, but scored as exposure (the older prompt sometimes scored resilience)
- Activity has no core CAMS equivalent
