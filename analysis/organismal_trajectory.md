# Reading the organismal trajectory in CAMS

*Research note · 13 December 2026 · descriptive extension*

The question is whether a society that regains its average score also regains
the same organisation. The answer can be read at three levels. **Where did the
mean go? Which functions exchanged places? What happened to capacity, stress
and integration along the way?** The last question matters even when the
first two suggest recovery.

Open [Social Cognition](../social-cognition.html) through a local web server.
Choose **Australia** or **Germany** at the top to reproduce these comparisons.
Select a row for the underlying scores and its seven modelled bonds.

## Two readings from the scores

| Measure | Australia 1973 | Australia 1994 | Germany 1944 | Germany 1945 |
|---|---:|---:|---:|---:|
| Mean activation | 56.10 | 56.78 | −68.15 | −31.72 |
| Mean node value | 9.71 | 10.09 | 5.34 | −4.53 |
| Functions with stress above capacity | 1 | 2 | 7 | 8 |
| Mean JUNO bond | 0.303 | 0.308 | 0.181 | 0.056 |

**Australia.** The mean shifted by just +0.675. Flow gained 156.08 activation
units, Lore lost 132.48 and Hands moved from balance into deficit. The
root mean square (RMS) change across the eight functions was 81.63. The
largest departure from the 1973 configuration occurred in 1984 (170.62).
The endpoints alone miss that excursion. This example was selected
retrospectively for its similar means and contrasting functions.

**Germany.** From 1944 to 1945 activation rose in seven functions while
each of their deficits deepened. In Flow, capacity fell from 3.4 to 1.6
and stress held at 9.4. The margin went from −6.0 to −7.8, yet activation
rose from −154.56 to −16.848. Its multiplier fell from 25.76 to 2.16.
A smaller multiplier can mute an increasingly negative margin. A claim of
recovery on that evidence would invert the reading.

Sources are the [Australian](../data/nations/Australia_ENS.csv) and
[German](../data/germany_cams5_ensemble_mean.csv) ensembles. These are
features of retrospective scores. They cannot establish what an institution
learned, which decision caused a change or whether the society adapted.

## State and boundary

One series represents one scored society at a single observational level.
Preserve each dated matrix of coherence C, capacity K, stress S and
abstraction A. External shocks, goals and decision records remain unobserved.
The ordered views use Helm, Shield, Lore, Stewards, Craft, Hands, Archive and
Flow. The names carry identity across dates, irrespective of CSV row order
or a diagram's layout.

For function *i* at time *t* define the following quantities in score units.

    Gᵢ = Aᵢ Cᵢ                   integration
    Mᵢ = Kᵢ − Sᵢ                 margin
    σᵢ = Gᵢ Mᵢ                   raw signed activation
    Vᵢ = Cᵢ + Mᵢ + Aᵢ/2           node value
    γ  = [(t, σ(t), B(t))]       trajectory, retaining G, M, V and the inputs

The activation vector has eight coordinates. It is a lossy projection.
For positive G, its sign is exactly the sign of M. A zero G hides any
margin. Even a nonzero σ can arise from many different pairs of G and M.
The display uses the same-date median of G across the eight functions to
describe relative high and low integration, with ties and zeroes shown
separately. This descriptive convention has no calibrated threshold.

The [locked JUNO classifier](../juno/JUNO_v1.2-Final_Formalism.md) retains
its own scaled, clipped activation and numerical policy. Raw σ never enters
that classifier. The reader reuses [Nations Lens](../nations-lens/interpret.js)
for V and its normalised JUNO pair operator, ignoring legacy derived columns.

    qᵢ = (0.6 Cᵢ + 0.4 Aᵢ) / 10
    wᵢ = √qᵢ 2^(−Sᵢ/10)
    Bᵢⱼ = wᵢ wⱼ for i ≠ j, with the diagonal excluded

The 28 pair weights are derived from eight factors. They carry no independent
evidence of pair-specific communication. Retain their changes in bond units,
separately from activation units. The co-activation view is illustrative.

## Motion and attribution

For two ordered observations, let *d* be the vector of their eight signed
changes in σ. The mean component is the projection onto the all-ones
direction. The residual describes the change in relative positions.
These components are orthogonal in the chosen Euclidean metric. This is
an algebraic fact and says nothing about independence of the input ratings.

    u = mean(d)                          change in level
    r = RMS(d − u)                       redistribution
    D = RMS(d)                           displacement
    D² = u² + r²
    L = sum of D over successive observations in the window
    D_B = RMS of changes over the 28 named pairs

A return to the initial activation configuration has D = 0. A nonzero L
preserves the intervening motion. D can vanish even when G, M or B change.
The maximum distance from the starting configuration and fastest observed
interval (D divided by elapsed years) locate excursions. Ties use the first
date. A longer gap may conceal a reversal. No yearly scores are interpolated.

For each node the midpoint decomposition below is exact. A tilde denotes
the mean of the two endpoint values.

    Δσ = G̃ ΔK − G̃ ΔS + M̃ ΔG

The reader flags Δσ > 0 when the margin is already negative and falls
further. In that case G must have fallen. This identity partitions the
observed difference, without allocating causal responsibility.

## What survives aggregation?

For a child system of eight functions indexed by *j* inside parent *i*,
suppose the realisation rule averages each primitive separately. Let bars
denote means over *j*, primes deviations from those means and covariances
use divisor eight. The difference lost by pooling is exactly

    R = mean(ACM) − Ā C̄ M̄
      = Ā Cov(C,M) + C̄ Cov(A,M) + M̄ Cov(A,C) + mean(A′ C′ M′).

The third central moment matters. The same identity applies across eight
peers in a single society. That within-level calculation does not observe
a parent or demonstrate recursion. In the existing Zeitgeist Detector,
abstraction comes from Lore and Archive and the margin is shifted and
scaled. Its index is distinct from either raw mean above.

A fixed relabelling permutes σ and both axes of B. It preserves D, r and
D_B. Independently sorting each date also preserves each year's multiset,
but destroys the matching needed to follow a function. An ordered sign
vector is equivariant. Its counts are invariant.

### Synthetic check

Eight independent groups of eight evolve by within-group mean reversion,
weak A–C coupling, noise and positive stress drift. Each run has 120 steps.
A parent is computed at each step. No parent dynamics or downward feedback
are fitted. The alternative rule keeps mean A and C but weights each
child margin by exp(−M/1.5), normalised within its group.

| Parent compared with mean child activation | Mean absolute difference | Correlation | Sign disagreement |
|---|---:|---:|---:|
| Mean primitives, seed 42 | 0.438 | 0.99982 | 1/960 |
| Mean primitives, median of seeds 42–61 | 0.518 | 0.99962 | 0.57% |
| Weak margins weighted more, same seeds | 8.013 | 0.97234 | 10.73% |

Correlation can remain high while the sign changes. The exercise tests
aggregation of an observable. Dynamic scale covariance would require
independently measured parent trajectories, a declared time mapping and a
comparison of evolving then aggregating with aggregating then evolving.

## Checks on the 36 series

The reader's [source list](../organismal-trajectory.js) at Wintermute
commit `fecfc5d` contains 4,033 complete observations and 3,997 successive
intervals after omitting 17 incomplete groups. The audit weights observations
equally, so longer series contribute more. It covers the Social Cognition
ensembles, a different sample from the JUNO unified panel.

| Descriptive check | Result |
|---|---:|
| Mean activation and activation of the pooled primitives have opposite signs | 89 / 4,033 |
| Rising activation while an existing deficit deepens | 398 / 2,336 (17.0%) |
| Same check with all primitives restricted to 1–10 | 393 / 2,330 (16.9%) |
| Activation changes despite identical margins | 1,411 / 16,156 |
| Same function keeps its sign over adjacent years | 88.0% |
| Expected sign agreement after random rematching across those same years | 73.9% |
| Sign of the sum of the previous ten annual signs matches the current sign | 75.0% |
| Previous year's sign matches on exactly those same comparisons | 87.7% |

The sign tests count zero separately. The rematching control uses the exact
expectation over a uniform permutation at one endpoint, preserving the two
yearly histograms (3,682 annual intervals). The ten-year comparison requires
eleven consecutive dates and includes 26,144 function comparisons. On the
synthetic seed-42 mean run the same two rules reach 95.0% and 99.1%.
Persistence alone gives no reason to prefer the longer memory rule.

Scores below 1 occur in 170 complete groups across Denmark, the Netherlands
and Ukraine. Of those, 168 contain an explicit zero. The remaining two
are Dutch observations in 1865 and 1870 with minima of 0.2 and 0.4.
Their meaning needs source review. The reader retains and flags all 170.
The 1–10 sensitivity omits affected endpoints without joining across them.
Blank, invalid and duplicate records never silently become zeros.
The JSON export includes exclusions, flagged years, dated states, all bonds,
adjacent changes and the selected comparison.

## Next discriminating test

Freeze a set of externally documented interruptions and a later, independently
measured service outcome before examining trajectories. Compare margin alone,
node value, activation alone and the joint G–M view on held-out societies.
Use dated scores available before the outcome and keep the same cases,
time windows and model complexity across comparisons. Report calibration,
error by society and sensitivity across independent scoring passes.
If the joint view fails to improve on the margin baseline, retain it as
descriptive accounting only. A better fit to the same historical narratives
would leave the shared-source problem unresolved.

## Reproduce

From the repository root with Node 18+ and Python with NumPy installed, run

```sh
node --test test/*.test.js
node scripts/audit-organismal-trajectory.js > trajectory-audit.json
python3 scripts/check_organismal_pooling.py > pooling-audit.json
python3 -m http.server 8000 --bind 127.0.0.1
```

Open [the local reader](http://127.0.0.1:8000/social-cognition.html).
The audit and simulation write JSON to standard output. No score file is modified.
