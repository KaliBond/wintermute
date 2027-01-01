# CAMS-E05-P1 report: Where the Damage Falls

**Result: PARTIAL.** CAMS and the World Bank data agree on where damage fell a little more often than chance (κ = 0.15), but well short of the pilot's bar (κ ≥ 0.30 with p < 0.05), and worse than simply guessing "Hands" every time.

Run once on 14 Dec 2026 (01:18 UTC) after the predictions, analysis code and WDI observations were each committed (62f0809, db2c2d0, e08adfa).

## What was tested

For each T-M5 decline episode, CAMS names the function among Craft, Flow, Hands and Stewards whose stress-excluded value fell furthest (frozen before any WDI value was read). The World Bank side names the function whose indicator deteriorated most against its own pre-onset baseline: manufacturing share (Craft), trade share (Flow), unemployment (Hands), government revenue (Stewards). Agreement is scored with Cohen's κ.

## Sample

- 158 roster episodes; 19 eligible, from 15 societies.
- 77 excluded because onset was before 1960; 62 because the WDI series needed was missing in the baseline or episode window (Craft 32, Hands 20, Stewards 8, Flow 2).
- Eligible CAMS predictions are skewed: Flow 12, Hands 3, Stewards 3, Craft 1. Three CAMS predictions were ties broken alphabetically.

## Results

| Measure | Value |
|---|---|
| κ | 0.154 |
| Accuracy | 6 of 19 (32%) |
| Chance agreement | 19% |
| Always-"Hands" baseline | 58% |
| Pooled permutation p (10,000) | 0.097 |
| Within-society permutation p (6 movable labels) | 0.246 |

Confusion matrix (rows CAMS, columns WDI):

| | Craft | Flow | Hands | Stewards |
|---|---|---|---|---|
| Craft | 1 | 0 | 0 | 0 |
| Flow | 2 | 1 | 7 | 2 |
| Hands | 0 | 0 | 3 | 0 |
| Stewards | 0 | 1 | 1 | 1 |

Sensitivities: excluding the 4 common-shock episodes, κ = 0.26 (n 15); leave-one-society-out κ from 0.06 to 0.20; common observed years, unchanged; using CAMS's unrestricted prediction where it fell in the four, κ = 0.05 (n 13).

## Reading

1. The main disagreement is one cell: CAMS says Flow in 12 episodes and the WDI says Hands in 7 of them (Argentina 2001, Brazil 2015, Latvia 2008, UK 2008 among them). CAMS sees these crises as exchange failures; the World Bank numbers see them as job losses first.
2. That WDI lean toward Hands is partly a measurement artefact. Unemployment is the ILO modelled series, which is smooth before a crisis, so its baseline SD is small and its crisis z-scores are large (median peak z 3.7, against 1.8 for manufacturing, 1.1 for trade and 0.9 for revenue). Comparing raw z-scores across indicators favours whichever series is smoothest. The protocol fixed this method in advance, so the result stands as run, but a follow-up should standardise each indicator against its own cross-episode distribution before comparing.
3. The sample is small, recent and mostly post-2008, so it tests modern financial crises much more than the historical record the T-M5 claim covers.
4. The unrestricted CAMS prediction, which is the theory's own claim, does worse (κ 0.05) than the restricted four-way version.

## What this does and doesn't show

It does not support the claim that CAMS's damage locus matches where external economic data say the damage fell, at least with these four indicators and this scaling. It does not refute it either: the gates were missed, the direction is weakly positive, and a large part of the mismatch comes from one indicator's scaling. Per the protocol, the full T-M5 claim is not upgraded. The planned T-M5-A should add ILOSTAT and UNU-WIDER revenue data for earlier coverage and fix a scale-comparable damage measure in advance.

## Files

results/results.json, results/episodes_labelled.csv, results/eligibility.csv; data/wdi_observations.csv and data/retrieval_log.json (source file sha256 9ddf2d74…); deviations in DEVIATIONS.md.
