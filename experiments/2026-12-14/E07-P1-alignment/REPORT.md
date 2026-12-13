# CAMS-E07-P1 — Cognition–margin alignment: result

Run 14 December 2026 (AEDT) under protocol v1.0 (frozen at commit d088e23, before any real outcome was computed). Retrospective test; historical V-Dem values may be in the training data of the models that produced the CAMS scores.

## Decision: FAIL

Adding cognition–margin alignment (Ω) to the M3 model made held-out prediction of the three-year change in V-Dem rule of law slightly **worse**, not better.

| Gate | Preregistered | Observed |
|---|---|---|
| Relative MAE improvement, M4 vs M3 | ≥ 5% | **−0.25%** |
| Society-cluster bootstrap 95% CI | lower bound > 0 | −0.74% to +0.21% |
| Pairing permutation p (1,000) | < 0.05 | 0.387 |

Sample: 40 societies, 4,459 society-years (feasibility gate of 20 and 200 met).

## What else came out

- **Model ranking by held-out MAE: M0 < M1 < M2 < M3 < M4.** V-Dem's own current level and trailing change predict best. Each CAMS layer (mean V, then margin and stress, then min and spread of V, then Ω) adds a little error. This was not the question asked, but it is the plainest fact in the run: on this outcome and horizon, the CAMS aggregates carry no held-out information beyond the outcome's own recent path.
- **Direction.** Ω's coefficient is positive (higher alignment, better rule-of-law change) in all 40 leave-one-society-out fits, but tiny: about 0.001 on a 0–1 scale per standard deviation of Ω, against a typical error of 0.023. Its rank correlation with the outcome is −0.02.
- **Every sensitivity agrees in sign** (all negative): before 1946 (−2.3%), 1946 on (−0.3%), rescore-flagged rows dropped (−0.2%), plateau years dropped (−0.5%), every third year (−0.4%), equal-society-weight MAE (−0.25%), RMSE (−0.02%).
- **Reverse-time placebo:** M4 is also worse than M3 when predicting the past change (−0.44%), so there is no forward-only signal hiding under the null.
- **Ω itself** reproduces the audit's description: median +0.77, 5th percentile +0.21, nearly uncorrelated with mean V (ρ = −0.03).

## Data lineage and exclusions

- JUNO v3: 5,242 society-years. Excluded: 114 Denmark years carrying the file's own `Stress=0 artefact` flag; 12 years without exactly eight canonical nodes (Iraq, Pakistan, Saudi Arabia, Syria); 168 years where g or m was constant across nodes, so Ω is undefined. Eligible: 4,948.
- Plateau prevalence: 26% of eligible years repeat the previous year's 32 primitives exactly.
- Join to V-Dem v16 `v2x_rule` needing exact values at t−3, t, t+3: 4,459 society-years in 40 societies. Palestine excluded (no single V-Dem unit). Denmark has no eligible years. Per-society counts are in `results/results.json`.

## Caveats

- One outcome (rule of law), one horizon (3 years). A null here does not show Ω is empty for other outcomes, such as coups, conflict onset or fiscal stress.
- The outcome moves little year to year (MAE 0.023), so any CAMS predictor has little room to help; this cuts against all CAMS terms equally.
- Overlapping three-year windows; the cluster bootstrap handles this, and the every-third-year check agrees.
- Ω is a correlation over eight points, and 26% of years are plateaus.
- Retrospective: both datasets were coded with hindsight.

## What it means for the register

The alignment statistic flagged in the 12 December audit as "a candidate for pre-registration" did not add external predictive value in its first registered test. I suggest recording E07-P1 as FAIL in the validation register, alongside BIO-005, and not testing Ω again on rule of law without a new rationale.

## Files

`PREREG.md` (draft plus v1.0 addendum), `analysis.py`, `MANIFEST.sha256`, `LEDGER.md`, `DEVIATIONS.md`, `results/results.json`, `results/fold_predictions.csv`, `results/bootstrap.csv`, `results/permutation_null.csv`. Rerun: `python3 -I experiments/2026-12-14/E07-P1-alignment/analysis.py . experiments/2026-12-14/E07-P1-alignment/results` (Python 3.13, numpy 2.5.3, pandas as recorded; about 50 s).
