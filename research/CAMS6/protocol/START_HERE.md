# CAMS6 · Can one function give a year's warning?

**Manus blind stage · Protocol 1.0 · 17 December 2026**

## Assignment

Run this study offline. Six anonymous societies each have two masked candidate functions, X and Y, plus G, the average of the six remaining functions. X and Y have the same meaning in every packet. Neither is included in G. One is the prespecified candidate, named in the separate reveal file.

Can a change in either candidate improve a forecast of next year's change in G after allowing for the other candidate and G's own recent history? An indicator can move dramatically during a crisis without offering any advance information.

Do not guess identities, use external history, retune the forecast, change the cut-offs or request the second archive before returning the blind results.

## Run and return

1. Extract this archive. With Python 3.10 or newer and NumPy 1.24 or newer, run `python blind.py`. Keep the original files. Return the entire locked directory including hashes.csv, plus a short report. If computation fails, report the failure. Never fill in results by judgement.
2. Check 804 distinct packet–step rows and 516 predictions, 86 per packet. Independently reconstruct P1's first forecast with ordinary least squares. Confirm 42 training rows and report B, BX, BY, BXY and the observed change to six decimals. Verify that changing P1's step 50 outcome cannot alter its step 50 prediction. Do any perturbation on a disposable copy in memory.
3. For each candidate report unrounded mean gain, 95% interval and number of improving packets. Record which would pass all three criteria if it were primary. Compare the combined model with the forecast of zero change. Flag cases where the models merely lose less badly than one another.
4. Give per-packet gains, signs of median fitted coefficients, and same-year, candidate-first and group-first correlations. Explain whether the apparent information reflects deterioration continuing or reversing. Compare the largest reduction and largest increase in squared error for each candidate. Describe ties and outliers. Do not select the primary candidate from these results.
5. Deliver the files and a dated blind interpretation, then stop. Keep the working directory unchanged for the reveal.

## Data dictionary

Steps 0–135 are annual. Steps 25 and 26 are absent for every packet. Preserve the gap. Each row contains fields for G, X and Y. V is the ensemble value computed from displayed means as coherence + capacity + half abstraction − stress. Higher S indicates greater stress. The min and max fields give observed scoring bounds. For G these are averages of marginal endpoints. They do not describe a joint draw.

The CSV stores scaled integers to avoid premature rounding. Divide V, min, max and S by 20 for X and Y and by 120 for G. The latter stores the sum of six scaled values. Leave n unchanged. It is the effective pass count for X and Y and the smallest such count among the six G functions. The script performs these conversions. No uncertainty field is a confidence interval.

## Fixed calculation

For target step u, set t = u − 1. Let ΔG(t) = G(t) − G(t−1). Forecast ΔG(u) from observations available through t. A row requires four consecutive snapshots ending at u.

| Model | Regressors |
|---|---|
| flat | Always forecast zero change |
| B | Intercept, G(t), ΔG(t), ΔG(t−1) |
| BX | B and ΔX(t) |
| BY | B and ΔY(t) |
| BXY | B and both candidate changes |

Fit ordinary least squares separately for every packet and forecast year. Start with target step 50. Use all earlier eligible targets and expand by one observed target each year. There is no random train/test split, future standardisation, pooling across societies or selection of large declines.

For each packet, calculate root mean squared forecast error (RMSE) over targets 50–135. The incremental gain from X is 100 × [1 − RMSE(BXY)/RMSE(BY)]. For Y substitute BX for BY. Positive means improvement. Average the six percentages giving each society equal weight. Compare these published ratios before rounding.

The prespecified candidate passes only if **all three** conditions hold.

- Mean gain at least 5%.
- Strictly positive gain in at least four of the six societies.
- Lower endpoint of the 95% paired calendar-block bootstrap interval strictly above zero.

Use 10,000 resamples, NumPy default_rng seed 172026, circular blocks of eight consecutive target years and percentile endpoints 2.5% and 97.5%. Draw the same years for all models and societies together, truncating to the original length. Recompute packet RMSE ratios on each draw, then average them. This resamples fixed forecast errors. It does not refit histories or propagate uncertainty in the original scores.

An undefined ratio or failure to reproduce predictions suspends the decision. A failed criterion means the specified incremental forecasting claim was not established. No other comparison can overturn it.
