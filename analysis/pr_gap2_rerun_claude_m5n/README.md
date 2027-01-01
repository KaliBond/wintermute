# PR-GAP-2 rerun on the December 2026 Claude-scored ten-society panel

Run date: 1 January 2027. Original PR-GAP-2 files are untouched; everything here is new.

## What was run

- Data: the ten December 2026 Claude m5n series behind `bound_panel_10_1976_2026` (USA, China, Vietnam, Australia, Russia, Germany, Türkiye, Iran r2, Egypt, South Africa). Raw C, K, S, A read from `wintermute/cleaned_datasets/*_claude_m5n.csv` (Iran uses the r2 file).
- Ruptures: the original PR-GAP-2 coded chronology (`analysis/pr_gap2_ruptures_classified.csv`). 31 ruptures fall in nine of the ten societies between 1900 and 2025. Vietnam is not in the chronology, so it drops out. Australia has no ruptures and only adds non-rupture years.
- Predictors: the PR-GAP-2 canonical baseline (B_t canonical, S/K ratio, reactivity ratio, cognitive gap), computed from raw scores. Bonds use JUNO v1.2-Final (B_ij = sqrt(q_i q_j) x 2^-(S_i+S_j)/10). The stored "Bond Strength" columns in the m5n files are the older unbounded product and were not used.
- Model: L2 logistic regression, C = 1.0, unscaled, leave-one-society-out. AUC per held-out society, averaged over societies that have both classes. One-sample t-test against 0.5 and a 10,000-draw bootstrap over folds, as in the original.
- Solver: scikit-learn and SciPy are not installed here, so `scripts/cams_lr.py` is a NumPy stand-in. On the original stored panel it gives 0.561 pooled and 0.740 deficit, against the published 0.563 and 0.740.
- New nulls: (1) label-shuffle, each society's label series rotated by a random offset, 2,000 draws, which keeps the number and spacing of rupture windows; (2) for the split, a type-shuffle that randomly reassigns which classified ruptures are called deficit crises, 2,000 draws.
- Deficit labels: the stored original file marks years T-2 to T for deficit crises (it includes the rupture year) but T-3 to T-1 for the pooled outcome. Both versions are reported.
- Split: each rupture reclassified with the new scores (mean system P over T-3 to T-1, negative means deficit crisis).

## Headline results (files: `results_summary.csv`, `fold_aucs.csv`)

| Analysis | Folds | Mean fold AUC | 95% CI | t-test p | Label-shuffle p |
|---|---|---|---|---|---|
| Original, 44 societies, pooled | 37 | 0.561 | 0.49 to 0.63 | 0.093 | 0.022 |
| Original, 44 societies, deficit (T-2..T) | 29 | 0.740 | 0.68 to 0.80 | <0.001 | <0.001 |
| Original scores, same nine societies, pooled | 7 | 0.581 | 0.43 to 0.73 | 0.37 | 0.12 |
| Original scores, same nine, deficit (T-2..T) | 7 | 0.728 | 0.59 to 0.85 | 0.020 | 0.001 |
| New Claude data, nine, 1900-2025, pooled | 8 | 0.654 | 0.54 to 0.76 | 0.035 | 0.005 |
| New, deficit (T-2..T, as stored) | 7 | 0.822 | 0.76 to 0.88 | <0.001 | <0.001 |
| New, deficit (T-3..T-1, consistent) | 7 | 0.747 | 0.65 to 0.83 | 0.003 | <0.001 |
| New, coordination transitions (T-3..T-1) | 4 | 0.639 | 0.48 to 0.80 | 0.24 | 0.13 |
| New, 1976-2025 only, pooled | 7 | 0.664 | 0.50 to 0.82 | 0.12 | 0.050 |
| New, 1976-2025 only, deficit (T-3..T-1) | 5 | 0.676 | 0.48 to 0.83 | 0.15 | 0.056 |

Type-shuffle null on the new data: random deficit/coordination labels give 0.746 (T-2..T) and 0.646 (T-3..T-1). The real split beats them (p = 0.002 and 0.005), but the margin is about 0.08 to 0.10, not the full distance from 0.5.

## Reclassification

With the new scores, 19 of 24 originally deficit ruptures stay deficit. Five move to coordination transitions: China 1966, China 1989, Russia 2022, USA 1929, USA 2021. The three Türkiye ruptures, unclassified before, all come out as deficit. New totals: 25 deficit, 6 coordination.

## Circularity caveat, unchanged

The split is defined by system P just before the rupture, and P is built from the same C, K, S, A the model uses. On the new data, minus same-year mean P alone scores 0.845 (T-2..T) and 0.762 (T-3..T-1), as high as the fitted model (`circularity_context.csv`). So the deficit AUC mostly restates the classification rule. It is a lead that still needs a prospective test, with the split fixed before outcomes are known.

## Limits

Nine societies with ruptures, 7 or 8 usable folds. Intervals are wide and p-values lean on few folds. The pooled gain from 0.58 to 0.65 on the same nine societies is suggestive, not established. The 1976-2025 window has only about 15 ruptures.

## Re-running

`python3 -I scripts/prgap2_rerun.py OUTDIR` with wintermute checked out at /home/claude/wintermute (commit in `run_metadata.json`). Seed 20270101.

## Erratum (2 January 2027)

Line 35's split of 25 deficit crises and 6 coordination transitions should read 22 deficit crises and 9 coordination transitions. The count comes from `ruptures_nine_societies_reclassified_new_data.csv`, column `New_P_Type`: 31 ruptures in eight societies (China, Egypt, Germany, Iran, Russia, South Africa, Türkiye and the USA). Australia, the ninth society in the analysis panel, records no rupture. The same totals are recovered by applying the published rule, mean system P over T-3 to T-1, to `new_panel_system_features_1800_2026.csv`. The published AUCs in the headline table reproduce from the stored panels and scripts, so they are unaffected by this correction. Existing lines are left unchanged.
