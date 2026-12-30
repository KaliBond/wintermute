# AB-002 functional reconstruction, ten-society CAMS panel 1976 to 2026

Run 29 December 2026 (Sydney) at Kari's request ("write AB-002 as a frozen protocol in the same form as AB-001, then run it on the ten-society panel"). Design (M1 to M5 and the interpretation table) by Kari. Frozen 2026-12-29T08:25:21Z before any model was fitted to the real panel; no deviations (protocol/DEVIATIONS.md).

**Question.** Hide one Paladin for a decade (400 Paladin-decades, 4,000 Paladin-years). Can it be reconstructed from its own earlier biography and from the other seven, and does it matter that the seven are known as named functions of the same society?

**Primary result.** Met. M3 Architecture beats all four other models, society as unit, exact one-sided sign-flip tests over 1,024 patterns:

| Comparison | RMSE | RMSE cut by M3 | 95% CI | Societies | p |
|---|---|---|---|---|---|
| M3 vs M1 Biography | 2.43 to 1.58 | 31.6% | 20.5 to 40.7 | 10/10 | 0.001 |
| M3 vs M2 Collective | 1.66 to 1.58 | 5.4% | -0.3 to 10.1 | 8/10 | 0.044 |
| M3 vs M4 Foreign | 2.45 to 1.58 | 32.1% | 20.7 to 41.3 | 9/10 | 0.002 |
| M3 vs M5 Anonymous | 1.68 to 1.58 | 6.2% | 0.2 to 11.0 | 9/10 | 0.031 |
| M2 vs M1 (H1) | 2.43 to 1.66 | 27.7% | 17.0 to 36.8 | 10/10 | 0.001 |

**How to read it.**
- Most of the recoverable information is collective and society-specific. Knowing the other seven cuts reconstruction error by about 28%, in every society. The same seven functions from another society, in the same years, add nothing (M4 is no better than M1), so this is not a shared response to world events.
- Function identity adds a further, smaller layer: about 5 to 6% over the collective mean or the anonymous seven. This margin is fragile. It holds without 2026 and under leave-one-block-out, but drops to p = 0.078 (6 of 8 societies) without Russia and USA, and M3 vs M2 is p = 0.068 under unpenalised least squares. Australia goes the other way: the architecture learned from the other nine fits it badly (M3 worse than M2 and M5), and China is a near tie.
- M5 behaves like M2 (0.8% apart): seven trajectories without stable identities carry about the same information as their average.

**Reconstruction errors.**
- Most recoverable from the society (M3 vs M1): Archive 72%, Stewards 70%, Flow 69%, Helm 68%. Most autonomous: Shield 23%, then Hands 48%.
- Identity matters most for Flow (35% of error removed by knowing which function is which, 8 of 10 societies, p = 0.009), Stewards (27%, p = 0.013) and Archive (17%, p = 0.021). For Craft and Shield identity adds nothing.
- Crises (years when the mean Node Value falls by 1.0 or more; 3 to 8 per society): no consistent change in reconstructability (higher in 6 of 10 societies, p = 0.47). Shield and Lore become more recoverable in crisis years (Shield 49% against 17% in calm years).

**Integration (exploratory).** Per-society integration skill (1 - MSE M3 / MSE M1) runs from 0.01 in Australia to 0.76 in Iran and tracks the Gaussian multi-information of the eight Paladins' yearly changes (Spearman 0.82; 0.84 with mean squared multiple correlation). Both are built from the same co-movement, so this confirms that reconstructability behaves like multi-information; it is not independent evidence.

**Limits.** AB-002 shows relational information is in the scored record. Every Paladin-year was scored by scorers who knew the whole history, so it cannot separate history from shared scorer priors; that is the withheld-evidence test. The halo figure (96% survives crossing passes) is a point estimate under the halo model, not a bound. Ten societies is a small number of units: the identity layer passes at 0.05 but would not survive a stricter threshold.

## In this repository
The input panel is `analysis/bound_panel_10_1976_2026/CAMS_panel10_1976_2026_ENS.csv` (same SHA256 as in `protocol/AB-002_FREEZE.sha256`, where it is listed by its project-folder path). To check the freeze, run `sha256sum -c AB-002_FREEZE.sha256` inside `protocol/` for the protocol and script. To rerun: `python3 protocol/analysis/run_ab002.py --panel analysis/bound_panel_10_1976_2026/CAMS_panel10_1976_2026_ENS.csv --out results --seeds 200 --sens-seeds 50` (numpy and pandas only). The AB-001 narrator test that came before it is not in this repository.

## Files
- `protocol/AB-002_FROZEN_PROTOCOL.md`, `AB-002_FREEZE.sha256` (+ its own checksum), `DEVIATIONS.md`, `analysis/run_ab002.py` (frozen; includes the synthetic tests run before the freeze)
- `results/comparisons.csv` all tests, main and four sensitivities; `ab002_results.json` decision and summary; `society_mse_main.csv`; `per_paladin.csv`; `per_society_integration.csv` (with multi-information and per-Paladin SMC); `crisis.csv`, `crisis_by_paladin.csv`; `rmse_by_block.csv`; `predictions_main_LOSO.csv.gz` every cell, model, prediction and squared error (M4 averaged over nine donors, M5 over 200 permutations)
- `figures/fig1_rmse_by_model.png`, `fig2_per_paladin.png`, `fig3_integration_vs_multiinformation.png`; `scripts/make_figures_ab002.py` (written after the run, descriptive)
