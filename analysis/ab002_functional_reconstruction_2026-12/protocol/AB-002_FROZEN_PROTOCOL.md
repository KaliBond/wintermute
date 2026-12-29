# AB-002 frozen protocol: can a hidden Paladin be reconstructed from its society?

Frozen: see the UTC time at the foot of AB-002_FREEZE.sha256. Frozen before the analysis script was run on the real panel.
Design by Kari (29 December 2026, five models M1 to M5 and the interpretation table), with design points agreed in the same exchange.
Checksums for this file, the analysis script and the input panel are in AB-002_FREEZE.sha256.

## Question
Hide one Paladin for a decade. Can its hidden biography be recovered, and does it help to know the other seven
as named functions, rather than as a common average, as anonymous trajectories, or as the same functions in another society?

## What AB-002 tests, and what it does not
AB-002 asks whether the scored record contains recoverable relational information. Every Paladin-year was scored
by scorers who knew the whole history, so hiding a Paladin in the data does not hide it from the scorer. A win
shows the architecture is in the record. Whether that information comes from history or from shared scorer priors
is the question for the later withheld-evidence test. The halo check (96 per cent of cross-Paladin co-movement
survives crossing independent passes) is a point estimate under the halo model, not a bound on scorer influence.

## Material
- Input: /mnt/project-files/bound_panel_10_1976_2026/CAMS_panel10_1976_2026_ENS.csv (SHA256 in the freeze file).
  Ten societies (USA, China, Vietnam, Australia, Russia, Germany, Türkiye, Iran run 2, Egypt, South Africa),
  1976 to 2026, eight Paladins, five-pass ensemble means.
- Quantity reconstructed: Node Value V = C + K - S + 0.5A, recomputed from the raw means (unrounded).
- Russia and USA carry 1999 to 2000 file-join seams. They stay in the primary analysis; a sensitivity drops them.
- 2026 is provisional in every source. It stays in the primary analysis; a sensitivity drops it.

## Hidden Paladin-decades
- Five blocks, each with an observed anchor year before it: anchor 1976 hides 1977 to 1986; 1986 hides 1987 to 1996;
  1996 hides 1997 to 2006; 2006 hides 2007 to 2016; 2016 hides 2017 to 2026.
- 10 societies x 8 Paladins x 5 blocks = 400 hidden Paladin-decades, 4,000 Paladin-years. Every model is scored
  on exactly the same cells.
- Within a hidden block the target Paladin is unseen at every year; only its history up to and including the anchor
  year is available. The other seven are observed in the hidden years.

## Models
One ridge regression per target Paladin, pooled across training societies, with a separate weight for each named
input (identity-sensitive; no sums, sorts or symmetric features in M3, M4, M5). Target: the change of the hidden
Paladin from its anchor value. Prediction: anchor value plus predicted change.

| Model | Inputs |
|---|---|
| M1 Biography | own anchor value; own drift (anchor minus own mean up to the anchor); horizon h = 1 to 10; h x drift |
| M2 Collective | M1 + mean change since the anchor of the other seven (1 extra input) |
| M3 Architecture | M1 + change since the anchor of each of the other seven, each in its named slot (7 extra inputs) |
| M4 Foreign | M1 + the same seven named changes, same years and anchor, from another society (7 extra inputs) |
| M5 Anonymous | M1 + the correct seven changes, with slot identities reassigned by a random permutation drawn separately for every society-block (7 extra inputs) |
| M0 Persistence | descriptive only: hidden values equal the anchor value |

- M4 donors: cyclic offsets k = 1 to 9 (donor of society i is society i + k mod 10), so each society is paired with
  each of the nine others once and training rows use foreign inputs too. The M4 squared error of each cell is
  averaged over the nine donors.
- M5 permutations: drawn for training and test rows alike, so the model cannot learn the new names. The M5 squared
  error of each cell is averaged over 200 permutation seeds (master seed 20261229).
- M3, M4 and M5 have identical input counts and identical fitting. M2 versus M3 is guarded by the penalty and by
  out-of-sample scoring; M5 also serves as a complexity-matched control for M2 (seven inputs carrying, in effect,
  only collective information).

## Fitting and validation
- Primary validation: leave one society out. For each target Paladin and each held-out society, the model is fitted
  on the other nine societies (all blocks) and predicts all five hidden blocks of the held-out society. The held-out
  society never enters fitting, standardisation or penalty choice.
- Preprocessing (standardising inputs, centring the target) uses training rows only.
- Ridge penalty chosen from 13 values, 10^-3 to 10^3, by grouped inner cross-validation over the training societies,
  then refitted on all training rows.

## Experimental unit and tests
The society. There are 10 units. The 400 reconstructions are repeated observations within ten societies.
- Per society: MSE over its 400 Paladin-years for each model.
- Statistic for model A against model B: d = ln MSE_B minus ln MSE_A, per society. Reported as the mean of d,
  the RMSE reduction 1 - exp(-mean d / 2), a 95% bootstrap interval over societies (10,000 resamples) and the
  number of societies where A wins.
- Test: exact one-sided sign-flip test over the 2^10 = 1,024 sign patterns of d (minimum p = 1/1,024).

## Hypotheses
| Test | Meaning if supported |
|---|---|
| H1 M2 beats M1 | collective history carries additional information |
| H2 M3 beats M2 | differentiated functional trajectories carry additional information |
| H3 M3 beats M4 | the information is society-specific |
| H4 M3 beats M5 | the identities of the functions matter |
| H5 M3 beats M1 | the full architecture beats biography alone |

## Primary endpoint and decision
Strong evidence for recoverable functional architecture within the record if M3 beats all four other models:
H2, H3, H4 and H5 each have one-sided p <= 0.05. This is an intersection-union test, so no multiplicity correction
is applied. If any of the four fails, the strong claim is not shown and each hypothesis is reported on its own.
H1 is reported with the same test.

## Sensitivities (pre-specified, not decisive)
1. Russia and USA dropped (8 societies, 256 sign patterns).
2. 2026 dropped from fitting and scoring.
3. Leave one block out (all societies' block b held out, fitted on the other four blocks), testing generalisation across time.
4. Ordinary least squares (no penalty).
Sensitivities use 50 permutation seeds for M5.

## Reconstruction errors (retained; descriptive)
- All predictions and squared errors for every cell and model are saved.
- Per Paladin: RMSE under each model; skill 1 - MSE_M3/MSE_M1 (predictability from the society) and
  1 - MSE_M3/MSE_M5 (value of identity); societies where M3 beats M5, with the sign-flip p per Paladin.
  The most predictable and the most autonomous Paladins are read from these.
- Crisis years: year t of a society is a crisis year if the mean of its eight Node Values falls by 1.0 or more from
  t - 1. (This classifies years only; it is never an input.) Per society with at least one crisis year: M3 error and
  skill against M1 and against M5 in crisis and calm years; sign-flip test of whether skill is higher in crises.
  Per Paladin: skill against M1 in crisis and calm years.
- By block: RMSE of each model per block.

## Integration measure (exploratory)
Per society, integration skill = 1 - MSE_M3/MSE_M1. Compared with the Gaussian multi-information (total correlation)
of the eight Paladins' year-to-year changes, -0.5 ln det R, and with the mean squared multiple correlation of each
Paladin's changes on the other seven, by Spearman correlation across the ten societies. No test; read as description.

## Pre-freeze checks
The script was run only on synthetic panels before the freeze: one with unequal loadings and a named coupling
(M3 beat M5, as built in) and one null with equal loadings and no couplings (M3 did not beat M2 or M5, so the test
does not favour M3 by construction). No model was fitted to the real panel before the freeze. The panel's descriptive
README (levels, seams) had been read.

## Order
1. Write AB-002_FREEZE.sha256 with this file, the script and the panel.
2. Run analysis/run_ab002.py unchanged on the panel with --seeds 200 --sens-seeds 50.
3. Any change after the freeze goes to DEVIATIONS.md with a UTC time and reason.

## Next step
Whatever the result, the withheld-evidence test is still needed to separate history from scorer priors.
