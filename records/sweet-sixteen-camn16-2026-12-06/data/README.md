# Sweet Sixteen (CAMN16): data and scripts

Supplement to the paper at https://neuralnations.org/sweet-sixteen-camn16 (6 December 2026, Kari McKern).

## runs/
Five-rater CAMN16 ensembles. For each run:
- `*_ENS.csv`: one row per case, with the 19 metric means, dimension means (C, K, A, S), MM = K − S and Kabs.
- `*_ENV.csv`: per-metric SD, min, max, rater count, NA rate and tier-C share.
- `*_passes.csv`: every raw score with rater, model, evidence tier and note.

Runs: Rome (27 BCE–476), eight further empires (Song, Abbasid, Inca, Ottoman, Mughal, Aztec, Mali, Russia), China all regimes (65 polity-years, 1700 BCE–2020) and Origins (22 polity-years across China, Mesopotamia, Egypt and the Indus, 3300–1000 BCE).
`CAMN16_nine_empires_*_combined.csv` pools Rome and the eight empires.
`Rome_blind_*` holds the blind-arm comparison and its key. The blind arm leaked (40/40 re-identification); see the paper's Limits section.

In these files, A1–A4 are Activity metrics. They are not core CAMS Abstraction; see the crosswalk in the paper.

## charts/
The data behind the four figures in the paper.

## calibration/
`war_tagged.csv` and `war_vs_cams.csv` are derived from the Brecke Conflict Catalog (https://brecke.inta.gatech.edu/research/conflict). The raw catalogue is not redistributed here.

## scripts/
The analysis scripts as run. Paths point to the original workspace, so edit them before re-running.
Seshat SPC comes from `seshat_data.json` in this repository. Coin fineness comes from the Klio debasement tables (University of Oregon). Temperature is from Ge et al. 2003 (NOAA), and urbanisation from Xu, van Leeuwen and van Zanden.

## Integrity
`SHA256SUMS.txt` lists a digest for every file in this folder.
