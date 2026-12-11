# Bond-formula sensitivity experiment (30 Nov 2026)

These outputs were imported on 11 Dec 2026 from Kari's local working folder (`C:\Kari\newdata\bond_formula_experiment`) without changes.

The experiment recomputes Bond Strength from the ensemble-mean C/K/S/A under two formulas:

- **CORPUS** (camnationsm5 legacy): `B_ij = (0.6·Ci·Cj + 0.4·Ai·Aj) · exp(-(Si+Sj)/20)`
- **CCALC** (cams-calc JUNO v1.2): `q = (0.6C + 0.4A)/10`, `B_ij = sqrt(qi·qj) · 2^(-(Si+Sj)/10)`

It then compares the two formulas' series, turning points, node ranks and tier flags across the datasets listed in `summary.csv`.

- `bond_formula_experiment.py`: the script, unchanged. It expects the local folder layout (`<root>/wintermute`, `<root>/newdata`) and was not run from this repo.
- `summary.csv`: one row per dataset.
- `yearly_both_formulas.csv`, `node_bs_both_formulas.csv`: series computed under both formulas.
- `node_spearman.csv`, `tier2_thresholds.csv`: supporting tables.
- `plot1_*.png`, `plot2_*.png`: the figures.
