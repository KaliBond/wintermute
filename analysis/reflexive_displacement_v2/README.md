# Reflexive Displacement v2 (30 Nov 2026)

These outputs were imported on 11 Dec 2026 from Kari's local working folder (`C:\Kari\newdata\reflexive_displacement_v2`) without changes.

The work validates the original USA reflexive-displacement results and extends them across other societies. The metric definitions are in the docstring of `rd_v2_analysis.py`.

- `rd_v2_analysis.py`: the analysis. Run it with `python -I rd_v2_analysis.py <corpus_dir> <orig_results_dir> <out_dir>`.
- `rd_v2_figures.py`: makes the figures and `comparison_table.csv`. Run it with `python -I rd_v2_figures.py <out_dir>`.
- `validation_reproduction.csv`: the reproduction check against the original USA results.
- `cross_society_results.csv`, `all_series_metrics.csv`, `comparison_table.csv`: the cross-society extension.
- `robustness_grid.csv`, `usa_window_robustness.csv`, `usa_cross_resolution.csv`, `leadlag_differenced.csv`, `envelope_montecarlo.csv`: robustness checks.
- `provenance_orig_annual_vs_corpus_m5n.csv`: compares the original annual USA series with the corpus m5n series.
- `USA_*_reflexive_summary*.csv`: USA summaries, including the corrected quarterly summary.
- `F1`–`F6` PNGs: the figures.

The "original results" folder the script reads (`USA_annual_node_bonds.csv` and others) is not in this repo. As a result, the validation step cannot be re-run from this repo alone.
