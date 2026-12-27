# Ten-country JUNO report, December 2026

`index.html` is a single file with all plots embedded. Text lives in `report.md`.
`figures/` is not committed (the repo ignores PNG files); `plots.py` recreates it.

Rebuild from the repo root:

    python reports/ten-countries-2026-12/metrics.py
    python reports/ten-countries-2026-12/plots.py
    python reports/ten-countries-2026-12/build_report.py

Needs pandas, numpy, matplotlib, markdown and pillow. Scores are read from
`camnations-family/camnationsm5n_claude_2026-12/`. Labels are JUNO v1.2-Final (`Regime`);
`data/country_metrics.csv` also has v1.0.1 and v1.0-Final for comparison. Numbers in `report.md`
are written by hand, so check them if the scores change.
