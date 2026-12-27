# Seven countries and scoring differences, December 2026

`index.html` is a single file with all plots embedded. Text lives in `report.md`.
`figures/` is not committed (the repo ignores PNG files); `plots.py` recreates it.

Rebuild from the repo root:

    python reports/seven-countries-scoring-differences-2026-12/differences.py
    python reports/seven-countries-scoring-differences-2026-12/plots.py
    python reports/seven-countries-scoring-differences-2026-12/build_report.py

Needs pandas, numpy, matplotlib, markdown and pillow. Every number in the "Scoring differences"
section except the memory table comes from `differences.py`, which reads the raw scoring passes and
writes `data/`. Seam, agreement and earlier-series figures come from `checks_output.txt`, and the
memory table from `memory_output.txt`, both in `camnations-family/camnationsm5n_opus56_2026-12-27/`.
Numbers in `report.md` are written by hand, so check them if the scores change.
