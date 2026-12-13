# E05-P1 deviations (append-only)

- 2026-12-14 AEDT. The draft's "approve protocol" step was done by Kari's instruction to design and execute; the thresholds are the draft's own, unchanged.
- 2026-12-14 AEDT. The World Bank API host is not reachable from the analysis environment. The WDI retrieval step therefore waits on either network access to the API or the WDI bulk CSV being supplied. The analysis was frozen before any WDI value was seen.
- 2026-12-14 AEDT. retrieve_wdi.py changed after the freeze, before any WDI value was seen: the bulk route now also reads the four per-indicator CSV downloads from data.worldbank.org (metadata lines skipped), takes several files, and records each file's hash. Indicators, years, countries and output format are unchanged, and analysis.py and the predictions are untouched. Tested on a synthetic file only.
