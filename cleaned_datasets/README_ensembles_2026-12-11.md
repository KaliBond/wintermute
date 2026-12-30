# Ensemble runs added 11 Dec 2026

These are ensemble-mean (ENS) files and their envelopes (ENV), copied unchanged from Kari's local inbox (`data_input/inbox_2026-12-11`, assembled from Downloads and the Desktop). Each one appears in the tools as its own entry, next to any other runs for the same country. `ingest_dec2026_societies.py` adds them to `cams_index.json`.

Every year has all 8 canonical nodes, and every C/K/S/A value is in 1–10. Each envelope covers exactly the same Society/Year/Node rows as its ensemble file. Model, prompt version and run date are known only as far as the original filename or folder shows them.

| Tool entry | ENS file | ENV file | Original location |
|---|---|---|---|
| India (ensemble 1850-2026) | India_ENS_1850_2026_cam5.csv | India_ENV_1850_2026_cam5.csv | Desktop\HariSeldon\cam5\new_datasets |
| Ukraine (ensemble 1950-2026) | Ukraine_ENS_1950_2026_cam5.csv | Ukraine_ENV_1950_2026_cam5.csv | Desktop\HariSeldon\cam5 |
| United States (CAMNATIONS5 1900-2026) | USA_ENS_1900_2026_camnations5.csv | USA_ENV_1900_2026_camnations5.csv | Downloads |
| United States (Kimi ensemble 2000-2010) | USA_ENS_2000_2010_kimi.csv | USA_ENV_2000_2010_kimi.csv | Desktop\clean\Germany |
| Japan (ensemble 1875-2026) | Japan_ENS_1875_2026_cam5.csv | Japan_ENV_1875_2026_cam5.csv | Desktop\HariSeldon\cam5\new_datasets |
| Japan (cam5 ensemble 1850-2026) | Japan_ENS_1850_2026_cleaned.csv (already in repo) | Japan_ENV_1850_2026_cleaned.csv | — |
| Germany (Kimi ensemble 1980-2026) | Germany_ENS_1980_2026_kimi.csv | none found | Downloads |
| France (ensemble 1770-1820, final) | France_ENS_1770_1820_final.csv | France_ENV_1770_1820_final.csv | Desktop\HariSeldon\civilisation\TEST (BLOCK1/BLOCK2 _FINAL) |
| France (ensemble 1770-1830) | France_ENS_1770_1830.csv | France_ENV_1770_1830.csv | Desktop\HariSeldon\civilisation\TEST (ensemble.csv / envelope.csv) |
| France (Claude cam5 1800-1830) | France_ENS_1800_1830_claude_cam5.csv | none found | OneDrive\Documents |
| Australia (CAMNATIONS5 1800-1899) | Australia_ENS_1800_1899_camnations5.csv | Australia_ENV_1800_1899_camnations5.csv | Downloads\RESULTS |
| Australia (CAMNATIONS5 1900-1930) | Australia_ENS_1900_1930_camnations5.csv | Australia_ENV_1900_1930_camnations5.csv | Downloads |
| Australia (ensemble 1900-2026) | Australia_ENS_1900_2026_ensemble.csv | Australia_ENV_1900_2026_ensemble.csv | Downloads |
| Canada (cam5 ensemble 1900-1950) | Canada_ENS_1900_1950_cam5.csv | Canada_ENV_1900_1950_cam5.csv | Downloads |

The two France 1770s runs share no identical cells, so they are separate runs, not versions of one file. `Germany_ENS_1980_2026_kimi.csv` has a `Node_Value` column and no Bond Strength. The tools use only C/K/S/A.
