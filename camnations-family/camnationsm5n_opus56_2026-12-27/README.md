# camnationsm5n, Opus 5.6 runs, 27 December 2026

Eleven series scored by Claude alone (Opus 5.6), five separate passes each, with the same instrument as the earlier December runs (CAMS RAW SCORER: COUNTRIES v1.2-OPT). They sit beside the Opus 5.5 runs in `../camnationsm5n_claude_2026-12/` and replace none of them.

| Folder | Series | Setup | Use |
|---|---|---|---|
| `seven_countries_1800_2026_revised_setup/` | Denmark, Netherlands, Ireland, Spain, Latvia, Portugal, Lithuania, 1800–2026 | Revised | New data. Levels compare within these seven only |
| `china_egypt_1800_2026_december_setup/` | China, Egypt, 1800–2026 | December | Test of the newer scorer model |
| `denmark_1880_2026_december_setup/` | Denmark, 1880–2026 | December | Test of the newer scorer model |
| `denmark_1800_2026_december_setup/` | Denmark, 1800–2026 | December | Test of the start year |

**Revised setup** means three changes from the December one: a society-definition section in the prompt, a stricter brief with a hand-written yearly grid, and different part files. For Denmark it raises the average Node Value by about 2 points. **Do not mix levels across setups.** There are two Denmark 1800–2026 series here; the setup in the file name tells them apart.

What differs between runs, and what can be compared: [scoring differences report](../../reports/seven-countries-scoring-differences-2026-12/).

Each folder has `aggregated/` (ENS ensemble mean, ENV envelope), `derived/` (JUNO v1.2-Final from mean raw scores), `raw/` (every pass, with its brief) and `scripts/`. Bond Strength in `aggregated/` is the skill's exponential form and differs from the JUNO one in `derived/`.

These series are not in `cleaned_datasets/cams_index.json`, the Explore panel or the JUNO panel, so no tool shows them yet.
