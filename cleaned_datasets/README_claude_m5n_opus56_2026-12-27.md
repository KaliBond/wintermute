# Claude Opus 5.6 CAMNATIONSM5N runs added 27 Dec 2026

Eleven series, five separate Claude (Opus 5.6) passes each. The setup is part of every file name. **Compare levels only between files with the same setup.** Files from 16–25 December without `opus56` in the name were scored by Opus 5.5 and are unchanged.

| Country | Years | Setup | ENS file | ENV file |
|---|---|---|---|---|
| China | 1800–2026 | December | China_ENS_1800_2026_claude_m5n_opus56_december_setup.csv | China_ENV_1800_2026_claude_m5n_opus56_december_setup.csv |
| Denmark | 1800–2026 | December | Denmark_ENS_1800_2026_claude_m5n_opus56_december_setup.csv | Denmark_ENV_1800_2026_claude_m5n_opus56_december_setup.csv |
| Denmark | 1800–2026 | Revised | Denmark_ENS_1800_2026_claude_m5n_opus56_revised_setup.csv | Denmark_ENV_1800_2026_claude_m5n_opus56_revised_setup.csv |
| Denmark | 1880–2026 | December | Denmark_ENS_1880_2026_claude_m5n_opus56_december_setup.csv | Denmark_ENV_1880_2026_claude_m5n_opus56_december_setup.csv |
| Egypt | 1800–2026 | December | Egypt_ENS_1800_2026_claude_m5n_opus56_december_setup.csv | Egypt_ENV_1800_2026_claude_m5n_opus56_december_setup.csv |
| Ireland | 1800–2026 | Revised | Ireland_ENS_1800_2026_claude_m5n_opus56_revised_setup.csv | Ireland_ENV_1800_2026_claude_m5n_opus56_revised_setup.csv |
| Latvia | 1800–2026 | Revised | Latvia_ENS_1800_2026_claude_m5n_opus56_revised_setup.csv | Latvia_ENV_1800_2026_claude_m5n_opus56_revised_setup.csv |
| Lithuania | 1800–2026 | Revised | Lithuania_ENS_1800_2026_claude_m5n_opus56_revised_setup.csv | Lithuania_ENV_1800_2026_claude_m5n_opus56_revised_setup.csv |
| Netherlands | 1800–2026 | Revised | Netherlands_ENS_1800_2026_claude_m5n_opus56_revised_setup.csv | Netherlands_ENV_1800_2026_claude_m5n_opus56_revised_setup.csv |
| Portugal | 1800–2026 | Revised | Portugal_ENS_1800_2026_claude_m5n_opus56_revised_setup.csv | Portugal_ENV_1800_2026_claude_m5n_opus56_revised_setup.csv |
| Spain | 1800–2026 | Revised | Spain_ENS_1800_2026_claude_m5n_opus56_revised_setup.csv | Spain_ENV_1800_2026_claude_m5n_opus56_revised_setup.csv |

- **Revised setup:** society definition in the prompt, stricter brief, different part files. It raises Denmark by about 2 Node Value points; its effect on the other six is untested.
- **December setup:** the earlier December prompt, used to test the newer scorer model and the start year.
- NA cells are kept: Latvia, Lithuania and Portugal (Craft, 1800–1855) and Egypt (1802–04, 1806–08).
- ENV files carry the run's README as `#` rows below the data, as in the earlier December files.

Raw passes, prompts and scripts: `camnations-family/camnationsm5n_opus56_2026-12-27/`. Report: `reports/seven-countries-scoring-differences-2026-12/`.
