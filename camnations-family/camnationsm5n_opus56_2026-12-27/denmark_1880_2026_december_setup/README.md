# Denmark 1880–2026, December setup, newer scorer model
## What raised Denmark's scores? Exact-prompt rescore, 27 December 2026

**Answer: mostly the changed run design, not the newer model.** Of the +2.21 gap, +1.59 comes from the design and +0.62 from the model. The model part is within the noise between scorers.

## Three runs of Denmark, 1880–2026, five Claude scorers each
| Run | Scorer model | Prompt and design | Mean Node Value | Scorer range |
|---|---|---|---|---|
| A, December | Opus 5.5 | December | 10.27 | 2.89 |
| B, this run | Opus 5.6 | December | 10.89 | 1.99 |
| C, seven-country run | Opus 5.6 | changed, starts in 1800 | 12.48 | 2.20 |

| Step | Node Value | Standard error | Coherence | Capacity | Stress | Abstraction | r, level |
|---|---|---|---|---|---|---|---|
| A to B: model | +0.62 | 0.36 | +0.71 | +0.16 | +0.31 | +0.12 | 0.98 |
| B to C: design | +1.59 | 0.26 | +0.04 | +0.78 | −0.10 | +1.31 | 0.96 |

B uses the December scorer prompt byte for byte and the same six part files. The short agent brief for December's Denmark was not stored, so B's follows the December Egypt brief.

## Which part of the design?
C changed four things at once: start year, a society definition, a stricter brief, and part boundaries. This run does not separate them. The follow-up run in `../denmark_1800_2026_december_setup/` does so in part: the start year is not the cause (−0.42), and the other three together add +2.00.

## Consequences
- Compare levels only between runs with the same setup.
- Shapes and turning points are robust: r 0.93–0.98 between these three runs.

Files: aggregated/ (ENS, ENV), derived/ (JUNO v1.2-Final from raw; 147 years checked against core/juno-v12.js, 0 mismatches), raw/, scripts/, compare_output.txt. No NA cells.

File names carry the setup because older files for the same countries and years exist. In BRIEF.md files, local folder paths were replaced with `<pass folder ID>`.
