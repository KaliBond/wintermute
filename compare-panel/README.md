# Compare and Panel

Two societies side by side, plus a whole-panel view, on the shared JUNO v1.2-Final core.
It replaces CAMS Compare, the Zeitgeist Detector, the Global Stress Dashboard and the
History Atlas view. Those pages stay where they are for now.

- `index.html`, `styles.css`: the page.
- `data.js`: builds everything the page shows from `core/juno-v12.js` and
  `core/data/cams-panel-48.json`. It holds no data and no formula of its own.
- `app.js`: draws. Charts are plain SVG, so no outside library is loaded.
- `notes/old-compare-verdicts.mjs`: compares the old CAMS Compare verdicts with the
  new regimes and writes `notes/OLD_COMPARE_VERDICTS.md`. Run with `node`.

Reference checks are in `core/tests/compare-panel.test.mjs`.

Choices worth knowing:

- The JUNO regime leads; the basin reading is shown second, smaller.
- A missing year is never filled in. Lines break across gaps of more than five years,
  and stepping or playing moves only through scored years.
- In 2026 only 27 of the 48 societies have a score, so the Panel view defaults to each
  society's latest score at or before the chosen year, with that score's year shown.
  "Only that year" lists just the societies scored then.
- Verdict and basin chips have fixed widths sized for the longest labels
  ("Local Node Failure", 18 characters), so the year control never moves.

URL parameters: `a`, `b`, `year`, `view=panel`, `pyear`, `show=year|latest`.
