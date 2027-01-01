# Shared core for the Explore tools

One panel file, one compute kernel and one regime classifier, for every rebuilt tool on neuralnations.org/explore. This is the first step of the Explore tools rebuild plan (13 December 2026). The first page built on it is the Society Instrument (`society-instrument/`).

| File | What it is |
|---|---|
| `juno-v12.js` | The JUNO v1.2-Final kernel, regime classifier and basin reading. Plain browser script (`window.JUNO`) or CommonJS module. No dependencies. |
| `data/cams-panel-48.json` | The public panel: the Social Dynamics Reference Library's 48 societies, 1750 to 2026, 5,548 society-years. Raw scores only. |
| `build-panel.mjs` | Rebuilds the panel file from its sources. |
| `data/cams-panel-claude-m5n.json` | Companion panel: the December 2026 Claude-only camnationsm5n runs (63 series, 10,755 society-years), same format. Raw scores only. |
| `build-panel-claude.mjs` | Rebuilds the companion panel from the runs' ENS files in `cleaned_datasets/`. |
| `reconcile/` | Compares the data each current tool reads with the panel (`RECONCILIATION.md`). |
| `tests/` | Reference checks. Run `node --test "core/tests/*.test.mjs"` (Node 20 or later). |

## Canonical inputs

Each society-year has eight nodes, always held in this order in the panel file:

`Archive, Craft, Flow, Hands, Helm, Lore, Shield, Stewards`

Each node carries four raw scores from the CAMS scoring rubric:

| Symbol | Score | Panel key |
|---|---|---|
| C | Coherence | `C` |
| K | Capacity | `K` |
| S | Stress | `S` |
| A | Abstraction | `A` |

A society-year is in the panel only when all eight nodes have all four scores. Missing years are never filled from neighbouring years, and nothing is smoothed.

## Canonical formulas (JUNO v1.2-Final)

The source of truth is `juno/JUNO_v1.2-Final_Formalism.md`, with the bond notes in `juno/CANONICAL_STATUS.md`. If anything here disagrees with those files, they win.

Node level:

- Node viability: `V_i = C + K − S + 0.5·A`
- Cognitive activation: `s_i = (A·C / 100) · sign(K − S) · max(|K − S|, 0.1)`. The clip keeps the sign; when K = S exactly, sign is 0 and so is `s_i`.
- Coupling quality: `q_i = (0.6·C + 0.4·A) / 10`

Bonds and connectivity:

- Bond strength: `B_ij = √(q_i·q_j) · 2^(−(S_i + S_j)/10)` for i ≠ j, and `B_ii = 0`. Bounded to [0, 1]. The matrix is rank-1 (`B_ij = w_i·w_j`), so it carries no pair-specific coupling.
- Mean bond `B̄`: the mean of the 28 unique pairwise bonds (`SBD_Calc` in the unified panel).
- Per-node bond: the mean of a node's 7 off-diagonal bonds (`Bond_Strength_Calc`).
- Algebraic connectivity `λ₂`: the second-smallest eigenvalue of the graph Laplacian `L = D − W`, `W_ij = B_ij`, with no self-loops. A derived diagnostic only: it is not a classifier input and tracks `B̄` closely (formalism §5).

Year level: `V̄` (mean of `V_i`), `V_min`, `s_min`, `B̄`.

## Regime classifier: the verdict

Round `V̄`, `V_min`, `s_min` and `B̄` to 6 decimal places, then test in this order and take the first that holds:

| Regime | Condition |
|---|---|
| Freeze/Collapse | V̄ < 0 and V_min < −3 and B̄ < 0.15 |
| Systemic Crisis | V̄ < 6 and V_min < 0 and B̄ < 0.20 |
| Phantom Type II | s_min < −0.65 |
| Local Node Failure | V_min < 4.0 |
| Stable Adaptive | V̄ > 10 and V_min > 5.0 and B̄ > 0.28 and s_min > −0.25 |
| Strained | 4 ≤ V̄ ≤ 10, or V̄ > 10 failing a Stable condition |
| Unclassified | anything else: a data-integrity tripwire, not a regime |

The order is evaluation order, not a severity ranking. Labels are written exactly as the formalism writes them.

## Basin reading: the secondary label

The basin is the Reference Library's dashboard heuristic, ported unchanged from `sdrl/app.js`. It is not part of JUNO v1.2-Final. Tools show it beside the regime, smaller, never in its place. The two can legitimately differ.

Inputs: `sk = mean(S) / mean(K)`, `b = B̄`, `praetorian = (V_Shield − V_Helm) / (V_Shield + V_Helm)`, `cog_gap = (mean V of Archive, Lore, Stewards − mean V of Craft, Flow, Hands) / 10`.

Rules, first match wins: Peak expansion (b > 0.7, sk < 0.75, praetorian < 0.2); Navigational (sk < 0.95, cog_gap > 0.1, b > 0.4); Mass formation (cog_gap < −0.18, b < 0.3, sk > 1.4); Praetorian (praetorian > 0.35, sk > 1.3); Phantom (b < 0.25, sk > 1.1, cog_gap > 0.15); Archipelago (b < 0.3, sk > 1.15); otherwise Early strain.

## The panel file

`data/cams-panel-48.json` holds `meta`, `nodes` and `societies`. Each society has `years` and four arrays `C`, `K`, `S`, `A` of eight-value rows, plus a `source` note. `meta` carries the panel id, version, build date, formalism, and a SHA-256 for every source file used.

It is built with the same source rules that `sdrl/bootstrap.js` applies in the browser today, so it is exactly the data the Reference Library shows:

1. Start from `juno/JUNO_Unified_Dataset.csv` (48 societies, 5,425 society-years).
2. Where a society has an annual file in `data/nations/` that gives more years and is annual, use it instead. Today that is three societies: Latvia (`Latvia_ENS.csv`), the Philippines (`Philippines.csv`, a single-scorer series), and the USA (the five-pass `USA_v12opt_pass1..5.csv` ensemble: node-year mean of at least three passes, rounded to one decimal place).
3. Keep only complete society-years in 1750 to 2026.

Rebuild after any source changes: `node core/build-panel.mjs --built YYYY-MM-DD`, then bump `PANEL_VERSION` in `build-panel.mjs`. A test fails while the committed file is out of step with its sources.

Every page that reads the panel prints its id, version and build date in its footer.

## Using it in a tool

```html
<script src="/core/juno-v12.js"></script>
<script>
  fetch("/core/data/cams-panel-48.json").then(r => r.json()).then(panel => {
    const rows = JUNO.evaluateSociety(panel, "Australia");
    const last = rows[rows.length - 1];
    // last.regime -> "Strained"; last.basin.label -> "Early strain";
    // last.metrics.Vbar, .Vmin, .smin, .Bbar, .lambda2, .V, .s, .B, .nodeBond
  });
</script>
```

`JUNO.evaluate(nodes, C, K, S, A)` scores a single society-year (for example a user's own scores in the Scorer). It refuses missing values rather than filling them.

## Reference checks

| Test file | What it checks |
|---|---|
| `kernel.test.mjs` | Every operator against hand-worked values; zero diagonal and rank-1 bonds; λ₂ = 8b on a uniform graph; 6 dp rounding at thresholds; classifier precedence. |
| `unified-panel.test.mjs` | V, per-node bond, B̄, λ₂, V̄ and V_min for all 5,425 society-years of the unified panel, within the precision those columns were stored at. |
| `classifier.test.mjs` | All 3,002 v1.2-Final labels in `juno/juno_v12_final_panel.csv` (the blind corpus) reproduce. |
| `society-instrument.test.mjs` | The Society Instrument's loader gives every row the kernel's v1.2-Final verdict and basin, its V̄, σV, V_min, B̄ and λ₂ equal the library's, its `app.js` takes its maths from the kernel (zero diagonal), and the page loads the shared kernel and panel rather than a copy. |
| `reference-library.test.mjs` | Runs the Reference Library's own `sdrl/bootstrap.js` in a sandbox and checks the panel holds the same raw scores, and the core gives the same V̄, V_min, B̄, λ₂ and basin for all 5,548 society-years; regimes agree wherever the library already uses v1.2-Final. Spot checks Australia 2026 (V̄ 8.90, λ₂ 2.008, Strained, Early strain), Germany 2026, USA 2025, Latvia 2025 and the Philippines 2016. |
| `panel-build.test.mjs` | The committed panel file is exactly what the builder makes from the current sources. |

## Known differences from tools as they run today

- **Regime verdicts in the Reference Library.** The library uses v1.2-Final only for its three annual societies. For the other 45 it shows the unified panel's older CAMS v1 labels (`CAMS_v1_Regime`, which includes "Intermediate/uncertain"). Under v1.2-Final, 1,626 of its 5,548 society-years get a different verdict, including the latest year of 15 societies. Germany 2026 is one: shown as "Local node failure", but V_min is 5.2, so v1.2-Final reads Strained.
- **λ₂ in the library's base code.** `sdrl/app.js` on its own puts the self-bond B_ii = 1 into the Laplacian degree, which would add exactly 1 to λ₂. `sdrl/repair.js` replaces that function with the bootstrap's correct one when the page loads, so the live page shows the right value. Any tool that copies `app.js` without `repair.js` would carry the error.
- **η floor.** The library's η floor (in both `app.js` and `bootstrap.js`) averages each node's bonds over eight entries including B_ii = 1. It is not part of the formalism, so the core does not compute it.
- **Basin labels match exactly.** The core reproduces the library's basin for every society-year.

See `reconcile/RECONCILIATION.md` for how the other tools' data compares.

## The companion panel

`data/cams-panel-claude-m5n.json` holds alternative scorings, not replacements: each Claude-only run is its own labelled entry, such as `Russia (Claude m5n 1800-2026)`, beside the reference series for the same country. It has exactly the main panel's format (raw C, K, S, A; complete society-years only; NA years left out, never filled), and its scores match `cleaned_datasets/cams_index.json` value for value. Runs scored by Claude Opus 5.6 carry the model and prompt setup in the label, such as `China (Claude m5n Opus 5.6 1800-2026, december setup)`; compare levels only between runs with the same setup.

The Society Instrument, Dynamics Lab, Compare and Panel, and Narratives load it beside the main panel and combine the two with `JUNO.mergePanels(main, companion)`. The merge never changes the main panel, refuses a name that is in both, and falls back to the main panel alone if the companion file cannot be loaded. Every derived value for these runs comes from the same kernel as the reference series.

Rebuild after adding a run: add it to `RUNS` in `build-panel-claude.mjs`, then `node core/build-panel-claude.mjs`.
