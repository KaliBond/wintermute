/* Dynamics Lab data layer.
   Reads the one shared panel (core/data/cams-panel-48.json) and computes every
   derived value with the shared kernel (core/juno-v12.js). Nothing here restates a
   JUNO formula: node values, bonds, λ2, the regime verdict and the basin all come
   from the kernel. What this file adds is bookkeeping for the lab's views:
   per-society series, regime transitions between successive scored observations,
   an ordered trace of the classifier's checks, and a one-year what-if recalculation.
   No year is filled from its neighbours. Works in the browser (window.DynamicsLab)
   and as a CommonJS module for the reference checks. */
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.DynamicsLab = factory();
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  const PANEL_URL = "../core/data/cams-panel-48.json";
  /* Companion panel: the December 2026 Claude m5n runs, same format, merged with JUNO.mergePanels. */
  const COMPANION_URL = "../core/data/cams-panel-claude-m5n.json";
  const SCORE_KEYS = ["C", "K", "S", "A"];

  /* Year-level quantities the lab can plot. Each reads a kernel result. */
  const MEASURES = Object.freeze({
    Vbar: { label: "V̄ mean node value", short: "V̄", get: (e) => e.metrics.Vbar },
    Vmin: { label: "V_min weakest node value", short: "V_min", get: (e) => e.metrics.Vmin },
    smin: { label: "s_min lowest activation", short: "s_min", get: (e) => e.metrics.smin },
    Bbar: { label: "B̄ mean bond", short: "B̄", get: (e) => e.metrics.Bbar },
    lambda2: { label: "λ₂ algebraic connectivity", short: "λ₂", get: (e) => e.metrics.lambda2 },
    sk: { label: "S/K stress over capacity", short: "S/K", get: (e) => e.basin.inputs.sk },
  });

  /* Classifier thresholds per measure, for drawing boundary lines. Read from the
     same rules that classifierTrace() spells out below. */
  const THRESHOLDS = Object.freeze({
    Vbar: [0, 4, 6, 10],
    Vmin: [-3, 0, 4, 5],
    smin: [-0.65, -0.25],
    Bbar: [0.15, 0.2, 0.28],
    lambda2: [],
    sk: [],
  });

  /* The regime classifier's rules, in its evaluation order, written as named
     conditions so the lab can show which ones hold. classifyRegime() in the kernel
     is the verdict; the reference checks prove this trace always agrees with it.
     The Strained rule "4 ≤ V̄ ≤ 10, or V̄ > 10" is the same set as V̄ ≥ 4. */
  const RULES = Object.freeze([
    { regime: "Freeze/Collapse", when: [["Vbar", "<", 0], ["Vmin", "<", -3], ["Bbar", "<", 0.15]] },
    { regime: "Systemic Crisis", when: [["Vbar", "<", 6], ["Vmin", "<", 0], ["Bbar", "<", 0.2]] },
    { regime: "Phantom Type II", when: [["smin", "<", -0.65]] },
    { regime: "Local Node Failure", when: [["Vmin", "<", 4]] },
    { regime: "Stable Adaptive", when: [["Vbar", ">", 10], ["Vmin", ">", 5], ["Bbar", ">", 0.28], ["smin", ">", -0.25]] },
    { regime: "Strained", when: [["Vbar", ">=", 4]] },
  ]);

  const OPS = { "<": (a, b) => a < b, ">": (a, b) => a > b, ">=": (a, b) => a >= b };

  /* Every rule with every condition, each marked as holding or not, on the
     6-decimal-place aggregates the kernel rounds to. */
  function classifierTrace(metrics, JUNO) {
    const r = {
      Vbar: JUNO.round6(metrics.Vbar), Vmin: JUNO.round6(metrics.Vmin),
      smin: JUNO.round6(metrics.smin), Bbar: JUNO.round6(metrics.Bbar),
    };
    let verdict = null;
    const rules = RULES.map((rule) => {
      const conditions = rule.when.map(([key, op, threshold]) => ({
        key, op, threshold, value: r[key], holds: OPS[op](r[key], threshold),
        margin: r[key] - threshold,
      }));
      const holds = conditions.every((c) => c.holds);
      const first = holds && verdict === null;
      if (first) verdict = rule.regime;
      return { regime: rule.regime, conditions, holds, first };
    });
    return { rules, verdict: verdict || "Unclassified" };
  }

  /* All 48 societies: kernel results per scored observation, plus the series the
     views draw. Regime and basin come straight from JUNO.evaluate. */
  function buildLabData(panel, JUNO) {
    const nodes = panel.nodes.slice();
    const societies = {};
    let observations = 0;
    for (const [name, p] of Object.entries(panel.societies)) {
      const rows = [];
      for (let k = 0; k < p.years.length; k++) {
        const e = JUNO.evaluate(nodes, p.C[k], p.K[k], p.S[k], p.A[k]);
        rows.push({
          year: p.years[k],
          regime: e.regime,
          basin: e.basin.label,
          basinKey: e.basin.key,
          sk: e.basin.inputs.sk,
          Vbar: e.metrics.Vbar, Vmin: e.metrics.Vmin, smin: e.metrics.smin,
          Bbar: e.metrics.Bbar, lambda2: e.metrics.lambda2, Vstd: e.metrics.Vstd,
          V: e.metrics.V, s: e.metrics.s, nodeBond: e.metrics.nodeBond,
          weakest: nodes[e.metrics.V.indexOf(e.metrics.Vmin)],
          C: p.C[k], K: p.K[k], S: p.S[k], A: p.A[k],
        });
      }
      observations += rows.length;
      societies[name] = { name, rows, source: p.source };
    }
    return {
      meta: {
        panel: panel.meta.id, panelVersion: panel.meta.version, built: panel.meta.built,
        formalism: JUNO.FORMALISM, kernelVersion: JUNO.KERNEL_VERSION,
        societies: Object.keys(societies).length, observations,
        yearMin: Math.min(...Object.values(societies).map((s) => s.rows[0].year)),
        yearMax: Math.max(...Object.values(societies).map((s) => s.rows[s.rows.length - 1].year)),
      },
      nodes,
      regimes: JUNO.REGIMES.slice(),
      societies,
      transitions: transitionMatrix(societies, JUNO.REGIMES),
    };
  }

  /* Regime changes between successive scored observations of one society.
     The gap in years is kept, because some sources are not annual. */
  function regimeChanges(society) {
    const out = [];
    const rows = society.rows;
    for (let k = 1; k < rows.length; k++) {
      if (rows[k].regime !== rows[k - 1].regime) {
        out.push({ from: rows[k - 1].regime, to: rows[k].regime,
          fromYear: rows[k - 1].year, year: rows[k].year, gap: rows[k].year - rows[k - 1].year });
      }
    }
    return out;
  }

  /* Counts of regime at one scored observation against regime at the next, over
     the whole panel. Rows are "from", columns "to", in the kernel's REGIMES order. */
  function transitionMatrix(societies, regimes) {
    const idx = Object.fromEntries(regimes.map((r, i) => [r, i]));
    const counts = regimes.map(() => regimes.map(() => 0));
    let pairs = 0;
    for (const s of Object.values(societies)) {
      for (let k = 1; k < s.rows.length; k++) {
        counts[idx[s.rows[k - 1].regime]][idx[s.rows[k].regime]]++;
        pairs++;
      }
    }
    return { regimes: regimes.slice(), counts, pairs };
  }

  /* Change in each node's value since the previous scored observation. */
  function nodeChange(society, k) {
    if (k <= 0) return null;
    const a = society.rows[k - 1], b = society.rows[k];
    return { fromYear: a.year, gap: b.year - a.year,
      dV: b.V.map((v, i) => v - a.V[i]), dVbar: b.Vbar - a.Vbar };
  }

  const clamp10 = (x) => Math.min(10, Math.max(0, x));
  const round1 = (x) => Math.round(x * 10) / 10;

  /* Recalculate one society-year with some scores changed.
     edits: { [node]: { C?: delta, K?: delta, S?: delta, A?: delta } }.
     Changed scores are held to the rubric's 0 to 10 scale and rounded to 0.1.
     This is arithmetic on one year, not a forecast: no other score responds. */
  function whatIf(panel, JUNO, name, year, edits) {
    const p = panel.societies[name];
    if (!p) throw new Error(`Society not in panel: ${name}`);
    const k = p.years.indexOf(year);
    if (k < 0) throw new Error(`${name} has no scored observation for ${year}`);
    const scores = {};
    for (const key of SCORE_KEYS) scores[key] = p[key][k].slice();
    for (const [node, change] of Object.entries(edits || {})) {
      const i = panel.nodes.indexOf(node);
      if (i < 0) throw new Error(`Unknown node: ${node}`);
      for (const key of SCORE_KEYS) {
        const d = change[key];
        if (d === undefined || d === 0) continue;
        if (!Number.isFinite(d)) throw new Error(`Change for ${node} ${key} is not a number`);
        scores[key][i] = round1(clamp10(scores[key][i] + d));
      }
    }
    const before = JUNO.evaluate(panel.nodes, p.C[k], p.K[k], p.S[k], p.A[k]);
    const after = JUNO.evaluate(panel.nodes, scores.C, scores.K, scores.S, scores.A);
    return { before, after, scores };
  }

  return Object.freeze({
    PANEL_URL, COMPANION_URL, MEASURES, THRESHOLDS, RULES,
    buildLabData, classifierTrace, regimeChanges, transitionMatrix, nodeChange, whatIf,
  });
});
