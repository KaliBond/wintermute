/* Compare and Panel: data layer on the shared core.
   Reads the one shared panel (core/data/cams-panel-48.json) and computes every
   derived value with the shared kernel (core/juno-v12.js). Nothing here has its own
   formula: V̄, V_min, s_min, B̄, λ2, the JUNO v1.2-Final regime and the basin reading
   all come from JUNO.evaluate. No year is filled from its neighbours.

   Works in the browser (window.ComparePanel) and as a CommonJS module for the
   reference checks in core/tests/compare-panel.test.mjs. */
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.ComparePanel = factory();
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  const PANEL_URL = "../core/data/cams-panel-48.json";
  /* Companion panel: the December 2026 Claude m5n runs, same format, merged with JUNO.mergePanels. */
  const COMPANION_URL = "../core/data/cams-panel-claude-m5n.json";

  /* Same order and colours as the Society Instrument, so a regime looks the same in both tools. */
  const REGIME_ORDER = Object.freeze([
    "Stable Adaptive", "Strained", "Unclassified", "Local Node Failure",
    "Systemic Crisis", "Freeze/Collapse", "Phantom Type II",
  ]);
  const REGIME_COLOR = Object.freeze({
    "Stable Adaptive": "#46c08a",
    "Strained": "#e0a83e",
    "Unclassified": "#8b98a5",
    "Local Node Failure": "#9d7bd0",
    "Systemic Crisis": "#e05d44",
    "Freeze/Collapse": "#7fc4e8",
    "Phantom Type II": "#d063a8",
  });
  /* The year-level readouts the tool shows, all straight from the kernel's metrics. */
  const METRICS = Object.freeze({
    Vbar: { label: "V̄", name: "Mean node value", digits: 2 },
    Vmin: { label: "V_min", name: "Weakest node value", digits: 2 },
    smin: { label: "s_min", name: "Lowest cognitive activation", digits: 3 },
    Bbar: { label: "B̄", name: "Mean bond strength", digits: 3 },
    lambda2: { label: "λ₂", name: "Algebraic connectivity", digits: 3 },
    Vstd: { label: "σV", name: "Spread of node values", digits: 2 },
  });
  const METRIC_KEYS = Object.freeze(Object.keys(METRICS));

  /* Every society's years with the kernel's verdict, basin and metrics. */
  function buildCompareData(panel, JUNO) {
    const nodes = panel.nodes;
    const societies = {};
    let observations = 0;
    for (const [name, p] of Object.entries(panel.societies)) {
      const s = { name, years: [...p.years], regime: [], basin: [], V: [], source: p.source };
      for (const key of METRIC_KEYS) s[key] = [];
      for (let k = 0; k < p.years.length; k++) {
        const r = JUNO.evaluate(nodes, p.C[k], p.K[k], p.S[k], p.A[k]);
        if (!REGIME_ORDER.includes(r.regime)) throw new Error(`Unknown regime from kernel: ${r.regime}`);
        s.regime.push(r.regime);
        s.basin.push(r.basin.label);
        s.V.push(r.metrics.V);
        for (const key of METRIC_KEYS) s[key].push(r.metrics[key]);
      }
      observations += s.years.length;
      societies[name] = s;
    }
    const all = Object.values(societies);
    return {
      meta: {
        panel: panel.meta.id, panelVersion: panel.meta.version, built: panel.meta.built,
        formalism: JUNO.FORMALISM, kernelVersion: JUNO.KERNEL_VERSION,
        societies: all.length, observations,
        yearMin: Math.min(...all.map((s) => s.years[0])),
        yearMax: Math.max(...all.map((s) => s.years[s.years.length - 1])),
      },
      nodes,
      names: Object.keys(societies).sort((a, b) => a.localeCompare(b)),
      societies,
    };
  }

  /* Index of a year in a society's record, or -1 when the society has no score that year. */
  const indexOf = (s, year) => s.years.indexOf(year);

  /* The year in the record nearest to `year` (ties go to the earlier year). Used only to
     place a marker; a readout for a year the society lacks says so instead of borrowing one. */
  function nearestYear(s, year) {
    let best = s.years[0];
    for (const y of s.years) if (Math.abs(y - year) < Math.abs(best - year)) best = y;
    return best;
  }

  /* Years in which the JUNO regime changes from the previous scored year. */
  function regimeChanges(s) {
    const out = [];
    for (let k = 1; k < s.years.length; k++) {
      if (s.regime[k] !== s.regime[k - 1]) {
        out.push({ year: s.years[k], from: s.regime[k - 1], to: s.regime[k], gap: s.years[k] - s.years[k - 1] });
      }
    }
    return out;
  }

  /* Years both societies have, with the difference A − B for one metric. */
  function divergence(a, b, key) {
    const out = [];
    for (let k = 0; k < a.years.length; k++) {
      const j = indexOf(b, a.years[k]);
      if (j >= 0) out.push({ year: a.years[k], value: a[key][k] - b[key][j] });
    }
    return out;
  }

  /* Every society's state in one year. Societies without a score that year are listed
     separately, never given a neighbouring year's values. */
  function panelAtYear(data, year) {
    const rows = [], missing = [];
    for (const name of data.names) {
      const s = data.societies[name], k = indexOf(s, year);
      if (k < 0) { missing.push(name); continue; }
      const row = { society: name, year, regime: s.regime[k], basin: s.basin[k] };
      for (const key of METRIC_KEYS) row[key] = s[key][k];
      rows.push(row);
    }
    const counts = Object.fromEntries(REGIME_ORDER.map((r) => [r, 0]));
    for (const r of rows) counts[r.regime]++;
    return { year, rows, missing, counts };
  }

  /* Regime counts for every year of the panel (the panel's history at a glance). */
  function regimeHistory(data) {
    const out = [];
    for (let y = data.meta.yearMin; y <= data.meta.yearMax; y++) {
      const counts = Object.fromEntries(REGIME_ORDER.map((r) => [r, 0]));
      let n = 0;
      for (const name of data.names) {
        const s = data.societies[name], k = indexOf(s, y);
        if (k >= 0) { counts[s.regime[k]]++; n++; }
      }
      out.push({ year: y, n, counts });
    }
    return out;
  }

  /* Nearest society-years in other societies, measured on the four classifier inputs
     (V̄, V_min, s_min, B̄), each scaled by its spread across the whole panel.
     A descriptive look-up of similar states, not a forecast and not the classifier. */
  const ANALOGUE_KEYS = Object.freeze(["Vbar", "Vmin", "smin", "Bbar"]);
  function analogueScale(data) {
    const scale = {};
    for (const key of ANALOGUE_KEYS) {
      let n = 0, sum = 0, sq = 0;
      for (const s of Object.values(data.societies)) for (const v of s[key]) { n++; sum += v; sq += v * v; }
      const m = sum / n;
      scale[key] = Math.sqrt(Math.max(sq / n - m * m, 1e-12));
    }
    return scale;
  }
  function analogues(data, name, year, count = 5, scale = analogueScale(data)) {
    const s = data.societies[name], k = indexOf(s, year);
    if (k < 0) return [];
    const best = [];
    for (const other of data.names) {
      if (other === name) continue;
      const o = data.societies[other];
      let pick = null;
      for (let j = 0; j < o.years.length; j++) {
        let d = 0;
        for (const key of ANALOGUE_KEYS) d += ((o[key][j] - s[key][k]) / scale[key]) ** 2;
        d = Math.sqrt(d);
        if (!pick || d < pick.distance) pick = { society: other, year: o.years[j], distance: d, regime: o.regime[j] };
      }
      if (pick) best.push(pick);
    }
    // One closest year per other society, so a single long record cannot fill the list.
    best.sort((x, y) => x.distance - y.distance || x.society.localeCompare(y.society));
    return best.slice(0, count);
  }

  const api = {
    PANEL_URL, COMPANION_URL, REGIME_ORDER, REGIME_COLOR, METRICS, METRIC_KEYS, ANALOGUE_KEYS,
    buildCompareData, indexOf, nearestYear, regimeChanges, divergence,
    panelAtYear, regimeHistory, analogueScale, analogues,
  };
  return Object.freeze(api);
});
