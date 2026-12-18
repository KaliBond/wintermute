/* JUNO v1.2-Final shared kernel for the Explore tools.
 *
 * One compute kernel and one regime classifier for every rebuilt tool on
 * neuralnations.org/explore. Source of truth for the equations:
 * juno/JUNO_v1.2-Final_Formalism.md (and juno/CANONICAL_STATUS.md).
 *
 *   V_i  = C + K - S + 0.5 A                                 node viability
 *   s_i  = (A C / 100) * sign(K - S) * max(|K - S|, 0.1)     cognitive activation
 *   q_i  = (0.6 C + 0.4 A) / 10                              coupling quality
 *   B_ij = sqrt(q_i q_j) * 2^(-(S_i + S_j) / 10), i != j      bond strength, B_ii = 0
 *   B̄    = mean of the 28 unique pairwise bonds
 *   λ2   = second-smallest eigenvalue of the graph Laplacian of W_ij = B_ij
 *
 * Regime classifier: aggregates are rounded to 6 decimal places before every
 * threshold comparison (formalism §2), then tested in the precedence order
 * Freeze/Collapse > Systemic Crisis > Phantom Type II > Local Node Failure >
 * Stable Adaptive > Strained, with Unclassified kept as a data-integrity tripwire.
 *
 * The basin reading is a separate, secondary dashboard heuristic, ported
 * unchanged from the Social Dynamics Reference Library (sdrl/app.js). It is not
 * part of the formalism and must always be shown beside the JUNO regime, never
 * in its place.
 *
 * Works as a plain browser script (window.JUNO) and as a CommonJS module.
 * No dependencies.
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.JUNO = factory();
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  const FORMALISM = "JUNO v1.2-Final";
  const KERNEL_VERSION = "1.0.0";

  /* Regime labels exactly as juno/JUNO_v1.2-Final_Formalism.md §3 writes them. */
  const REGIMES = Object.freeze([
    "Freeze/Collapse",
    "Systemic Crisis",
    "Phantom Type II",
    "Local Node Failure",
    "Stable Adaptive",
    "Strained",
    "Unclassified",
  ]);

  /* Functional layers used by the basin heuristic (as in the Reference Library). */
  const LAYERS = Object.freeze({
    cognitive: Object.freeze(["Archive", "Lore", "Stewards"]),
    executive: Object.freeze(["Helm", "Shield"]),
    material: Object.freeze(["Craft", "Flow", "Hands"]),
  });

  const round6 = (x) => Math.round(x * 1e6) / 1e6;
  const mean = (a) => a.reduce((x, y) => x + y, 0) / a.length;

  /* ---------------- node operators ---------------- */

  const nodeValue = (C, K, S, A) => C + K - S + 0.5 * A;

  function activation(C, K, S, A) {
    const delta = K - S;
    return ((A * C) / 100) * Math.sign(delta) * Math.max(Math.abs(delta), 0.1);
  }

  const quality = (C, A) => (0.6 * C + 0.4 * A) / 10;

  /* ---------------- bonds and connectivity ---------------- */

  /* 8x8 symmetric bond matrix with a zero diagonal (CANONICAL_STATUS.md). */
  function bondMatrix(C, S, A) {
    const n = C.length;
    const q = C.map((c, i) => quality(c, A[i]));
    const B = Array.from({ length: n }, () => new Array(n).fill(0));
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        B[i][j] = B[j][i] = Math.sqrt(q[i] * q[j]) * Math.pow(2, -(S[i] + S[j]) / 10);
      }
    }
    return B;
  }

  /* Mean of the n(n-1)/2 unique pairwise bonds (SBD_Calc in the unified panel). */
  function meanBond(B) {
    let sum = 0, count = 0;
    for (let i = 0; i < B.length; i++) for (let j = i + 1; j < B.length; j++) { sum += B[i][j]; count++; }
    return sum / count;
  }

  /* Per-node mean of the node's off-diagonal edges (Bond_Strength_Calc). */
  function nodeBonds(B) {
    const n = B.length;
    return B.map((row, i) => row.reduce((s, v, j) => (j === i ? s : s + v), 0) / (n - 1));
  }

  /* Eigenvalues of a small symmetric matrix by cyclic Jacobi rotation, ascending. */
  function symmetricEigenvalues(M) {
    const n = M.length;
    const A = M.map((row) => Float64Array.from(row));
    for (let sweep = 0; sweep < 100; sweep++) {
      let off = 0;
      for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) off += A[p][q] * A[p][q];
      if (off < 1e-22) break;
      for (let p = 0; p < n; p++) {
        for (let q = p + 1; q < n; q++) {
          if (Math.abs(A[p][q]) < 1e-300) continue;
          const phi = 0.5 * Math.atan2(2 * A[p][q], A[q][q] - A[p][p]);
          const c = Math.cos(phi), s = Math.sin(phi);
          for (let k = 0; k < n; k++) {
            const akp = A[k][p], akq = A[k][q];
            A[k][p] = c * akp - s * akq;
            A[k][q] = s * akp + c * akq;
          }
          for (let k = 0; k < n; k++) {
            const apk = A[p][k], aqk = A[q][k];
            A[p][k] = c * apk - s * aqk;
            A[q][k] = s * apk + c * aqk;
          }
        }
      }
    }
    return Array.from({ length: n }, (_, i) => A[i][i]).sort((a, b) => a - b);
  }

  /* λ2 of the graph Laplacian L = D - W with W_ij = B_ij (i != j); no self-loops. */
  function lambda2(B) {
    const n = B.length;
    const L = B.map((row, i) => {
      const degree = row.reduce((s, v, j) => (j === i ? s : s + v), 0);
      return row.map((v, j) => (i === j ? degree : -v));
    });
    return symmetricEigenvalues(L)[1];
  }

  /* ---------------- system state for one society-year ---------------- */

  /* C, K, S, A: arrays of eight raw scores in the same node order. */
  function system(C, K, S, A) {
    const n = C.length;
    if (n !== 8 || K.length !== n || S.length !== n || A.length !== n) {
      throw new Error("JUNO.system expects eight values for each of C, K, S and A");
    }
    for (const arr of [C, K, S, A]) {
      for (const v of arr) if (!Number.isFinite(v)) throw new Error("JUNO.system received a missing or non-numeric score");
    }
    const V = C.map((c, i) => nodeValue(c, K[i], S[i], A[i]));
    const s = C.map((c, i) => activation(c, K[i], S[i], A[i]));
    const B = bondMatrix(C, S, A);
    const Vbar = mean(V);
    return {
      V,
      s,
      B,
      nodeBond: nodeBonds(B),
      Vbar,
      Vmin: Math.min(...V),
      Vstd: Math.sqrt(mean(V.map((v) => (v - Vbar) ** 2))),
      smin: Math.min(...s),
      Bbar: meanBond(B),
      lambda2: lambda2(B),
    };
  }

  /* ---------------- regime classifier (the verdict) ---------------- */

  /* Takes year-level aggregates { Vbar, Vmin, smin, Bbar }; returns a REGIMES label. */
  function classifyRegime(agg) {
    const V = round6(agg.Vbar), N = round6(agg.Vmin), B = round6(agg.Bbar), s = round6(agg.smin);
    if (![V, N, B, s].every(Number.isFinite)) return "Unclassified";
    if (V < 0 && N < -3 && B < 0.15) return "Freeze/Collapse";
    if (V < 6 && N < 0 && B < 0.2) return "Systemic Crisis";
    if (s < -0.65) return "Phantom Type II";
    if (N < 4.0) return "Local Node Failure";
    if (V > 10 && N > 5.0 && B > 0.28 && s > -0.25) return "Stable Adaptive";
    if ((V >= 4 && V <= 10) || V > 10) return "Strained";
    return "Unclassified";
  }

  /* ---------------- basin reading (secondary label) ---------------- */

  const BASINS = Object.freeze({
    PEAK_EXPANSION: "Peak expansion",
    NAVIGATIONAL: "Navigational",
    EARLY_STRAIN: "Early strain",
    PRAETORIAN: "Praetorian",
    ARCHIPELAGO: "Archipelago",
    MASS_FORMATION: "Mass formation",
    PHANTOM: "Phantom",
  });

  /* Inputs as computed by the Reference Library's basinInputs():
     sk = mean S / mean K; b = B̄; praetorian = (V_Shield - V_Helm) / (V_Shield + V_Helm);
     cog_gap = (mean V cognitive - mean V material) / 10. */
  function basinInputs(nodes, K, S, V, Bbar) {
    const at = (name) => {
      const i = nodes.indexOf(name);
      if (i < 0) throw new Error(`Node missing for basin reading: ${name}`);
      return V[i];
    };
    const shield = at("Shield"), helm = at("Helm");
    return {
      sk: mean(S) / mean(K),
      b: Bbar,
      praetorian: (shield - helm) / (shield + helm),
      cog_gap: (mean(LAYERS.cognitive.map(at)) - mean(LAYERS.material.map(at))) / 10,
    };
  }

  /* Same if-chain as classifyBasin() in sdrl/app.js; returns a BASINS key. */
  function classifyBasin(d) {
    const { sk, praetorian, cog_gap, b } = d;
    if (b > 0.7 && sk < 0.75 && praetorian < 0.2) return "PEAK_EXPANSION";
    if (sk < 0.95 && cog_gap > 0.1 && b > 0.4) return "NAVIGATIONAL";
    if (cog_gap < -0.18 && b < 0.3 && sk > 1.4) return "MASS_FORMATION";
    if (praetorian > 0.35 && sk > 1.3) return "PRAETORIAN";
    if (b < 0.25 && sk > 1.1 && cog_gap > 0.15) return "PHANTOM";
    if (b < 0.3 && sk > 1.15) return "ARCHIPELAGO";
    return "EARLY_STRAIN";
  }

  /* ---------------- one call for a tool ---------------- */

  /* nodes: node names in the order of C, K, S, A. Returns metrics, the regime
     verdict and the basin reading for one society-year. */
  function evaluate(nodes, C, K, S, A) {
    const sys = system(C, K, S, A);
    const basinIn = basinInputs(nodes, K, S, sys.V, sys.Bbar);
    const basinKey = classifyBasin(basinIn);
    return {
      formalism: FORMALISM,
      regime: classifyRegime(sys),
      basin: { key: basinKey, label: BASINS[basinKey], inputs: basinIn },
      metrics: sys,
    };
  }

  /* Evaluate a society from the shared panel file (core/data/cams-panel-48.json). */
  function evaluateSociety(panel, name) {
    const soc = panel.societies[name];
    if (!soc) throw new Error(`Society not in panel: ${name}`);
    return soc.years.map((year, k) => Object.assign({ society: name, year },
      evaluate(panel.nodes, soc.C[k], soc.K[k], soc.S[k], soc.A[k])));
  }

  /* Combine the main panel with a companion panel in the same format (for example
     core/data/cams-panel-claude-m5n.json). Pure: neither input is changed. The result's id
     names every panel ("cams-panel-48 + cams-panel-claude-m5n"), keeps the main panel's
     version, lists each companion in meta.companions, and recounts
     societies, observations and the year range. A name in both panels is an error, so a
     companion can never replace a reference series. Pass null for a missing companion. */
  function mergePanels(main, ...companions) {
    const extra = companions.filter(Boolean);
    if (!extra.length) return main;
    const societies = Object.assign({}, main.societies);
    for (const c of extra) {
      if (JSON.stringify(c.nodes) !== JSON.stringify(main.nodes)) throw new Error(`Node order differs in ${c.meta.id}`);
      for (const [name, s] of Object.entries(c.societies)) {
        if (name in societies) throw new Error(`Society in both panels: ${name}`);
        societies[name] = s;
      }
    }
    const all = Object.values(societies);
    const meta = Object.assign({}, main.meta, {
      id: [main.meta.id, ...extra.map((c) => c.meta.id)].join(" + "),
      societies: all.length,
      observations: all.reduce((n, s) => n + s.years.length, 0),
      yearMin: Math.min(...all.map((s) => s.years[0])),
      yearMax: Math.max(...all.map((s) => s.years[s.years.length - 1])),
      companions: extra.map((c) => ({ id: c.meta.id, version: c.meta.version, built: c.meta.built,
        group: c.meta.group || c.meta.id, societies: Object.keys(c.societies) })),
    });
    return { meta, nodes: main.nodes, societies };
  }

  return Object.freeze({
    FORMALISM,
    KERNEL_VERSION,
    REGIMES,
    BASINS,
    LAYERS,
    round6,
    nodeValue,
    activation,
    quality,
    bondMatrix,
    meanBond,
    nodeBonds,
    lambda2,
    system,
    classifyRegime,
    basinInputs,
    classifyBasin,
    evaluate,
    evaluateSociety,
    mergePanels,
  });
});
