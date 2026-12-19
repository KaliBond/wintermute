/* Society Instrument loader.
   Replaces the Reference Library's data.js + bootstrap.js. It reads the one shared
   panel (core/data/cams-panel-48.json) in a single request and computes every
   derived value with the shared kernel (core/juno-v12.js), so every row carries a
   JUNO v1.2-Final verdict. No year is filled from its neighbours. */
(function (root) {
  "use strict";

  const PANEL_URL = "../core/data/cams-panel-48.json";
  /* Companion panel: the December 2026 Claude m5n runs, same format, merged with JUNO.mergePanels. */
  const COMPANION_URL = "../core/data/cams-panel-claude-m5n.json";

  // Index order keeps the Reference Library's colours (app.js REGIME colours are by index).
  const REGIME_ORDER = [
    "Stable Adaptive", "Strained", "Unclassified", "Local Node Failure",
    "Systemic Crisis", "Freeze/Collapse", "Phantom Type II"
  ];
  const LAYERS = {
    cognitive: ["Archive", "Lore", "Stewards"],
    executive: ["Helm", "Shield"],
    material: ["Craft", "Flow", "Hands"]
  };
  const SOURCE_LABEL = {
    "unified": "JUNO unified panel",
    "annual-ens": "Annual ENS source rows",
    "annual-ensemble": "Five-pass annual ensemble",
    "claude-m5n": "Claude-only five-pass ensemble (camnationsm5n)"
  };

  const avg = a => a.reduce((x, y) => x + y, 0) / (a.length || 1);
  const std = a => { const m = avg(a); return Math.sqrt(avg(a.map(x => (x - m) ** 2))); };
  const median = a => {
    if (!a.length) return null;
    const b = [...a].sort((x, y) => x - y), m = Math.floor(b.length / 2);
    return b.length % 2 ? b[m] : (b[m - 1] + b[m]) / 2;
  };
  const quantile = (sorted, q) => {
    const pos = (sorted.length - 1) * q, lo = Math.floor(pos), hi = Math.ceil(pos);
    return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
  };

  // eta floor is a Reference Library diagnostic, not part of JUNO v1.2-Final.
  // Here it uses the canonical per-node bond (mean of the seven off-diagonal bonds).
  function etaFloor(nodes, nodeBond, S) {
    const iL = nodes.indexOf("Lore"), iA = nodes.indexOf("Archive"), iH = nodes.indexOf("Hands");
    return Math.min(nodeBond[iL], nodeBond[iA]) / Math.max(S[iH], 2);
  }

  function repeatedStates(s) {
    let n = 0;
    for (let k = 1; k < s.years.length; k++) {
      let same = true;
      for (const key of ["C", "K", "S", "A"]) {
        for (let i = 0; i < s[key][k].length; i++) if (s[key][k][i] !== s[key][k - 1][i]) { same = false; break; }
        if (!same) break;
      }
      if (same) n++;
    }
    return n;
  }

  function corridor(societies) {
    const points = [];
    for (const s of Object.values(societies)) for (let k = 0; k < s.years.length; k++) points.push([s.B[k], s.V[k]]);
    const bmin = Math.min(...points.map(p => p[0])), bmax = Math.max(...points.map(p => p[0]));
    const bins = 32, rows = [];
    for (let i = 0; i < bins; i++) {
      const lo = bmin + (bmax - bmin) * i / bins, hi = bmin + (bmax - bmin) * (i + 1) / bins;
      const values = points.filter(p => p[0] >= lo && (p[0] < hi || (i === bins - 1 && p[0] <= hi)))
        .map(p => p[1]).sort((a, b) => a - b);
      if (values.length < 8) continue;
      // Empirical p16/p50/p84 band of the panel, not a fitted law.
      rows.push([(lo + hi) / 2, quantile(values, 0.5), quantile(values, 0.16), quantile(values, 0.84), values.length]);
    }
    return rows;
  }

  /* Build the data object the instrument's app.js expects, from the shared panel. */
  function buildInstrumentData(panel, JUNO) {
    const nodes = panel.nodes;
    const regimeIndex = Object.fromEntries(REGIME_ORDER.map((label, i) => [label, i]));
    const societies = {};
    for (const [name, p] of Object.entries(panel.societies)) {
      const out = { years: [...p.years], C: p.C, K: p.K, S_v: p.S, A: p.A,
        nodeV: [], V: [], S: [], N: [], B: [], L: [], E: [], W: [], R: [], basin: [] };
      for (let k = 0; k < p.years.length; k++) {
        const r = JUNO.evaluate(nodes, p.C[k], p.K[k], p.S[k], p.A[k]);
        const m = r.metrics;
        if (!(r.regime in regimeIndex)) throw new Error(`Unknown regime from kernel: ${r.regime}`);
        out.nodeV.push(m.V); out.V.push(m.Vbar); out.S.push(m.Vstd); out.N.push(m.Vmin);
        out.B.push(m.Bbar); out.L.push(m.lambda2); out.E.push(etaFloor(nodes, m.nodeBond, p.S[k]));
        out.W.push(k ? std(m.V.map((v, i) => v - out.nodeV[k - 1][i])) : null);
        out.R.push(regimeIndex[r.regime]); out.basin.push(r.basin.key);
      }
      const gaps = out.years.slice(1).map((y, i) => y - out.years[i]);
      out.source = {
        kind: p.source.kind,
        label: p.source.kind === "annual-ens"
          ? `${p.source.files[0].split("/").pop()} annual source rows`
          : SOURCE_LABEL[p.source.kind] || p.source.kind,
        files: p.source.files.join(", "), rule: p.source.rule,
        annual: median(gaps) === 1, repeated: repeatedStates(p),
        classifier: JUNO.FORMALISM
      };
      societies[name] = out;
    }
    const observations = Object.values(societies).reduce((n, s) => n + s.years.length, 0);
    return {
      meta: {
        panel: panel.meta.id, panelVersion: panel.meta.version, built: panel.meta.built,
        formalism: JUNO.FORMALISM, kernelVersion: JUNO.KERNEL_VERSION,
        societies: Object.keys(societies).length, observations,
        yearMin: Math.min(...Object.values(societies).map(s => s.years[0])),
        yearMax: Math.max(...Object.values(societies).map(s => s.years[s.years.length - 1]))
      },
      nodes, layers: LAYERS,
      regimes: REGIME_ORDER.map(label => ({ label })),
      mainSeq: corridor(societies),
      societies
    };
  }

  if (typeof module === "object" && module.exports) {
    module.exports = { buildInstrumentData, REGIME_ORDER, PANEL_URL, COMPANION_URL };
    return;
  }

  function loadScript(src) {
    return new Promise((resolve, reject) => {
      const script = document.createElement("script");
      script.src = src; script.async = false;
      script.onload = resolve; script.onerror = () => reject(new Error(`Unable to load ${src}`));
      document.body.appendChild(script);
    });
  }

  async function start() {
    if (document.readyState === "loading") {
      await new Promise(resolve => document.addEventListener("DOMContentLoaded", resolve, { once: true }));
    }
    const response = await fetch(PANEL_URL, { cache: "default" });
    if (!response.ok) throw new Error(`${response.status} ${response.statusText}`);
    const main = await response.json();
    const companion = await fetch(COMPANION_URL, { cache: "default" })
      .then(r => (r.ok ? r.json() : null)).catch(() => null);
    const panel = root.JUNO.mergePanels(main, companion);
    root.CAMS_DATA = buildInstrumentData(panel, root.JUNO);
    await loadScript("app.js");
    await loadScript("repair.js");
    if (typeof init === "function") init();
    const status = document.getElementById("bootStatus");
    if (status) status.hidden = true;
  }

  start().catch(error => {
    console.error("Society Instrument startup failed", error);
    const status = document.getElementById("bootStatus");
    if (status) {
      status.hidden = false;
      status.classList.add("error");
      status.textContent = "The instrument could not load the shared panel. Reload to try again.";
    }
  });
})(typeof window !== "undefined" ? window : globalThis);
