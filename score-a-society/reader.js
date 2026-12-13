/* Score a Society: reader.
 *
 * Turns raw CAMS scores (from the online Scorer, the Local Edition, the DIY Kit or
 * Score One) into a JUNO v1.2-Final reading with the shared kernel
 * (core/juno-v12.js). This file holds no formula of its own: every derived value,
 * the regime verdict and the basin reading come from the kernel.
 *
 * Rules, as for every tool on the shared core:
 *   - a society-year is read only when all eight nodes have all four scores;
 *   - nothing is filled from neighbouring years and nothing is smoothed;
 *   - the JUNO regime is the verdict; the basin is a secondary label beside it.
 *
 * Works as a plain browser script (window.ScoreReader) and as a CommonJS module.
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.ScoreReader = factory();
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  /* The order the scoring rubrics write the nodes in. The kernel and panel use
     their own order (panel.nodes); rows are always matched by node name. */
  const RUBRIC_NODES = Object.freeze(["Helm", "Shield", "Lore", "Stewards", "Craft", "Hands", "Archive", "Flow"]);
  const DIMS = Object.freeze([["C", "coherence"], ["K", "capacity"], ["S", "stress"], ["A", "abstraction"]]);
  const MISSING = /^(|na|n\/a|nan|null|none|-|—)$/i;

  /* RFC 4180 CSV: quoted fields, doubled quotes, CRLF. */
  function parseCsv(text) {
    const rows = [];
    let row = [], field = "", inQuotes = false, i = 0;
    text = String(text || "").replace(/^﻿/, "");
    while (i < text.length) {
      const ch = text[i];
      if (inQuotes) {
        if (ch === '"') {
          if (text[i + 1] === '"') { field += '"'; i += 2; continue; }
          inQuotes = false; i++; continue;
        }
        field += ch; i++; continue;
      }
      if (ch === '"' && field === "") { inQuotes = true; i++; continue; }
      if (ch === ",") { row.push(field); field = ""; i++; continue; }
      if (ch === "\r" && text[i + 1] === "\n") { i++; continue; }
      if (ch === "\n") { row.push(field); rows.push(row); row = []; field = ""; i++; continue; }
      field += ch; i++;
    }
    if (inQuotes) throw new Error("a quoted field is never closed");
    if (field !== "" || row.length) { row.push(field); rows.push(row); }
    return rows.filter((r) => !(r.length === 1 && r[0].trim() === ""));
  }

  const canonNode = (name) => RUBRIC_NODES.find((n) => n.toLowerCase() === String(name || "").trim().toLowerCase()) || null;
  const cleanName = (s) => String(s || "").replace(/\s+/g, " ").trim();

  /* Pull a CSV out of pasted text: a ```csv block if there is one, else from the
     first header line. Lets visitors paste a whole model reply. */
  function extractCsv(raw) {
    raw = String(raw || "");
    const block = /```(?:csv)?[ \t]*\r?\n([\s\S]*?)\r?\n?```/i.exec(raw);
    if (block) return block[1];
    const at = raw.search(/^[ \t]*"?(entity|society)"?[ \t]*,/mi);
    return at < 0 ? raw : raw.slice(at);
  }

  function readValue(v) {
    v = String(v == null ? "" : v).trim();
    if (MISSING.test(v)) return { missing: true };
    if (!/^-?\d+(\.\d+)?$/.test(v)) return { bad: v };
    const x = +v;
    if (x < 0 || x > 10) return { bad: v };
    return { value: x };
  }

  /* Parse scores in any of the formats the scoring routes produce:
       long:  Entity|Society, Year, Node, Coherence, Capacity, Stress, Abstraction [, extra columns]
       wide:  Society, Year, Helm_C, Helm_K, Helm_S, Helm_A, … (Score One's one-line CSV)
     Returns { entities: [{ name, years: [{ year, scores: {Node: {C,K,S,A}}, missing: [...] }] }], problems: [...] }. */
  function parseScores(raw) {
    const problems = [];
    let table;
    try { table = parseCsv(extractCsv(raw).trim()); }
    catch (e) { return { entities: [], problems: ["The CSV could not be read: " + e.message + "."] }; }
    if (!table.length) return { entities: [], problems: ["No scores found. Paste a CSV with a header row."] };

    const head = table[0].map((h) => h.trim().toLowerCase());
    const col = (names) => head.findIndex((h) => names.includes(h));
    const iName = col(["entity", "society"]), iYear = col(["year"]);
    if (iName < 0 || iYear < 0) {
      return { entities: [], problems: ["The header needs an Entity (or Society) column and a Year column."] };
    }

    const byKey = new Map();
    const cell = (name, year) => {
      const key = name.toLowerCase() + "\u0000" + year;
      if (!byKey.has(key)) byKey.set(key, { name, year, scores: {}, bad: [] });
      return byKey.get(key);
    };
    const put = (rec, node, dim, v, where) => {
      const r = readValue(v);
      rec.scores[node] = rec.scores[node] || {};
      if (r.bad !== undefined) { rec.bad.push(`${where}: ${node} ${dim} is "${r.bad}"`); return; }
      if (!r.missing) rec.scores[node][dim] = r.value;
    };

    const wide = head.includes("helm_c");
    if (wide) {
      const idx = {};
      for (const n of RUBRIC_NODES) for (const [d] of DIMS) idx[n + d] = head.indexOf((n + "_" + d).toLowerCase());
      table.slice(1).forEach((f, r) => {
        const name = cleanName(f[iName]), year = String(f[iYear] || "").trim();
        if (!name || !/^-?\d{1,4}$/.test(year)) { problems.push(`Row ${r + 2}: needs a name and a whole-number year.`); return; }
        const rec = cell(name, +year);
        for (const n of RUBRIC_NODES) for (const [d] of DIMS) {
          if (idx[n + d] < 0) continue;
          put(rec, n, d, f[idx[n + d]], `Row ${r + 2}`);
        }
      });
    } else {
      const iNode = col(["node"]);
      const iDim = DIMS.map(([d, long]) => col([long, d.toLowerCase()]));
      if (iNode < 0 || iDim.some((i) => i < 0)) {
        return { entities: [], problems: ["The header needs Node, Coherence, Capacity, Stress and Abstraction columns."] };
      }
      const seen = new Set();
      table.slice(1).forEach((f, r) => {
        const name = cleanName(f[iName]), year = String(f[iYear] || "").trim(), node = canonNode(f[iNode]);
        if (!name || !/^-?\d{1,4}$/.test(year)) { problems.push(`Row ${r + 2}: needs a name and a whole-number year.`); return; }
        if (!node) { problems.push(`Row ${r + 2}: unknown node "${cleanName(f[iNode])}".`); return; }
        const key = name.toLowerCase() + "|" + year + "|" + node;
        if (seen.has(key)) { problems.push(`Row ${r + 2}: ${node} appears twice for ${name} ${year}.`); return; }
        seen.add(key);
        const rec = cell(name, +year);
        DIMS.forEach(([d], k) => put(rec, node, d, f[iDim[k]], `Row ${r + 2}`));
      });
    }

    const entities = [];
    const byName = new Map();
    for (const rec of byKey.values()) {
      problems.push(...rec.bad.map((b) => b + " (scores must be numbers from 0 to 10, or NA)."));
      const missing = [];
      let missingCount = 0;
      for (const n of RUBRIC_NODES) {
        const s = rec.scores[n];
        if (!s) { missing.push(n); missingCount += DIMS.length; continue; }
        for (const [d] of DIMS) if (!Number.isFinite(s[d])) { missing.push(n + " " + d); missingCount++; }
      }
      if (!byName.has(rec.name.toLowerCase())) {
        const e = { name: rec.name, years: [] };
        byName.set(rec.name.toLowerCase(), e); entities.push(e);
      }
      byName.get(rec.name.toLowerCase()).years.push({
        year: rec.year, scores: rec.scores, missing, missingCount, invalid: rec.bad.length > 0,
      });
    }
    for (const e of entities) e.years.sort((a, b) => a.year - b.year);
    if (!entities.length && !problems.length) problems.push("No score rows found under the header.");
    return { entities, problems };
  }

  /* Read one society-year with the kernel. Returns null when the year is
     incomplete (it is never filled). nodes is the kernel/panel node order. */
  function readYear(JUNO, nodes, y) {
    if (y.missing.length || y.invalid) return null;
    const C = [], K = [], S = [], A = [];
    for (const n of nodes) {
      const s = y.scores[n];
      C.push(s.C); K.push(s.K); S.push(s.S); A.push(s.A);
    }
    const e = JUNO.evaluate(nodes, C, K, S, A);
    const m = e.metrics;
    const weakest = nodes[m.V.indexOf(m.Vmin)];
    return {
      year: y.year,
      regime: e.regime,
      basin: e.basin.label,
      basinKey: e.basin.key,
      formalism: e.formalism,
      Vbar: m.Vbar, Vmin: m.Vmin, Vstd: m.Vstd, smin: m.smin, Bbar: m.Bbar, lambda2: m.lambda2,
      weakest,
      nodes: nodes.map((n, i) => ({ node: n, C: C[i], K: K[i], S: S[i], A: A[i], V: m.V[i], s: m.s[i], bond: m.nodeBond[i] })),
    };
  }

  /* Names the 48-society panel uses, with the other names visitors type. */
  const ALIASES = Object.freeze({
    "USA": ["united states", "united states of america", "us", "u s", "u s a", "america"],
    "UK": ["united kingdom", "great britain", "britain", "u k"],
    "UAE": ["united arab emirates", "u a e"],
    "Democratic Republic of the Congo": ["drc", "dr congo", "dem rep congo", "congo kinshasa", "democratic republic of congo"],
    "Russia": ["russian federation"],
    "Iran": ["islamic republic of iran"],
    "Turkey": ["turkiye", "türkiye"],
    "Laos": ["lao pdr", "lao"],
    "Netherlands": ["the netherlands", "holland"],
    "Syria": ["syrian arab republic"],
    "Philippines": ["the philippines"],
    "Hong Kong": ["hong kong sar", "hongkong"],
  });
  const norm = (s) => String(s || "").toLowerCase().normalize("NFKD").replace(/[̀-ͯ]/g, "")
    .replace(/[^a-z0-9]+/g, " ").trim();

  /* The panel society an entity name refers to, or null. Countries only. */
  function matchPanelSociety(panel, name) {
    const n = norm(name);
    if (!n) return null;
    for (const soc of Object.keys(panel.societies)) {
      if (norm(soc) === n) return soc;
      if ((ALIASES[soc] || []).map(norm).includes(n)) return soc;
    }
    return null;
  }

  /* The published panel's reading of the same society-year, or null. */
  function panelReading(JUNO, panel, soc, year) {
    const s = soc && panel.societies[soc];
    if (!s) return null;
    const k = s.years.indexOf(year);
    if (k < 0) return null;
    const e = JUNO.evaluate(panel.nodes, s.C[k], s.K[k], s.S[k], s.A[k]);
    return { society: soc, year, regime: e.regime, basin: e.basin.label, Vbar: e.metrics.Vbar, Vmin: e.metrics.Vmin,
             Bbar: e.metrics.Bbar, lambda2: e.metrics.lambda2, smin: e.metrics.smin };
  }

  /* Read everything parsed. */
  function readAll(JUNO, panel, parsed) {
    return parsed.entities.map((e) => {
      const soc = matchPanelSociety(panel, e.name);
      return {
        name: e.name,
        panelSociety: soc,
        years: e.years.map((y) => ({
          year: y.year,
          missing: y.missing,
          missingCount: y.missingCount,
          invalid: y.invalid,
          reading: readYear(JUNO, panel.nodes, y),
          panel: panelReading(JUNO, panel, soc, y.year),
        })),
      };
    });
  }

  const f = (x, d) => (Number.isFinite(x) ? x.toFixed(d) : "");
  const q = (s) => (/[",\r\n]/.test(s) ? '"' + String(s).replace(/"/g, '""') + '"' : String(s));
  const READING_HEADER = ["Entity", "Year", "Regime", "Basin", "V_mean", "V_min", "Weakest_node", "s_min", "B_mean", "lambda2",
    "Panel_society", "Panel_regime", "Panel_V_mean", "Formalism", "Panel", "Panel_version"];

  /* One CSV line per year read. Incomplete years are listed with the reason, never filled. */
  function readingCsv(read, panel) {
    const lines = [READING_HEADER.join(",")];
    for (const e of read) for (const y of e.years) {
      const r = y.reading, p = y.panel;
      lines.push([
        q(e.name), y.year,
        r ? q(r.regime) : (y.invalid ? "not read: invalid score" : "not read: " + y.missingCount + " of 32 scores missing"),
        r ? q(r.basin) : "", r ? f(r.Vbar, 3) : "", r ? f(r.Vmin, 3) : "", r ? r.weakest : "",
        r ? f(r.smin, 4) : "", r ? f(r.Bbar, 4) : "", r ? f(r.lambda2, 4) : "",
        p ? q(p.society) : "", p ? q(p.regime) : "", p ? f(p.Vbar, 3) : "",
        r ? r.formalism : "", panel.meta.id, panel.meta.version,
      ].join(","));
    }
    return lines.join("\n") + "\n";
  }

  return Object.freeze({
    RUBRIC_NODES, READING_HEADER, ALIASES,
    parseCsv, extractCsv, parseScores, readYear, matchPanelSociety, panelReading, readAll, readingCsv,
  });
});
