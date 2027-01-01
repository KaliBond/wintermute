#!/usr/bin/env node
/* Reconciles the data snapshots the current Explore tools read against the shared
 * 48-society panel (core/data/cams-panel-48.json).
 *
 * For every snapshot that carries raw node scores, each society-year it shares with
 * the panel is compared value by value (C, K, S, A for all eight nodes), and the
 * JUNO v1.2-Final verdict is computed from both. Snapshots that store their own
 * regime labels are also compared label by label with the v1.2-Final verdict on the
 * panel's scores. Nothing here changes any tool's data.
 *
 * Usage: node core/reconcile/reconcile.mjs   (writes RECONCILIATION.md and
 *        reconciliation-by-society.csv beside this script)
 */
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const REPO = path.resolve(HERE, "../..");
const JUNO = createRequire(import.meta.url)(path.join(REPO, "core/juno-v12.js"));
const panel = JSON.parse(fs.readFileSync(path.join(REPO, "core/data/cams-panel-48.json"), "utf8"));
const NODES = panel.nodes;
const read = (rel) => fs.readFileSync(path.join(REPO, rel), "utf8").replace(/^﻿/, "");
const exists = (rel) => fs.existsSync(path.join(REPO, rel));

/* ---------- society names ---------- */
const norm = (s) => String(s).toLowerCase().replace(/[^a-z0-9]/g, "");
const PANEL_BY_NORM = Object.fromEntries(Object.keys(panel.societies).map((n) => [norm(n), n]));
const NAME_ALIASES = {
  turkiye: "Turkey", trkiye: "Turkey", unitedstates: "USA", unitedstatesofamerica: "USA", us: "USA",
  unitedkingdom: "UK", greatbritain: "UK", unitedarabemirates: "UAE", drc: "Democratic Republic of the Congo",
  congodrc: "Democratic Republic of the Congo", hongkongsar: "Hong Kong",
};
const panelName = (raw) => PANEL_BY_NORM[norm(raw)] || NAME_ALIASES[norm(raw)] || null;

/* ---------- snapshot readers: each returns Map(society -> Map(year -> {node: [C,K,S,A]})) ---------- */
function put(out, society, year, node, vec) {
  if (!out.has(society)) out.set(society, new Map());
  const years = out.get(society);
  if (!years.has(year)) years.set(year, {});
  years.get(year)[node] = vec;
}

function csvTable(text) {
  const lines = text.split(/\r?\n/).filter((l) => l.trim());
  const split = (line) => {
    const out = []; let cell = "", q = false;
    for (let i = 0; i < line.length; i++) {
      const ch = line[i];
      if (ch === '"') { if (q && line[i + 1] === '"') { cell += '"'; i++; } else q = !q; }
      else if (ch === "," && !q) { out.push(cell); cell = ""; } else cell += ch;
    }
    out.push(cell);
    return out;
  };
  const head = split(lines[0]).map((h) => h.trim());
  return lines.slice(1).map((l) => Object.fromEntries(split(l).map((c, i) => [head[i], c.trim()])));
}

/* ENS-style CSV: one row per node-year; several rows for a node-year are averaged. */
function fromNodeCsv(rel, society) {
  const sums = new Map();
  for (const r of csvTable(read(rel))) {
    const year = Number(r.Year), node = r.Node;
    const vec = [r.Coherence, r.Capacity, r.Stress, r.Abstraction].map((v) => (v === "" || /^NA$/i.test(v) ? NaN : Number(v)));
    if (!Number.isFinite(year) || !NODES.includes(node) || !vec.every(Number.isFinite)) continue;
    const key = `${year}|${node}`;
    if (!sums.has(key)) sums.set(key, { year, node, n: 0, s: [0, 0, 0, 0] });
    const e = sums.get(key); e.n++; vec.forEach((v, i) => (e.s[i] += v));
  }
  const out = new Map();
  for (const e of sums.values()) put(out, society, e.year, e.node, e.s.map((v) => v / e.n));
  return out;
}

function fromYearNodeJson(obj, nameOf = (n) => n) {
  const out = new Map();
  for (const [soc, years] of Object.entries(obj)) {
    for (const [y, nodes] of Object.entries(years)) {
      for (const [node, vec] of Object.entries(nodes)) {
        if (NODES.includes(node) && Array.isArray(vec) && vec.length >= 4) put(out, nameOf(soc), Number(y), node, vec.slice(0, 4).map(Number));
      }
    }
  }
  return out;
}

function loadGlobalScript(rel, globalName) {
  const ctx = { window: {} };
  vm.createContext(ctx);
  vm.runInContext(read(rel) + `\n;globalThis.__out = typeof ${globalName} !== "undefined" ? ${globalName} : window.${globalName};`, ctx);
  return JSON.parse(JSON.stringify(ctx.__out));
}

const ATLAS_ORDER = ["Helm", "Shield", "Lore", "Stewards", "Craft", "Hands", "Archive", "Flow"];

const SNAPSHOTS = [
  {
    id: "atlas",
    tools: "CAMS History Atlas",
    files: ["cams-history/public/data/panel.json"],
    load() {
      const out = new Map();
      for (const soc of JSON.parse(read(this.files[0]))) {
        for (const row of soc.years) {
          ATLAS_ORDER.forEach((node, i) => put(out, soc.name, row[0], node, row.slice(1 + i * 4, 5 + i * 4)));
        }
      }
      return out;
    },
  },
  {
    id: "instrument",
    tools: "Civilisational State Instrument",
    files: ["cams-instrument-data.json"],
    labels: true,
    load() {
      const d = JSON.parse(read(this.files[0]));
      const out = new Map();
      this.stated = new Map();
      for (const [soc, s] of Object.entries(d.societies)) {
        s.years.forEach((y, k) => {
          d.nodeOrder.forEach((node, i) => put(out, soc, y, node, s.nodes[k][i].map(Number)));
          if (!this.stated.has(soc)) this.stated.set(soc, new Map());
          this.stated.get(soc).set(y, d.regimes[s.regime[k]]);
        });
      }
      return out;
    },
  },
  {
    id: "juno-cams-index",
    tools: "CAMS Explorer, Zeitgeist Detector, Advanced Analysis (JUNO index)",
    files: ["cleaned_datasets/juno_cams_index.json"],
    load() { return fromYearNodeJson(JSON.parse(read(this.files[0]))); },
  },
  {
    id: "cams-index",
    tools: "CAMS Explorer, Zeitgeist Detector, Advanced Analysis (v3.2 index)",
    files: ["cleaned_datasets/cams_index.json"],
    load() { return fromYearNodeJson(JSON.parse(read(this.files[0]))); },
  },
  {
    id: "telescope",
    tools: "Historical Telescope",
    files: ["cams-telescope/cams-data.js"],
    load() { return fromYearNodeJson(loadGlobalScript(this.files[0], "DATA")); },
  },
  {
    id: "nations-ens",
    tools: "CAMS Compare, Social Cognition, One-on-One Snapshot (data/nations ENS files)",
    files: [],
    load() {
      const out = new Map();
      const nationFiles = fs.readdirSync(path.join(REPO, "data/nations")).filter((f) =>
        f.endsWith("_ENS.csv") || /^(Brazil|Hong_Kong|Indonesia|Iraq|Israel|Italy|Lebanon|Pakistan|Philippines|Saudi_Arabia|Singapore|South_Africa|Syria|UAE|Ukraine|Venezuela)\.csv$/.test(f)
      ).sort();
      for (const f of nationFiles) {
        const rel = `data/nations/${f}`;
        this.files.push(rel);
        for (const [soc, years] of fromNodeCsv(rel, f.replace(/_ENS\.csv$/, "").replace(/\.csv$/, "").replace(/_/g, " ")))
          for (const [y, nodes] of years) for (const [n, v] of Object.entries(nodes)) put(out, soc, y, n, v);
      }
      return out;
    },
  },
  {
    id: "juno-full",
    tools: "JUNO Dataset Explorer (data/juno_full.json, latest year per society)",
    files: ["data/juno_full.json"],
    load() {
      const out = new Map();
      for (const [soc, s] of Object.entries(JSON.parse(read(this.files[0])).societies)) {
        for (const [node, v] of Object.entries(s.nodes || {})) put(out, soc, s.latest_year, node, [v.C, v.K, v.S, v.A]);
      }
      return out;
    },
  },
];

/* ---------- comparison ---------- */
const TOL = 1e-6;
const panelRow = (soc, year) => {
  const s = panel.societies[soc]; const k = s ? s.years.indexOf(year) : -1;
  return k < 0 ? null : { C: s.C[k], K: s.K[k], S: s.S[k], A: s.A[k] };
};
const vecs = (nodes) => {
  const C = [], K = [], S = [], A = [];
  for (const n of NODES) { const v = nodes[n]; if (!v) return null; C.push(v[0]); K.push(v[1]); S.push(v[2]); A.push(v[3]); }
  return [C, K, S, A].every((a) => a.every(Number.isFinite)) ? { C, K, S, A } : null;
};
const verdict = (r) => JUNO.classifyRegime(JUNO.system(r.C, r.K, r.S, r.A));
const normLabel = (s) => String(s).toLowerCase().replace(/[^a-z]/g, "");

const results = [];
const bySocietyRows = [["snapshot", "society", "panel_society", "shared_years", "identical", "scores_differ", "verdict_differs", "only_in_snapshot", "only_in_panel", "max_abs_diff"]];

for (const snap of SNAPSHOTS) {
  if (snap.files.length && !snap.files.every(exists)) { results.push({ snap, missing: true }); continue; }
  const data = snap.load();
  const r = { snap, societies: data.size, matched: 0, unmatched: [], shared: 0, identical: 0, differ: 0, verdictDiff: 0,
    onlySnap: 0, onlyPanel: 0, incomplete: 0, statedTotal: 0, statedDiff: 0, maxDiff: 0, worst: [] };
  for (const [rawName, years] of data) {
    const soc = panelName(rawName);
    if (!soc) { r.unmatched.push(rawName); continue; }
    r.matched++;
    const row = { shared: 0, identical: 0, differ: 0, verdictDiff: 0, onlySnap: 0, onlyPanel: 0, maxDiff: 0 };
    const pyears = new Set(panel.societies[soc].years);
    for (const [year, nodes] of years) {
      const v = vecs(nodes);
      if (!v) { r.incomplete++; continue; }
      const p = panelRow(soc, year);
      if (!p) { if (year >= 1750 && year <= 2026) row.onlySnap++; continue; }
      pyears.delete(year);
      row.shared++;
      let d = 0;
      for (const key of ["C", "K", "S", "A"]) for (let i = 0; i < 8; i++) d = Math.max(d, Math.abs(v[key][i] - p[key][i]));
      row.maxDiff = Math.max(row.maxDiff, d);
      if (d <= TOL) row.identical++;
      else {
        row.differ++;
        if (verdict(v) !== verdict(p)) row.verdictDiff++;
        if (r.worst.length < 5 || d > r.worst[r.worst.length - 1].d) {
          r.worst.push({ soc, year, d }); r.worst.sort((a, b) => b.d - a.d); r.worst.length = Math.min(r.worst.length, 5);
        }
      }
      if (snap.labels && snap.stated?.get(rawName)?.has(year)) {
        r.statedTotal++;
        if (normLabel(snap.stated.get(rawName).get(year)) !== normLabel(verdict(p))) r.statedDiff++;
      }
    }
    if (snap.id !== "juno-full") row.onlyPanel = pyears.size;
    for (const k of ["shared", "identical", "differ", "verdictDiff", "onlySnap", "onlyPanel"]) r[k] += row[k];
    r.maxDiff = Math.max(r.maxDiff, row.maxDiff);
    bySocietyRows.push([snap.id, rawName, soc, row.shared, row.identical, row.differ, row.verdictDiff, row.onlySnap, row.onlyPanel, row.maxDiff.toFixed(3)]);
  }
  results.push(r);
}

/* ---------- report ---------- */
const pct = (a, b) => (b ? `${((100 * a) / b).toFixed(1)}%` : "n/a");
let md = `# Dataset reconciliation against the shared panel\n\n`;
md += `Panel: \`core/data/cams-panel-48.json\` version ${panel.meta.version}, built ${panel.meta.built}, ` +
  `${panel.meta.societies} societies, ${panel.meta.observations} society-years. Verdicts use ${JUNO.FORMALISM} (core/juno-v12.js).\n\n`;
md += `Generated by \`node core/reconcile/reconcile.mjs\`. A society-year counts as identical when all 32 raw scores agree within ${TOL}. ` +
  `"Verdict differs" counts shared society-years whose scores differ enough to change the v1.2-Final regime.\n\n`;
md += `| Snapshot | Used by | Societies (matched) | Shared society-years | Identical | Scores differ | Verdict differs | Only in snapshot | Only in panel |\n`;
md += `|---|---|---|---|---|---|---|---|---|\n`;
for (const r of results) {
  if (r.missing) { md += `| ${r.snap.id} | ${r.snap.tools} | file missing | | | | | | |\n`; continue; }
  md += `| ${r.snap.id} | ${r.snap.tools} | ${r.societies} (${r.matched}) | ${r.shared} | ${r.identical} (${pct(r.identical, r.shared)}) | ` +
    `${r.differ} | ${r.verdictDiff} | ${r.onlySnap} | ${r.snap.id === "juno-full" ? "n/a" : r.onlyPanel} |\n`;
}
md += `\n## Notes by snapshot\n\n`;
for (const r of results) {
  if (r.missing) continue;
  md += `**${r.snap.id}** (${r.snap.files.length > 3 ? `${r.snap.files.length} files in data/nations` : r.snap.files.map((f) => `\`${f}\``).join(", ")})\n\n`;
  if (r.unmatched.length) md += `- Not in the panel: ${r.unmatched.join(", ")}.\n`;
  if (r.incomplete) md += `- ${r.incomplete} society-years skipped because a node or score is missing.\n`;
  if (r.worst.length) md += `- Largest score differences: ${r.worst.map((w) => `${w.soc} ${w.year} (${w.d.toFixed(2)})`).join(", ")}.\n`;
  if (r.snap.labels) md += `- The snapshot's own stored regime labels differ from the v1.2-Final verdict on the panel's scores in ${r.statedDiff} of ${r.statedTotal} shared society-years (${pct(r.statedDiff, r.statedTotal)}).\n`;
  if (!r.unmatched.length && !r.incomplete && !r.worst.length && !r.snap.labels) md += `- Every shared society-year is identical to the panel.\n`;
  md += `\n`;
}
md += `Per-society counts: \`core/reconcile/reconciliation-by-society.csv\`.\n`;

fs.writeFileSync(path.join(HERE, "RECONCILIATION.md"), md);
fs.writeFileSync(path.join(HERE, "reconciliation-by-society.csv"), bySocietyRows.map((r) => r.join(",")).join("\n") + "\n");
console.log(md);
