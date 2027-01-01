#!/usr/bin/env node
/* Builds core/data/cams-panel-48.json, the one shared panel file for the Explore tools.
 *
 * The panel is the Social Dynamics Reference Library's 48 societies, 1750-2026,
 * built with the same source rules that sdrl/bootstrap.js applies in the browser:
 *
 *   1. Start from the JUNO unified panel (juno/JUNO_Unified_Dataset.csv).
 *   2. For a society with an annual repository file in data/nations/, use that
 *      file instead when it gives more years than the unified panel and its
 *      median year gap is one:
 *        - USA: USA_v12opt_pass1..5.csv, the node-year mean when at least three
 *          of the five passes scored it, rounded to one decimal place;
 *        - others: <Name>_ENS.csv, or <Name>.csv for a single-scorer series,
 *          the node-year mean of its rows.
 *   3. A society-year is kept only when all eight nodes have all four scores.
 *      Missing years are never filled from neighbours.
 *
 * The file holds raw Coherence, Capacity, Stress and Abstraction scores only.
 * Every derived value (V̄, B̄, λ2, regime, basin) is computed by core/juno-v12.js,
 * so no tool can carry its own copy of a derived number.
 *
 * Usage: node core/build-panel.mjs [--built YYYY-MM-DD] [--out path]
 */
import fs from "node:fs";
import path from "node:path";
import crypto from "node:crypto";
import { fileURLToPath } from "node:url";

export const PANEL_ID = "cams-panel-48";
export const PANEL_VERSION = "1.0.0";
export const NODES = ["Archive", "Craft", "Flow", "Hands", "Helm", "Lore", "Shield", "Stewards"];
export const YEAR_MIN = 1750;
export const YEAR_MAX = 2026;

const UNIFIED = "juno/JUNO_Unified_Dataset.csv";
const NATIONS = "data/nations";

/* Same file mapping as sdrl/bootstrap.js. */
const ENS_BASES = [
  "Argentina", "Australia", "Brazil", "Cambodia", "Canada", "Chile", "China",
  "Colombia", "Denmark", "France", "Germany", "Greece", "Hong_Kong", "India",
  "Indonesia", "Iran", "Iraq", "Israel", "Italy", "Japan", "Laos", "Latvia",
  "Lebanon", "Mongolia", "Netherlands", "NewZealand", "Norway", "Pakistan",
  "Philippines", "Poland", "Russia", "Saudi_Arabia", "Singapore", "South_Africa",
  "Sweden", "Syria", "Thailand", "Turkiye", "UAE", "UK", "Ukraine", "Venezuela",
];
const ALIASES = {
  "United States": "USA", "United States of America": "USA",
  "United Kingdom": "UK", "Great Britain": "UK",
  "United Arab Emirates": "UAE", "Turkey": "Turkiye", "Türkiye": "Turkiye",
  "New Zealand": "NewZealand", "Hong Kong": "Hong_Kong",
};
const norm = (s) => String(s).toLowerCase().replace(/[^a-z0-9]/g, "");
const BASE_BY_NORM = Object.fromEntries(ENS_BASES.concat(["USA"]).map((b) => [norm(b), b]));
const fileBaseFor = (name) => ALIASES[name] || BASE_BY_NORM[norm(name)] || null;
// Single-scorer nation series. The ENS suffix was dropped; the rows are unchanged.
const SINGLE_BASES = new Set([
  "Brazil", "Hong_Kong", "Indonesia", "Iraq", "Israel", "Italy", "Lebanon",
  "Pakistan", "Philippines", "Saudi_Arabia", "Singapore", "South_Africa",
  "Syria", "UAE", "Ukraine", "Venezuela",
]);
const nationFile = (base) => SINGLE_BASES.has(base) ? `${base}.csv` : `${base}_ENS.csv`;

const avg = (a) => a.reduce((x, y) => x + y, 0) / (a.length || 1);
const median = (a) => {
  if (!a.length) return null;
  const b = [...a].sort((x, y) => x - y), m = Math.floor(b.length / 2);
  return b.length % 2 ? b[m] : (b[m - 1] + b[m]) / 2;
};

function parseCsvLine(line) {
  const cells = [];
  let cell = "", quoted = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (ch === '"') {
      if (quoted && line[i + 1] === '"') { cell += '"'; i++; }
      else quoted = !quoted;
    } else if (ch === "," && !quoted) { cells.push(cell); cell = ""; }
    else cell += ch;
  }
  cells.push(cell);
  return cells;
}

/* Rows of { society, year, node, values: [C, K, S, A] }; NA or blank become null. */
export function csvRows(text) {
  const lines = text.replace(/^﻿/, "").split(/\r?\n/).filter((l) => l.trim());
  if (!lines.length) return [];
  const head = parseCsvLine(lines[0]).map((s) => s.trim());
  const col = (name) => head.indexOf(name);
  const isoc = col("Society"), iy = col("Year"), inode = col("Node");
  const cols = ["Coherence", "Capacity", "Stress", "Abstraction"].map(col);
  if (iy < 0 || inode < 0 || cols.some((i) => i < 0)) throw new Error("Unexpected CAMS CSV header");
  const rows = [];
  for (let n = 1; n < lines.length; n++) {
    const cells = parseCsvLine(lines[n]);
    const year = Number(cells[iy]), node = cells[inode] && cells[inode].trim();
    if (!Number.isFinite(year) || !NODES.includes(node)) continue;
    const values = cols.map((i) => {
      const raw = cells[i] == null ? "" : cells[i].trim();
      if (!raw || /^NA$/i.test(raw)) return null;
      const v = Number(raw);
      return Number.isFinite(v) ? v : null;
    });
    rows.push({ society: isoc >= 0 ? cells[isoc].trim() : null, year, node, values });
  }
  return rows;
}

/* Group rows into complete society-years; as seriesFromRows() in sdrl/bootstrap.js. */
export function seriesFromRows(rows, minScorers, roundMean) {
  const grouped = new Map();
  for (const row of rows) {
    if (!grouped.has(row.year)) grouped.set(row.year, new Map());
    const byNode = grouped.get(row.year);
    if (!byNode.has(row.node)) byNode.set(row.node, []);
    byNode.get(row.node).push(row.values);
  }
  const out = { years: [], C: [], K: [], S: [], A: [] };
  for (const year of [...grouped.keys()].sort((a, b) => a - b)) {
    const byNode = grouped.get(year), vitals = [[], [], [], []];
    let complete = true;
    for (const node of NODES) {
      const entries = byNode.get(node) || [];
      for (let v = 0; v < 4; v++) {
        const values = entries.map((e) => e[v]).filter(Number.isFinite);
        if (values.length < minScorers) { complete = false; break; }
        const m = avg(values);
        vitals[v].push(roundMean ? Math.round(m * 10) / 10 : m);
      }
      if (!complete) break;
    }
    if (complete && vitals.every((v) => v.length === NODES.length)) {
      out.years.push(year);
      out.C.push(vitals[0]); out.K.push(vitals[1]); out.S.push(vitals[2]); out.A.push(vitals[3]);
    }
  }
  return out;
}

const isAnnual = (s) => median(s.years.slice(1).map((y, i) => y - s.years[i])) === 1;

export function sha256(file) {
  return crypto.createHash("sha256").update(fs.readFileSync(file)).digest("hex");
}

export function buildPanel(repo, { built }) {
  if (!/^\d{4}-\d{2}-\d{2}$/.test(String(built))) throw new Error("built must be a YYYY-MM-DD date");
  const read = (rel) => fs.readFileSync(path.join(repo, rel), "utf8");
  const exists = (rel) => fs.existsSync(path.join(repo, rel));
  const sources = {};
  const note = (rel) => { sources[rel] = sha256(path.join(repo, rel)); };

  note(UNIFIED);
  const unifiedRows = csvRows(read(UNIFIED));
  const bySociety = new Map();
  for (const r of unifiedRows) {
    if (!bySociety.has(r.society)) bySociety.set(r.society, []);
    bySociety.get(r.society).push(r);
  }
  const names = [...bySociety.keys()].sort();

  const societies = {};
  for (const name of names) {
    const unified = seriesFromRows(bySociety.get(name), 1, false);
    let chosen = unified;
    let source = { kind: "unified", files: [UNIFIED], rule: "JUNO unified panel" };
    const base = fileBaseFor(name);
    if (base === "USA") {
      const files = [1, 2, 3, 4, 5].map((i) => `${NATIONS}/USA_v12opt_pass${i}.csv`);
      if (files.every(exists)) {
        const series = seriesFromRows(files.flatMap((f) => csvRows(read(f))), 3, true);
        if (series.years.length > unified.years.length && isAnnual(series)) {
          files.forEach(note);
          chosen = series;
          source = { kind: "annual-ensemble", files,
            rule: "Five-pass annual ensemble: node-year mean of at least three passes, rounded to 1 dp" };
        }
      }
    } else if (base) {
      const file = `${NATIONS}/${nationFile(base)}`;
      if (exists(file)) {
        const series = seriesFromRows(csvRows(read(file)), 1, false);
        if (series.years.length > unified.years.length && isAnnual(series)) {
          note(file);
          chosen = series;
          source = {
            kind: "annual-ens", files: [file],
            rule: SINGLE_BASES.has(base) ? "Annual single-scorer rows: node-year mean" : "Annual ENS rows: node-year mean",
          };
        }
      }
    }
    // Keep the public range; out-of-range rows are dropped, never shifted.
    const keep = chosen.years.map((y, k) => (y >= YEAR_MIN && y <= YEAR_MAX ? k : -1)).filter((k) => k >= 0);
    const pick = (arr) => keep.map((k) => arr[k]);
    societies[name] = {
      source: Object.assign(source, {
        first: chosen.years[keep[0]], last: chosen.years[keep[keep.length - 1]], observations: keep.length,
      }),
      years: pick(chosen.years), C: pick(chosen.C), K: pick(chosen.K), S: pick(chosen.S), A: pick(chosen.A),
    };
  }

  const all = Object.values(societies);
  return {
    meta: {
      id: PANEL_ID,
      version: PANEL_VERSION,
      built,
      formalism: "JUNO v1.2-Final",
      kernel: "core/juno-v12.js",
      description: "The Social Dynamics Reference Library's 48-society public panel. Raw C, K, S, A scores only; compute every derived value with core/juno-v12.js.",
      societies: all.length,
      observations: all.reduce((n, s) => n + s.years.length, 0),
      yearMin: Math.min(...all.map((s) => s.years[0])),
      yearMax: Math.max(...all.map((s) => s.years[s.years.length - 1])),
      missingYears: "never filled; a society-year appears only when all eight nodes have all four scores",
      sources,
    },
    nodes: NODES,
    societies,
  };
}

/* One society per line keeps diffs readable. */
export function serialisePanel(panel) {
  const lines = Object.entries(panel.societies).map(([name, s]) => `    ${JSON.stringify(name)}: ${JSON.stringify(s)}`);
  return "{\n" +
    `  "meta": ${JSON.stringify(panel.meta, null, 2).replace(/\n/g, "\n  ")},\n` +
    `  "nodes": ${JSON.stringify(panel.nodes)},\n` +
    "  \"societies\": {\n" + lines.join(",\n") + "\n  }\n}\n";
}

if (process.argv[1] && fileURLToPath(import.meta.url) === path.resolve(process.argv[1])) {
  const arg = (flag, fallback) => {
    const i = process.argv.indexOf(flag);
    return i >= 0 ? process.argv[i + 1] : fallback;
  };
  const repo = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
  const out = path.resolve(arg("--out", path.join(repo, "core/data/cams-panel-48.json")));
  const built = arg("--built", new Date().toISOString().slice(0, 10));
  const panel = buildPanel(repo, { built });
  fs.mkdirSync(path.dirname(out), { recursive: true });
  fs.writeFileSync(out, serialisePanel(panel));
  console.log(`Wrote ${path.relative(process.cwd(), out)}: ${panel.meta.societies} societies, ` +
    `${panel.meta.observations} society-years, ${panel.meta.yearMin}-${panel.meta.yearMax}`);
}
