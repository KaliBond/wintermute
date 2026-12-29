#!/usr/bin/env node
/* Builds core/data/cams-panel-claude-m5n.json, the companion panel for the Explore tools.
 *
 * It holds the December 2026 Claude-only camnationsm5n runs (five independent Claude
 * passes per run, rubric v1.2-OPT), in exactly the format of core/data/cams-panel-48.json:
 * raw Coherence, Capacity, Stress and Abstraction only. Every derived value (V̄, B̄, λ2,
 * regime, basin) is computed in the browser by core/juno-v12.js, as for the main panel.
 *
 * The 48-society reference panel is not changed. The tools load this file beside it and
 * merge it with JUNO.mergePanels(), so each run appears as its own labelled entry
 * ("Russia (Claude m5n 1800-2026)") next to the reference series for the same country.
 *
 * Source rule: each run's ENS file in cleaned_datasets/ (one ensemble-mean row per
 * node-year). A society-year is kept only when all eight nodes have all four scores;
 * NA years are left out, never filled. Labels match cleaned_datasets/cams_index.json.
 *
 * Usage: node core/build-panel-claude.mjs [--built YYYY-MM-DD] [--out path]
 */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { NODES, YEAR_MIN, YEAR_MAX, csvRows, seriesFromRows, sha256, serialisePanel } from "./build-panel.mjs";

export const PANEL_ID = "cams-panel-claude-m5n";
export const PANEL_VERSION = "1.0.0";
export const GROUP = "Claude m5n runs, December 2026";

const D = "cleaned_datasets";
/* [label, ENS file]. Same labels and order as ingest_dec2026_societies.py. */
export const RUNS = [
  ["Sweden (Claude m5n 1880-2026)", `${D}/Sweden_ENS_1880_2026_claude_m5n.csv`],
  ["Denmark (Claude m5n 1880-2026)", `${D}/Denmark_ENS_1880_2026_claude_m5n.csv`],
  ["Iceland (Claude m5n 1880-2026)", `${D}/Iceland_ENS_1880_2026_claude_m5n.csv`],
  ["Iceland (Claude m5n 1990-2026)", `${D}/Iceland_ENS_1990_2026_claude_m5n.csv`],
  ["Estonia (Claude m5n 1950-2025)", `${D}/Estonia_ENS_1950_2025_claude_m5n.csv`],
  ["Iran (Claude m5n 1880-2026)", `${D}/Iran_ENS_1880_2026_claude_m5n.csv`],
  ["Iraq (Claude m5n 1880-2026)", `${D}/Iraq_ENS_1880_2026_claude_m5n.csv`],
  ["Thailand (Claude m5n 1890-2026)", `${D}/Thailand_ENS_1890_2026_claude_m5n.csv`],
  ["USA (Claude m5n 1800-2026)", `${D}/USA_ENS_1800_2026_claude_m5n.csv`],
  ["Ukraine (Claude m5n 1990-2026, Q4)", `${D}/Ukraine_ENS_1990_2026_Q4annual_claude_m5n.csv`],
  ["Germany (Claude m5n 1800-2026)", `${D}/Germany_ENS_1800_2026_claude_m5n.csv`],
  ["GDR (Claude m5n 1949-1990)", `${D}/GDR_ENS_1949_1990_claude_m5n.csv`],
  ["Austria (Claude m5n 1800-2026)", `${D}/Austria_ENS_1800_2026_claude_m5n.csv`],
  ["Vietnam (Claude m5n 1800-2026)", `${D}/Vietnam_ENS_1800_2026_claude_m5n.csv`],
  ["Saudi Arabia (Claude m5n 2010-2026, Q4)", `${D}/Saudi_Arabia_ENS_2010_2026_Q4annual_claude_m5n.csv`],
  ["Israel (Claude m5n 2010-2026, Q4)", `${D}/Israel_ENS_2010_2026_Q4annual_claude_m5n.csv`],
  ["UAE (Claude m5n 2010-2026, Q4)", `${D}/UAE_ENS_2010_2026_Q4annual_claude_m5n.csv`],
  ["Iran (Claude m5n 2010-2026, Q4)", `${D}/Iran_ENS_2010_2026_Q4annual_claude_m5n.csv`],
  ["Iran (Claude m5n 1800-2026, run 2)", `${D}/Iran_ENS_1800_2026_claude_m5n_r2.csv`],
  ["New Zealand (Claude m5n 1800-2026)", `${D}/NewZealand_ENS_1800_2026_claude_m5n.csv`],
  ["Australia (Claude m5n 1800-2026)", `${D}/Australia_ENS_1800_2026_claude_m5n.csv`],
  ["North Vietnam (Claude m5n 1945-1975)", `${D}/NorthVietnam_ENS_1945_1975_claude_m5n.csv`],
  ["South Vietnam (Claude m5n 1954-1975)", `${D}/SouthVietnam_ENS_1954_1975_claude_m5n.csv`],
  ["North Korea (Claude m5n 1945-2026)", `${D}/NorthKorea_ENS_1945_2026_claude_m5n.csv`],
  ["South Korea (Claude m5n 1945-2026)", `${D}/SouthKorea_ENS_1945_2026_claude_m5n.csv`],
  ["Syria (Claude m5n 1800-2026)", `${D}/Syria_ENS_1800_2026_claude_m5n.csv`],
  ["Lebanon (Claude m5n 1800-2026)", `${D}/Lebanon_ENS_1800_2026_claude_m5n.csv`],
  ["Cambodia (Claude m5n 1800-2026)", `${D}/Cambodia_ENS_1800_2026_claude_m5n.csv`],
  ["Greece (Claude m5n 1800-2026)", `${D}/Greece_ENS_1800_2026_claude_m5n.csv`],
  ["Türkiye (Claude m5n 1800-2026)", `${D}/Turkiye_ENS_1800_2026_claude_m5n.csv`],
  ["The Gambia (Claude m5n 1800-2026)", `${D}/Gambia_ENS_1800_2026_claude_m5n.csv`],
  ["Laos (Claude m5n 1800-2026)", `${D}/Laos_ENS_1800_2026_claude_m5n.csv`],
  ["Sri Lanka (Claude m5n 1800-2026)", `${D}/SriLanka_ENS_1800_2026_claude_m5n.csv`],
  ["Burma (Claude m5n 1800-2026)", `${D}/Burma_ENS_1800_2026_claude_m5n.csv`],
  ["South Africa (Claude m5n 1800-2026)", `${D}/SouthAfrica_ENS_1800_2026_claude_m5n.csv`],
  ["Morocco (Claude m5n 1800-2026)", `${D}/Morocco_ENS_1800_2026_claude_m5n.csv`],
  ["Ghana (Claude m5n 1800-2026)", `${D}/Ghana_ENS_1800_2026_claude_m5n.csv`],
  ["Senegal (Claude m5n 1800-2026)", `${D}/Senegal_ENS_1800_2026_claude_m5n.csv`],
  ["Kenya (Claude m5n 1800-2026)", `${D}/Kenya_ENS_1800_2026_claude_m5n.csv`],
  ["Democratic Republic of the Congo (Claude m5n 1800-2026)", `${D}/DRC_ENS_1800_2026_claude_m5n.csv`],
  ["Chad (Claude m5n 1800-2026)", `${D}/Chad_ENS_1800_2026_claude_m5n.csv`],
  ["Nigeria (Claude m5n 1800-2026)", `${D}/Nigeria_ENS_1800_2026_claude_m5n.csv`],
  ["Guinea (Claude m5n 1800-2026)", `${D}/Guinea_ENS_1800_2026_claude_m5n.csv`],
  ["Sudan (Claude m5n 1800-2026)", `${D}/Sudan_ENS_1800_2026_claude_m5n.csv`],
  ["Tunisia (Claude m5n 1800-2026)", `${D}/Tunisia_ENS_1800_2026_claude_m5n.csv`],
  ["Libya (Claude m5n 1800-2026)", `${D}/Libya_ENS_1800_2026_claude_m5n.csv`],
  ["Ethiopia (Claude m5n 1800-2026)", `${D}/Ethiopia_ENS_1800_2026_claude_m5n.csv`],
  ["Italy (Claude m5n 1861-2026)", `${D}/Italy_ENS_1861_2026_claude_m5n.csv`],
  ["China (Claude m5n 1800-2026)", `${D}/China_ENS_1800_2026_claude_m5n.csv`],
  ["Russia (Claude m5n 1800-2026)", `${D}/Russia_ENS_1800_2026_claude_m5n.csv`],
  ["Egypt (Claude m5n 1800-2026)", `${D}/Egypt_ENS_1800_2026_claude_m5n.csv`],
  ["Afghanistan (Claude m5n 1800-2026)", `${D}/Afghanistan_ENS_1800_2026_claude_m5n.csv`],
  ["Iran (Claude m5n 1800-2026)", `${D}/Iran_ENS_1800_2026_claude_m5n.csv`],
  ["Maori (Claude m5n 1800-2020, 5-yearly)", `${D}/Maori_ENS_1800_2020_5yr_claude_m5n.csv`],
  ["Aboriginal and Torres Strait Islander (Claude m5n 1800-2020, 5-yearly)",
    `${D}/AboriginalTSI_ENS_1800_2020_5yr_claude_m5n.csv`],
  /* Claude Opus 5.6 runs, 27 Dec 2026. Compare levels only between runs with the same setup. */
  ["China (Claude m5n Opus 5.6 1800-2026, december setup)", `${D}/China_ENS_1800_2026_claude_m5n_opus56_december_setup.csv`],
  ["Denmark (Claude m5n Opus 5.6 1800-2026, december setup)", `${D}/Denmark_ENS_1800_2026_claude_m5n_opus56_december_setup.csv`],
  ["Denmark (Claude m5n Opus 5.6 1800-2026, revised setup)", `${D}/Denmark_ENS_1800_2026_claude_m5n_opus56_revised_setup.csv`],
  ["Denmark (Claude m5n Opus 5.6 1880-2026, december setup)", `${D}/Denmark_ENS_1880_2026_claude_m5n_opus56_december_setup.csv`],
  ["Egypt (Claude m5n Opus 5.6 1800-2026, december setup)", `${D}/Egypt_ENS_1800_2026_claude_m5n_opus56_december_setup.csv`],
  ["Ireland (Claude m5n Opus 5.6 1800-2026, revised setup)", `${D}/Ireland_ENS_1800_2026_claude_m5n_opus56_revised_setup.csv`],
  ["Latvia (Claude m5n Opus 5.6 1800-2026, revised setup)", `${D}/Latvia_ENS_1800_2026_claude_m5n_opus56_revised_setup.csv`],
  ["Lithuania (Claude m5n Opus 5.6 1800-2026, revised setup)", `${D}/Lithuania_ENS_1800_2026_claude_m5n_opus56_revised_setup.csv`],
  ["Netherlands (Claude m5n Opus 5.6 1800-2026, revised setup)", `${D}/Netherlands_ENS_1800_2026_claude_m5n_opus56_revised_setup.csv`],
  ["Portugal (Claude m5n Opus 5.6 1800-2026, revised setup)", `${D}/Portugal_ENS_1800_2026_claude_m5n_opus56_revised_setup.csv`],
  ["Spain (Claude m5n Opus 5.6 1800-2026, revised setup)", `${D}/Spain_ENS_1800_2026_claude_m5n_opus56_revised_setup.csv`],
];

export function buildClaudePanel(repo, { built }) {
  if (!/^\d{4}-\d{2}-\d{2}$/.test(String(built))) throw new Error("built must be a YYYY-MM-DD date");
  const sources = {};
  const societies = {};
  for (const [label, file] of RUNS) {
    const abs = path.join(repo, file);
    sources[file] = sha256(abs);
    const s = seriesFromRows(csvRows(fs.readFileSync(abs, "utf8")), 1, false);
    const keep = s.years.map((y, k) => (y >= YEAR_MIN && y <= YEAR_MAX ? k : -1)).filter((k) => k >= 0);
    if (!keep.length) throw new Error(`${file}: no complete society-years`);
    const pick = (arr) => keep.map((k) => arr[k]);
    societies[label] = {
      source: {
        kind: "claude-m5n", files: [file], group: GROUP,
        rule: "Claude-only five-pass ensemble mean (camnationsm5n, rubric v1.2-OPT); NA years left out",
        first: s.years[keep[0]], last: s.years[keep[keep.length - 1]], observations: keep.length,
      },
      years: pick(s.years), C: pick(s.C), K: pick(s.K), S: pick(s.S), A: pick(s.A),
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
      description: "Companion to cams-panel-48: the December 2026 Claude-only camnationsm5n runs. Raw C, K, S, A scores only; compute every derived value with core/juno-v12.js.",
      group: GROUP,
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

if (process.argv[1] && fileURLToPath(import.meta.url) === path.resolve(process.argv[1])) {
  const arg = (flag, fallback) => {
    const i = process.argv.indexOf(flag);
    return i >= 0 ? process.argv[i + 1] : fallback;
  };
  const repo = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
  const out = path.resolve(arg("--out", path.join(repo, "core/data/cams-panel-claude-m5n.json")));
  const built = arg("--built", new Date().toISOString().slice(0, 10));
  const panel = buildClaudePanel(repo, { built });
  fs.mkdirSync(path.dirname(out), { recursive: true });
  fs.writeFileSync(out, serialisePanel(panel));
  console.log(`Wrote ${path.relative(process.cwd(), out)}: ${panel.meta.societies} societies, ` +
    `${panel.meta.observations} society-years, ${panel.meta.yearMin}-${panel.meta.yearMax}`);
}
