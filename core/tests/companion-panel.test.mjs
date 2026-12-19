import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";
import { REPO, PANEL_FILE } from "./helpers/common.mjs";
import { buildClaudePanel, RUNS } from "../build-panel-claude.mjs";
import { serialisePanel } from "../build-panel.mjs";

const require = createRequire(import.meta.url);
const JUNO = require("../juno-v12.js");
const COMPANION_FILE = path.join(REPO, "core/data/cams-panel-claude-m5n.json");
const main = JSON.parse(fs.readFileSync(PANEL_FILE, "utf8"));
const companion = JSON.parse(fs.readFileSync(COMPANION_FILE, "utf8"));

test("companion panel matches a fresh build from its sources", () => {
  const rebuilt = serialisePanel(buildClaudePanel(REPO, { built: companion.meta.built }));
  assert.ok(rebuilt === fs.readFileSync(COMPANION_FILE, "utf8"),
    "core/data/cams-panel-claude-m5n.json is stale: run node core/build-panel-claude.mjs");
});

test("companion panel: same format as the main panel, raw scores only, complete rows", () => {
  assert.equal(companion.meta.id, "cams-panel-claude-m5n");
  assert.deepEqual(companion.nodes, main.nodes);
  assert.equal(Object.keys(companion.societies).length, RUNS.length);
  for (const [name, s] of Object.entries(companion.societies)) {
    assert.equal(s.source.kind, "claude-m5n", name);
    assert.ok(s.years.every((y, i) => i === 0 || y > s.years[i - 1]), `${name}: years ascending`);
    for (const key of ["C", "K", "S", "A"]) {
      assert.equal(s[key].length, s.years.length, `${name} ${key}`);
      for (const row of s[key]) assert.ok(row.length === 8 && row.every(Number.isFinite), `${name} ${key}: 8 numbers`);
    }
    assert.ok(!(name in main.societies), `${name} must not shadow a reference series`);
  }
});

test("companion panel agrees with the tools index (cams_index.json) for every run", () => {
  const index = JSON.parse(fs.readFileSync(path.join(REPO, "cleaned_datasets/cams_index.json"), "utf8").replace(/^﻿/, ""));
  for (const [name, s] of Object.entries(companion.societies)) {
    const series = index[name];
    assert.ok(series, `${name} missing from cams_index.json`);
    assert.deepEqual(s.years, Object.keys(series).map(Number), `${name}: same years`);
    s.years.forEach((y, k) => main.nodes.forEach((node, i) => {
      assert.deepEqual([s.C[k][i], s.K[k][i], s.S[k][i], s.A[k][i]], series[String(y)][node], `${name} ${y} ${node}`);
    }));
  }
});

test("mergePanels keeps both panels whole and recounts", () => {
  const merged = JUNO.mergePanels(main, companion);
  assert.equal(merged.meta.id, "cams-panel-48 + cams-panel-claude-m5n");
  assert.equal(merged.meta.societies, 48 + RUNS.length);
  assert.equal(merged.meta.observations, main.meta.observations + companion.meta.observations);
  assert.equal(merged.meta.yearMin, Math.min(main.meta.yearMin, companion.meta.yearMin));
  assert.equal(merged.meta.companions[0].id, "cams-panel-claude-m5n");
  for (const name of Object.keys(main.societies)) assert.equal(merged.societies[name], main.societies[name]);
  assert.equal(Object.keys(main.societies).length, 48, "main panel not mutated");
  assert.equal(JUNO.mergePanels(main, null), main, "missing companion falls back to the main panel");
  assert.throws(() => JUNO.mergePanels(main, { meta: { id: "x" }, nodes: main.nodes,
    societies: { Australia: main.societies.Australia } }), /both panels/);
});

test("every companion society-year evaluates to a known regime", () => {
  const regimes = new Set(Object.values(JUNO.REGIMES || {}).map(String));
  for (const name of Object.keys(companion.societies)) {
    for (const r of JUNO.evaluateSociety(companion, name)) {
      assert.ok(typeof r.regime === "string" && r.regime.length, `${name} ${r.year}`);
      if (regimes.size) assert.ok(regimes.has(r.regime), `${name} ${r.year}: ${r.regime}`);
      assert.notEqual(r.regime, "Unclassified", `${name} ${r.year}: data-integrity tripwire`);
    }
  }
});
