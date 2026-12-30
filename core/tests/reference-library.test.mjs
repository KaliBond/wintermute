/* The shared core against the Social Dynamics Reference Library as it runs today.
   sdrl/bootstrap.js is executed in a Node sandbox with local files, so these are
   the library's own outputs, not a copy of its code. */
import test from "node:test";
import assert from "node:assert/strict";
import { JUNO, REPO, loadPanel } from "./helpers/common.mjs";
import { runSdrl } from "./helpers/sdrl-harness.mjs";
import { loadSdrlBasin } from "./helpers/sdrl-basin.mjs";

const panel = loadPanel();
const lib = await runSdrl(REPO);
const basinAt = loadSdrlBasin(REPO, lib.data.nodes);
const norm = (s) => s.toLowerCase().replace(/[^a-z]/g, "");
const evalAt = (name, year) => {
  const s = panel.societies[name], k = s.years.indexOf(year);
  assert.ok(k >= 0, `${name} ${year} is not in the panel`);
  return JUNO.evaluate(panel.nodes, s.C[k], s.K[k], s.S[k], s.A[k]);
};

test("panel holds the library's 48 societies, years and raw scores exactly", () => {
  assert.deepEqual(panel.nodes, lib.data.nodes);
  assert.deepEqual(Object.keys(panel.societies).sort(), Object.keys(lib.data.societies).sort());
  assert.equal(panel.meta.observations, lib.report.observations);
  for (const [name, s] of Object.entries(lib.data.societies)) {
    const p = panel.societies[name];
    assert.deepEqual(p.years, s.years, name);
    assert.deepEqual(p.C, s.C, `${name} C`);
    assert.deepEqual(p.K, s.K, `${name} K`);
    assert.deepEqual(p.S, s.S_v, `${name} S`);
    assert.deepEqual(p.A, s.A, `${name} A`);
    assert.equal(p.source.kind === "unified" ? "unified" : "mounted", s.source.kind === "unified" ? "unified" : "mounted", name);
  }
});

test("V̄, V_min, B̄, λ2 and the basin match the library for all 5,548 society-years", () => {
  let n = 0;
  for (const [name, s] of Object.entries(lib.data.societies)) {
    for (let k = 0; k < s.years.length; k++, n++) {
      const p = panel.societies[name];
      const e = JUNO.evaluate(panel.nodes, p.C[k], p.K[k], p.S[k], p.A[k]);
      const where = `${name} ${s.years[k]}`;
      assert.ok(Math.abs(e.metrics.Vbar - s.V[k]) < 1e-9, `V̄ ${where}`);
      assert.ok(Math.abs(e.metrics.Vmin - s.N[k]) < 1e-9, `V_min ${where}`);
      assert.ok(Math.abs(e.metrics.Bbar - s.B[k]) < 1e-12, `B̄ ${where}`);
      assert.ok(Math.abs(e.metrics.lambda2 - s.L[k]) < 1e-9, `λ2 ${where}`);
      assert.equal(e.basin.key, basinAt(s, k), `basin ${where}`);
    }
  }
  assert.equal(n, 5548);
});

test("regime matches wherever the library already runs v1.2-Final", () => {
  // The library classifies mounted annual rows with v1.2-Final and shows the
  // panel's older CAMS v1 labels for fallback rows. The core uses v1.2-Final for
  // all rows, so verdicts may differ only on fallback rows.
  const changed = [];
  for (const [name, s] of Object.entries(lib.data.societies)) {
    for (let k = 0; k < s.years.length; k++) {
      const p = panel.societies[name];
      const e = JUNO.evaluate(panel.nodes, p.C[k], p.K[k], p.S[k], p.A[k]);
      const shown = lib.data.regimes[s.R[k]].label;
      if (norm(shown) === norm(e.regime)) continue;
      assert.equal(s.source.classifier, "original panel labels", `${name} ${s.years[k]}: ${shown} vs ${e.regime}`);
      changed.push(`${name} ${s.years[k]}`);
    }
  }
  console.log(`# ${changed.length} fallback society-years change verdict under v1.2-Final`);
});

test("spot checks: the society-years the rebuild plan names", () => {
  const au = evalAt("Australia", 2026);
  assert.equal(au.metrics.Vbar.toFixed(2), "8.90");
  assert.equal(au.metrics.lambda2.toFixed(3), "2.008");
  assert.equal(au.metrics.Bbar.toFixed(6), "0.275894");
  assert.equal(au.regime, "Strained");
  assert.equal(au.basin.label, "Early strain");

  // Germany 2026: the library and Instrument show "Local node failure" (CAMS v1
  // panel label); V_min is 5.2, so v1.2-Final reads Strained.
  const de = evalAt("Germany", 2026);
  assert.equal(de.metrics.Vmin.toFixed(1), "5.2");
  assert.equal(de.regime, "Strained");

  const us = evalAt("USA", 2025);                           // mounted five-pass ensemble
  assert.equal(us.regime, "Local Node Failure");
  assert.equal(us.basin.label, "Archipelago");

  assert.equal(evalAt("Latvia", 2025).regime, "Local Node Failure");
  assert.equal(evalAt("Philippines", 2016).regime, "Strained");
});

test("the library's year slider stays put: the verdict chip fits the longest label", async () => {
  const fs = await import("node:fs"); const path = await import("node:path"); const vm = await import("node:vm");
  const ctx = {}; vm.createContext(ctx);
  vm.runInContext(fs.readFileSync(path.join(REPO, "sdrl/data/data.js"), "utf8") + ";this.D = CAMS_DATA;", ctx);
  const longest = Math.max(...ctx.D.regimes.map((r) => r.label.length));
  const css = fs.readFileSync(path.join(REPO, "sdrl/styles.css"), "utf8");
  const m = css.match(/\.year-chip em \{[^}]*width: calc\((\d+)ch/);
  assert.ok(m, "the verdict text has a fixed width");
  assert.ok(Number(m[1]) >= longest, `chip width ${m[1]}ch fits the longest verdict (${longest} characters)`);
  assert.match(fs.readFileSync(path.join(REPO, "sdrl/repair.css"), "utf8"), /\.ctl-year \{[^}]*flex: 0 0 340px/);
});
