/* The Dynamics Lab (dynamics-lab/) on the shared core.
   Checks that every number the lab shows is the kernel's, that its classifier trace
   always agrees with the kernel's verdict, that the transition counts and the
   what-if are exact, and that the page loads the shared kernel and panel and has
   steady playback controls. */
import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";
import { JUNO, REPO, loadPanel } from "./helpers/common.mjs";
import { runSdrl } from "./helpers/sdrl-harness.mjs";

const require = createRequire(import.meta.url);
const LAB = require(path.join(REPO, "dynamics-lab/lab-data.js"));
const panel = loadPanel();
const data = LAB.buildLabData(panel, JUNO);
const read = (rel) => fs.readFileSync(path.join(REPO, rel), "utf8");
const close = (a, b, eps = 1e-12) => Math.abs(a - b) <= eps;

test("the lab builds all 48 societies and 5,548 society-years from the shared panel", () => {
  assert.equal(data.meta.societies, 48);
  assert.equal(data.meta.observations, 5548);
  assert.equal(data.meta.yearMin, 1750);
  assert.equal(data.meta.yearMax, 2026);
  assert.equal(data.meta.panel, panel.meta.id);
  assert.equal(data.meta.panelVersion, panel.meta.version);
  assert.equal(data.meta.built, panel.meta.built);
  assert.equal(data.meta.formalism, "JUNO v1.2-Final");
  assert.deepEqual(data.nodes, panel.nodes);
  assert.deepEqual(data.regimes, [...JUNO.REGIMES]);
  for (const [name, s] of Object.entries(data.societies)) {
    assert.deepEqual(s.rows.map((r) => r.year), panel.societies[name].years, `${name} years are the panel's, none filled`);
  }
});

test("every row's regime, basin and measures are the kernel's", () => {
  for (const [name, s] of Object.entries(data.societies)) {
    const p = panel.societies[name];
    s.rows.forEach((r, k) => {
      const e = JUNO.evaluate(panel.nodes, p.C[k], p.K[k], p.S[k], p.A[k]);
      const where = `${name} ${r.year}`;
      assert.equal(r.regime, e.regime, `${where} regime`);
      assert.equal(r.basinKey, e.basin.key, `${where} basin`);
      assert.equal(r.basin, e.basin.label, `${where} basin label`);
      for (const key of ["Vbar", "Vmin", "smin", "Bbar", "lambda2", "Vstd"]) assert.equal(r[key], e.metrics[key], `${where} ${key}`);
      assert.equal(r.sk, e.basin.inputs.sk, `${where} S/K`);
      assert.deepEqual(r.V, e.metrics.V, `${where} V`);
      assert.deepEqual(r.s, e.metrics.s, `${where} s`);
      assert.deepEqual(r.nodeBond, e.metrics.nodeBond, `${where} node bonds`);
      assert.equal(r.weakest, panel.nodes[e.metrics.V.indexOf(e.metrics.Vmin)], `${where} weakest node`);
    });
  }
});

test("V̄, V_min, B̄, λ2 and the basin equal the Reference Library's for every society-year", async () => {
  const lib = await runSdrl(REPO);
  for (const [name, s] of Object.entries(lib.data.societies)) {
    const t = data.societies[name];
    assert.deepEqual(t.rows.map((r) => r.year), s.years, name);
    for (let k = 0; k < s.years.length; k++) {
      const r = t.rows[k], where = `${name} ${s.years[k]}`;
      assert.ok(close(r.Vbar, s.V[k], 1e-9), `${where} V̄`);
      assert.ok(close(r.Vmin, s.N[k], 1e-9), `${where} V_min`);
      assert.ok(close(r.Bbar, s.B[k], 1e-9), `${where} B̄`);
      assert.ok(close(r.lambda2, s.L[k], 1e-9), `${where} λ2`);
    }
  }
});

test("spot checks match the core README: Australia 2026", () => {
  const r = data.societies.Australia.rows.at(-1);
  assert.equal(r.year, 2026);
  assert.equal(r.regime, "Strained");
  assert.equal(r.basin, "Early strain");
  assert.equal(r.Vbar.toFixed(2), "8.90");
  assert.equal(r.lambda2.toFixed(3), "2.008");
});

test("the classifier trace agrees with the kernel's verdict for every society-year", () => {
  let n = 0;
  for (const s of Object.values(data.societies)) for (const r of s.rows) {
    const t = LAB.classifierTrace(r, JUNO);
    assert.equal(t.verdict, JUNO.classifyRegime(r), `${s.name} ${r.year}`);
    assert.equal(t.rules.filter((x) => x.first).length, t.verdict === "Unclassified" ? 0 : 1);
    n++;
  }
  assert.equal(n, 5548);
  // and on synthetic aggregates at and around every threshold
  const grid = { Vbar: [-1, 0, 3.999999, 4, 5.9, 6, 9.9, 10, 10.000001, 12], Vmin: [-4, -3, -0.1, 0, 3.9, 4, 5, 5.1, 7],
    smin: [-1, -0.65, -0.650001, -0.3, -0.25, -0.2], Bbar: [0.1, 0.15, 0.19, 0.2, 0.28, 0.280001, 0.4] };
  for (const Vbar of grid.Vbar) for (const Vmin of grid.Vmin) for (const smin of grid.smin) for (const Bbar of grid.Bbar) {
    const agg = { Vbar, Vmin, smin, Bbar };
    assert.equal(LAB.classifierTrace(agg, JUNO).verdict, JUNO.classifyRegime(agg), JSON.stringify(agg));
  }
});

test("the lab's threshold lines are the classifier's thresholds", () => {
  const fromRules = {};
  for (const rule of LAB.RULES) for (const [key, , t] of rule.when) (fromRules[key] ||= new Set()).add(t);
  for (const [key, set] of Object.entries(fromRules)) {
    assert.deepEqual([...set].sort((a, b) => a - b), [...LAB.THRESHOLDS[key]].sort((a, b) => a - b), key);
  }
  assert.deepEqual(LAB.RULES.map((r) => r.regime), JUNO.REGIMES.filter((r) => r !== "Unclassified"));
});

test("transition counts are exact, between successive scored observations", () => {
  const tm = data.transitions;
  const idx = Object.fromEntries(JUNO.REGIMES.map((r, i) => [r, i]));
  const counts = JUNO.REGIMES.map(() => JUNO.REGIMES.map(() => 0));
  let pairs = 0, changes = 0;
  for (const [name, p] of Object.entries(panel.societies)) {
    let prev = null;
    p.years.forEach((y, k) => {
      const reg = JUNO.evaluate(panel.nodes, p.C[k], p.K[k], p.S[k], p.A[k]).regime;
      if (prev !== null) { counts[idx[prev]][idx[reg]]++; pairs++; if (prev !== reg) changes++; }
      prev = reg;
    });
    const list = LAB.regimeChanges(data.societies[name]);
    for (const c of list) {
      assert.notEqual(c.from, c.to);
      assert.equal(c.gap, c.year - c.fromYear);
      assert.ok(p.years.includes(c.year) && p.years.includes(c.fromYear));
    }
  }
  assert.equal(pairs, 5548 - 48);
  assert.equal(tm.pairs, pairs);
  assert.deepEqual(tm.counts, counts);
  const listed = Object.values(data.societies).reduce((n, s) => n + LAB.regimeChanges(s).length, 0);
  assert.equal(listed, changes);
});

test("change since the last observation is the difference of the kernel's node values", () => {
  const s = data.societies.Germany;
  assert.equal(LAB.nodeChange(s, 0), null);
  for (let k = 1; k < s.rows.length; k++) {
    const c = LAB.nodeChange(s, k);
    assert.equal(c.fromYear, s.rows[k - 1].year);
    c.dV.forEach((d, i) => assert.ok(close(d, s.rows[k].V[i] - s.rows[k - 1].V[i])));
    assert.ok(close(c.dVbar, s.rows[k].Vbar - s.rows[k - 1].Vbar));
  }
});

test("the what-if recalculates one year with the kernel, within 0 to 10", () => {
  const p = panel.societies.Australia, k = p.years.indexOf(2026), i = panel.nodes.indexOf("Hands");
  const none = LAB.whatIf(panel, JUNO, "Australia", 2026, {});
  assert.deepEqual(none.after, none.before);
  assert.deepEqual(none.before, JUNO.evaluate(panel.nodes, p.C[k], p.K[k], p.S[k], p.A[k]));

  const w = LAB.whatIf(panel, JUNO, "Australia", 2026, { Hands: { S: 2, C: -1.25 } });
  const S = p.S[k].slice(), C = p.C[k].slice();
  S[i] = Math.round(Math.min(10, S[i] + 2) * 10) / 10;
  C[i] = Math.round(Math.max(0, C[i] - 1.25) * 10) / 10;
  assert.deepEqual(w.after, JUNO.evaluate(panel.nodes, C, p.K[k], S, p.A[k]));
  assert.deepEqual(w.scores.K, p.K[k]);
  assert.equal(p.S[k][i], panel.societies.Australia.S[k][i], "the panel itself is not changed");

  const big = LAB.whatIf(panel, JUNO, "Australia", 2026, { Hands: { S: 50, K: -50 } });
  assert.equal(big.scores.S[i], 10);
  assert.equal(big.scores.K[i], 0);
  assert.throws(() => LAB.whatIf(panel, JUNO, "Australia", 1700, {}));
  assert.throws(() => LAB.whatIf(panel, JUNO, "Australia", 2026, { Nobody: { C: 1 } }));
  assert.throws(() => LAB.whatIf(panel, JUNO, "Australia", 2026, { Hands: { C: NaN } }));
});

test("the page loads the shared kernel and panel, and draws no maths of its own", () => {
  const html = read("dynamics-lab/index.html");
  assert.match(html, /<script src="\.\.\/core\/juno-v12\.js"><\/script>/);
  assert.equal(LAB.PANEL_URL, "../core/data/cams-panel-48.json");
  assert.equal(LAB.COMPANION_URL, "../core/data/cams-panel-claude-m5n.json");
  assert.ok(!fs.existsSync(path.join(REPO, "dynamics-lab/data")), "no private copy of the data");
  for (const rel of ["dynamics-lab/lab.js", "dynamics-lab/lab-data.js"]) {
    const src = read(rel);
    assert.doesNotMatch(src, /Math\.pow\(\s*2/, `${rel} restates the bond formula`);
    assert.doesNotMatch(src, /0\.5\s*\*\s*A\b|C\s*\+\s*K\s*-\s*S/, `${rel} restates the node value`);
    assert.doesNotMatch(src, /0\.6\s*\*\s*C/, `${rel} restates the bond quality`);
    assert.doesNotMatch(src, /fetch\((?!L\.(PANEL_URL|COMPANION_URL)\b)/, `${rel} fetches something other than the shared panels`);
  }
  assert.match(html, /id="sourceFoot"/, "footer prints the panel version");
  assert.match(html, /Exploratory, not a forecast/);
});

test("playback has a labelled Play/Pause button, four speeds and a fixed-width verdict", () => {
  const html = read("dynamics-lab/index.html"), css = read("dynamics-lab/styles.css");
  assert.match(html, /<button[^>]*id="playBtn"[^>]*aria-pressed="false"/);
  assert.match(html, /<span class="play-text" id="playText">Play<\/span>/);
  const speeds = [...html.matchAll(/<option value="([\d.]+)"[^>]*>(Slow|Normal|Fast|Fastest)<\/option>/g)].map((m) => [m[2], Number(m[1])]);
  assert.deepEqual(speeds, [["Slow", 0.5], ["Normal", 1], ["Fast", 2], ["Fastest", 4]]);
  // the verdict and basin cells hold the longest labels at a fixed width
  const longestRegime = Math.max(...JUNO.REGIMES.map((r) => r.length));
  const longestBasin = Math.max(...Object.values(JUNO.BASINS).map((b) => b.length));
  assert.match(css, new RegExp(`\\.vc-regime \\{[^}]*width: ${longestRegime}ch`));
  assert.match(css, new RegExp(`\\.vc-basin \\{[^}]*width: ${longestBasin}ch`));
  assert.match(css, /\.vc-year \{[^}]*min-width: 4ch/);
  assert.match(css, /\.ctl-year \{[^}]*width: \d+px/);
  assert.match(css, /\.btn-play \{[^}]*width: \d+px/);
  // the regime leads and the basin sits beside it
  assert.ok(html.indexOf('id="chipRegime"') < html.indexOf('id="chipBasin"'));
});
