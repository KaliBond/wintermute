/* The Society Instrument (society-instrument/) on the shared core.
   Checks the data its loader builds, the maths its app.js uses, and that the page
   loads the shared kernel and panel rather than its own copies. */
import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { createRequire } from "node:module";
import { JUNO, REPO, loadPanel } from "./helpers/common.mjs";
import { runSdrl } from "./helpers/sdrl-harness.mjs";

const require = createRequire(import.meta.url);
const { buildInstrumentData, REGIME_ORDER } = require(path.join(REPO, "society-instrument/loader.js"));
const panel = loadPanel();
const data = buildInstrumentData(panel, JUNO);
const lib = await runSdrl(REPO);
const at = (name, year) => {
  const s = data.societies[name], k = s.years.indexOf(year);
  assert.ok(k >= 0, `${name} ${year} missing`);
  return { s, k };
};

test("loader builds all 48 societies and 5,548 society-years from the shared panel", () => {
  assert.equal(data.meta.societies, 48);
  assert.equal(data.meta.observations, 5548);
  assert.equal(data.meta.yearMin, 1750);
  assert.equal(data.meta.yearMax, 2026);
  assert.equal(data.meta.panel, panel.meta.id);
  assert.equal(data.meta.panelVersion, panel.meta.version);
  assert.equal(data.meta.formalism, "JUNO v1.2-Final");
  assert.deepEqual([...REGIME_ORDER].sort(), [...JUNO.REGIMES].sort());
});

test("every row's regime is the kernel's v1.2-Final verdict, with the basin alongside", () => {
  for (const [name, s] of Object.entries(data.societies)) {
    const p = panel.societies[name];
    assert.equal(s.source.classifier, "JUNO v1.2-Final");
    for (let k = 0; k < s.years.length; k++) {
      const e = JUNO.evaluate(panel.nodes, p.C[k], p.K[k], p.S[k], p.A[k]);
      assert.equal(data.regimes[s.R[k]].label, e.regime, `${name} ${s.years[k]}`);
      assert.equal(s.basin[k], e.basin.key, `${name} ${s.years[k]} basin`);
    }
  }
});

test("V̄, σV, V_min, B̄ and λ2 equal the Reference Library's for every society-year", () => {
  for (const [name, s] of Object.entries(lib.data.societies)) {
    const t = data.societies[name];
    assert.deepEqual(t.years, s.years, name);
    for (let k = 0; k < s.years.length; k++) {
      const where = `${name} ${s.years[k]}`;
      for (const key of ["V", "S", "N", "B", "L"]) assert.ok(Math.abs(t[key][k] - s[key][k]) < 1e-9, `${where} ${key}`);
    }
  }
});

test("regimes agree with the library wherever it already uses v1.2-Final", () => {
  let mounted = 0, changed = 0;
  for (const [name, s] of Object.entries(lib.data.societies)) {
    const t = data.societies[name];
    for (let k = 0; k < s.years.length; k++) {
      const a = data.regimes[t.R[k]].label.toLowerCase(), b = lib.data.regimes[s.R[k]].label.toLowerCase();
      if (s.source.classifier === "JUNO v1.2-Final") { mounted++; assert.equal(a, b, `${name} ${s.years[k]}`); }
      else if (a !== b) changed++;
    }
  }
  assert.ok(mounted > 0);
  // The library's 45 unified-panel societies keep older CAMS v1 labels; this many change.
  assert.equal(changed, 1626, "fallback rows whose verdict changes");
});

test("spot checks: Australia 2026, Germany 2026, USA 2025", () => {
  let { s, k } = at("Australia", 2026);
  assert.equal(s.V[k].toFixed(2), "8.90");
  assert.equal(s.L[k].toFixed(3), "2.008");
  assert.equal(data.regimes[s.R[k]].label, "Strained");
  assert.equal(s.basin[k], "EARLY_STRAIN");
  ({ s, k } = at("Germany", 2026));
  assert.equal(s.N[k].toFixed(1), "5.2");
  assert.equal(data.regimes[s.R[k]].label, "Strained");
  ({ s, k } = at("USA", 2025));
  assert.equal(data.regimes[s.R[k]].label, "Local Node Failure");
  assert.equal(s.basin[k], "ARCHIPELAGO");
});

test("the instrument's app.js takes its maths from the shared kernel", () => {
  const src = fs.readFileSync(path.join(REPO, "society-instrument/app.js"), "utf8");
  const a = src.indexOf("const canon = (() => {"), b = src.indexOf("/* ---------------- state");
  assert.ok(a > 0 && b > a, "canon block found");
  const ctx = vm.createContext({ JUNO, NODES: panel.nodes, NN: 8, Math });
  vm.runInContext(src.slice(a, b) + "\nthis.canon = canon;", ctx);
  const { s: p, k } = (() => { const s = panel.societies.Australia; return { s, k: s.years.indexOf(2026) }; })();
  const sys = ctx.canon.system(p.C[k], p.K[k], p.S[k], p.A[k]);
  const ref = JUNO.system(p.C[k], p.K[k], p.S[k], p.A[k]);
  assert.equal(sys.lambda2, ref.lambda2);
  assert.equal(sys.B_eff, ref.Bbar);
  assert.equal(sys.V_mean, ref.Vbar);
  assert.equal(sys.regime, "Strained");
  const B = ctx.canon.bondMatrix(p.C[k], p.K[k], p.S[k], p.A[k]);
  for (let i = 0; i < 8; i++) assert.equal(B[i][i], 0, "zero diagonal");
  assert.ok(!/B\[i\]\[i\] = 1/.test(src), "no self-bond left in app.js");
});

test("the page loads the shared kernel and loader, not its own data copy", () => {
  const html = fs.readFileSync(path.join(REPO, "society-instrument/index.html"), "utf8");
  const scripts = [...html.matchAll(/<script src="([^"]+)"/g)].map((m) => m[1]);
  assert.deepEqual(scripts, ["../core/juno-v12.js", "loader.js"]);
  for (const f of ["app.js", "repair.js", "loader.js", "styles.css", "repair.css"]) {
    assert.ok(fs.existsSync(path.join(REPO, "society-instrument", f)), f);
  }
  const loader = fs.readFileSync(path.join(REPO, "society-instrument/loader.js"), "utf8");
  assert.ok(loader.includes('"../core/data/cams-panel-48.json"'));
  assert.ok(!fs.existsSync(path.join(REPO, "society-instrument/data")), "no local data copy");
});

test("the year controls stay put: the verdict chip fits the longest label and playback is labelled", () => {
  const css = fs.readFileSync(path.join(REPO, "society-instrument/styles.css"), "utf8");
  const longest = Math.max(...REGIME_ORDER.map((r) => r.length));
  const m = css.match(/\.year-chip em \{[^}]*width: calc\((\d+)ch/);
  assert.ok(m, "the verdict text has a fixed width");
  assert.ok(Number(m[1]) >= longest, `chip width ${m[1]}ch fits the longest verdict (${longest} characters)`);
  assert.match(fs.readFileSync(path.join(REPO, "society-instrument/repair.css"), "utf8"), /\.ctl-year \{[^}]*flex: 0 0 340px/);
  const html = fs.readFileSync(path.join(REPO, "society-instrument/index.html"), "utf8");
  assert.match(html, /<span class="play-text" id="playText">Play<\/span>/);
  const speeds = [...html.matchAll(/<option value="([\d.]+)"/g)].map((x) => Number(x[1]));
  assert.deepEqual(speeds, [0.5, 1, 2, 4]);
});
