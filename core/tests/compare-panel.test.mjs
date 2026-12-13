/* Compare and Panel (compare-panel/) on the shared core.
   Checks that every number the page shows is the kernel's own, that missing years are
   never filled, that the verdict chips have room for the longest label, and that the
   page loads the shared kernel and panel rather than its own copies. */
import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";
import { JUNO, REPO, loadPanel } from "./helpers/common.mjs";

const require = createRequire(import.meta.url);
const CP = require(path.join(REPO, "compare-panel/data.js"));
const panel = loadPanel();
const data = CP.buildCompareData(panel, JUNO);
const read = (rel) => fs.readFileSync(path.join(REPO, rel), "utf8");
const close = (a, b, msg) => assert.ok(Math.abs(a - b) < 1e-9, `${msg}: ${a} vs ${b}`);

test("builds all 48 societies and 5,548 society-years from the shared panel", () => {
  assert.equal(data.meta.societies, 48);
  assert.equal(data.meta.observations, 5548);
  assert.equal(data.meta.yearMin, 1750);
  assert.equal(data.meta.yearMax, 2026);
  assert.equal(data.meta.panel, panel.meta.id);
  assert.equal(data.meta.panelVersion, panel.meta.version);
  assert.equal(data.meta.formalism, "JUNO v1.2-Final");
  assert.equal(data.meta.kernelVersion, JUNO.KERNEL_VERSION);
  assert.deepEqual(data.nodes, panel.nodes);
  assert.deepEqual([...CP.REGIME_ORDER].sort(), [...JUNO.REGIMES].sort());
  for (const r of CP.REGIME_ORDER) assert.match(CP.REGIME_COLOR[r], /^#[0-9a-f]{6}$/i);
});

test("every regime, basin and metric equals the kernel's evaluate()", () => {
  let n = 0;
  for (const [name, s] of Object.entries(data.societies)) {
    const p = panel.societies[name];
    assert.deepEqual(s.years, p.years, `${name} years`);
    for (let k = 0; k < s.years.length; k++, n++) {
      const e = JUNO.evaluate(panel.nodes, p.C[k], p.K[k], p.S[k], p.A[k]);
      assert.equal(s.regime[k], e.regime, `${name} ${s.years[k]} regime`);
      assert.equal(s.basin[k], e.basin.label, `${name} ${s.years[k]} basin`);
      for (const key of CP.METRIC_KEYS) close(s[key][k], e.metrics[key], `${name} ${s.years[k]} ${key}`);
      for (let i = 0; i < panel.nodes.length; i++) close(s.V[k][i], e.metrics.V[i], `${name} ${s.years[k]} V[${i}]`);
    }
  }
  assert.equal(n, 5548);
});

test("Australia 2026 matches the plan's spot check", () => {
  const s = data.societies.Australia, k = CP.indexOf(s, 2026);
  assert.ok(k >= 0);
  assert.equal(s.regime[k], "Strained");
  assert.equal(s.basin[k], "Early strain");
  assert.equal(s.Vbar[k].toFixed(2), "8.90");
  assert.equal(s.lambda2[k].toFixed(3), "2.008");
});

test("the panel at a year lists only societies scored that year, and fills nothing", () => {
  for (const year of [1750, 1900, 1950, 2000, 2026]) {
    const P = CP.panelAtYear(data, year);
    const scored = Object.values(data.societies).filter((s) => s.years.includes(year)).map((s) => s.name).sort();
    assert.deepEqual(P.rows.map((r) => r.society).sort(), scored, `rows ${year}`);
    assert.equal(P.rows.length + P.missing.length, 48, `rows plus missing ${year}`);
    assert.equal(Object.values(P.counts).reduce((a, b) => a + b, 0), P.rows.length, `counts ${year}`);
    for (const r of P.rows) assert.equal(r.year, year);
  }
  const P26 = CP.panelAtYear(data, 2026);
  assert.equal(P26.rows.length, 27);
  assert.ok(P26.missing.includes("USA") && P26.missing.includes("China"));
});

test("regime history counts each year's scored societies", () => {
  const H = CP.regimeHistory(data);
  assert.equal(H.length, 2026 - 1750 + 1);
  assert.equal(H.reduce((a, h) => a + h.n, 0), 5548);
  for (const h of H) assert.equal(Object.values(h.counts).reduce((a, b) => a + b, 0), h.n);
});

test("regime changes and divergence come straight from the rows", () => {
  for (const s of Object.values(data.societies)) {
    const ev = CP.regimeChanges(s);
    let expected = 0;
    for (let k = 1; k < s.years.length; k++) if (s.regime[k] !== s.regime[k - 1]) expected++;
    assert.equal(ev.length, expected, s.name);
    for (const e of ev) {
      const k = CP.indexOf(s, e.year);
      assert.equal(s.regime[k], e.to);
      assert.equal(s.regime[k - 1], e.from);
      assert.equal(e.gap, s.years[k] - s.years[k - 1]);
    }
  }
  const a = data.societies.Australia, b = data.societies.Argentina;
  const d = CP.divergence(a, b, "Vbar");
  const shared = a.years.filter((y) => b.years.includes(y));
  assert.deepEqual(d.map((p) => p.year), shared);
  for (const p of d) close(p.value, a.Vbar[CP.indexOf(a, p.year)] - b.Vbar[CP.indexOf(b, p.year)], `gap ${p.year}`);
});

test("analogues are other societies' scored years, nearest first", () => {
  const scale = CP.analogueScale(data);
  const an = CP.analogues(data, "Australia", 2026, 5, scale);
  assert.equal(an.length, 5);
  for (let i = 1; i < an.length; i++) assert.ok(an[i].distance >= an[i - 1].distance);
  for (const p of an) {
    assert.notEqual(p.society, "Australia");
    const s = data.societies[p.society];
    assert.equal(s.regime[CP.indexOf(s, p.year)], p.regime);
  }
  assert.equal(new Set(an.map((p) => p.society)).size, an.length, "one year per society");
});

test("verdict and basin chips are wide enough for the longest label, so nothing jumps", () => {
  const css = read("compare-panel/styles.css");
  const longest = (list) => Math.max(...list.map((s) => s.length));
  const chW = (name) => {
    const m = css.match(new RegExp(`--${name}:\\s*calc\\((\\d+)ch`));
    assert.ok(m, `--${name} set in ch`);
    return Number(m[1]);
  };
  assert.ok(chW("verdict-w") >= longest(CP.REGIME_ORDER), "verdict width");
  assert.ok(chW("basin-w") >= longest(Object.values(JUNO.BASINS)), "basin width");
  assert.match(css, /\.verdict\s*\{[^}]*width:\s*var\(--verdict-w\)/);
  assert.match(css, /\.basin\s*\{[^}]*width:\s*var\(--basin-w\)/);
  assert.match(css, /\.ctl-year\s*\{[^}]*flex:\s*0 0 \d+px/);
  assert.match(css, /\.btn-play\s*\{[^}]*width:\s*\d+px/);
});

test("the page loads the shared kernel and panel, and keeps no copy or maths of its own", () => {
  const html = read("compare-panel/index.html");
  const scripts = [...html.matchAll(/<script[^>]*src="([^"]+)"/g)].map((m) => m[1]);
  assert.deepEqual(scripts, ["../core/juno-v12.js", "data.js", "app.js"]);
  assert.equal(CP.PANEL_URL, "../core/data/cams-panel-48.json");
  const own = fs.readdirSync(path.join(REPO, "compare-panel"), { recursive: true }).map(String);
  assert.ok(!own.some((f) => /\.(json|csv)$/i.test(f)), `no data files in compare-panel/: ${own.join(", ")}`);
  const app = read("compare-panel/app.js");
  assert.ok(!/Math\.pow\(2|Math\.exp\(|Math\.tanh\(/.test(app), "app.js has no bond, activation or kernel formula");
  assert.ok(!/https?:\/\/(?!www\.w3\.org\/2000\/svg)/.test(app), "app.js loads nothing from outside the site");
  assert.ok(!/<script[^>]*src="https?:/.test(html), "no outside chart library");
});

test("playback is labelled and offers the Instrument's speeds", () => {
  const html = read("compare-panel/index.html");
  assert.match(html, /id="playBtn"[^>]*aria-label="[^"]+"/);
  assert.match(html, /id="playText"[^>]*>Play</);
  const speeds = [...html.match(/<select id="playSpeed"[\s\S]*?<\/select>/)[0].matchAll(/value="([\d.]+)"/g)].map((m) => Number(m[1]));
  assert.deepEqual(speeds, [0.5, 1, 2, 4]);
});
