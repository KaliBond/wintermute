/* Narratives (narratives/) on the shared core.
   Checks that every verdict the story and the blind-file game state is the kernel's
   JUNO v1.2-Final reading of the shared panel, and that the page loads the shared
   kernel and panel rather than its own copies. */
import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";
import { JUNO, REPO, loadPanel } from "./helpers/common.mjs";

const require = createRequire(import.meta.url);
const N = require(path.join(REPO, "narratives/story.js"));
const panel = loadPanel();
const series = N.buildSeries(panel, JUNO);
const game = N.createGame(series, panel, JUNO);
const read = (rel) => fs.readFileSync(path.join(REPO, rel), "utf8");

test("series cover all 48 panel societies and every society-year", () => {
  assert.equal(Object.keys(series).length, 48);
  let n = 0;
  for (const [name, p] of Object.entries(panel.societies)) {
    assert.deepEqual(series[name].map((r) => r.year), p.years, name);
    n += p.years.length;
  }
  assert.equal(n, panel.meta.observations);
});

test("every row's regime, basin and metrics are the kernel's", () => {
  for (const [name, p] of Object.entries(panel.societies)) {
    series[name].forEach((r, k) => {
      const e = JUNO.evaluate(panel.nodes, p.C[k], p.K[k], p.S[k], p.A[k]);
      assert.equal(r.regime, e.regime, `${name} ${r.year}`);
      assert.equal(r.basin, e.basin.label, `${name} ${r.year}`);
      assert.equal(r.Vbar, e.metrics.Vbar);
      assert.equal(r.Vmin, e.metrics.Vmin);
      assert.equal(r.Bbar, e.metrics.Bbar);
      assert.equal(r.lambda2, e.metrics.lambda2);
      assert.equal(r.sk, e.basin.inputs.sk);
      panel.nodes.forEach((x, i) => assert.equal(r.n[x].V, e.metrics.V[i]));
    });
  }
});

test("Australia 2026 reads Strained with an Early strain basin", () => {
  const a = series.Australia, r = a[a.length - 1];
  assert.equal(r.year, 2026);
  assert.equal(r.regime, "Strained");
  assert.equal(r.basin, "Early strain");
});

test("story text states the core's verdicts for the window ends, with a fixed formalism name", () => {
  for (const name of ["Germany", "Australia", "USA", "Ukraine", "Syria"]) {
    const rows = series[name];
    for (const [ia, ib] of [[0, rows.length - 1], [Math.max(0, rows.length - 20), rows.length - 1], [2, 9]]) {
      for (const plot of ["auto", "rebirth", "tragedy", "quest", "monster", "voyage"]) {
        const g = N.build(name, rows, ia, ib, "plain", plot, 1);
        const txt = N.storyText(g);
        assert.ok(txt.includes(`JUNO v1.2-Final reads ${rows[ia].year} as ${rows[ia].regime}`), `${name} start`);
        assert.ok(txt.includes(`JUNO v1.2-Final reads ${rows[ib].year} as ${rows[ib].regime}`), `${name} end`);
        assert.ok(!/undefined|NaN|Infinity/.test(txt + JSON.stringify(g.ev) + JSON.stringify(g.refl)), `${name} ${plot} ${ia}-${ib}`);
        assert.ok(!txt.includes("threshold of 1.4"));
        const ev = Object.fromEntries(g.ev);
        assert.equal(ev["JUNO v1.2-Final verdict"], `${rows[ia].regime} (${rows[ia].year}) to ${rows[ib].regime} (${rows[ib].year})`);
      }
    }
  }
});

test("every regime the kernel can return has a plain explanation and a colour", () => {
  for (const r of JUNO.REGIMES) {
    assert.ok(N.REGIME_MEANS[r], r);
    assert.ok(N.REGIME_COLOUR[r], r);
  }
});

test("praetorian index is only read where Shield and Helm values are both positive", () => {
  for (const rows of Object.values(series)) for (const r of rows) {
    if (r.pr == null) continue;
    assert.ok(Number.isFinite(r.pr));
    assert.ok(r.n.Shield.V > 0 && r.n.Helm.V > 0);
  }
});

test("the blind-file pool is all 48 societies and its system columns are the kernel's", () => {
  assert.equal(game.names.length, 48);
  for (const arm of ["game", "real", "perm", "shuf"]) {
    for (const mode of ["line", "box"]) {
      const d = game.deal(mode, "easy", 48213, arm);
      assert.match(d.id, /^N-(LE|BX)-1-48213(-[012])?$/);
      assert.deepEqual(game.parseDealId(d.id), { mode, diff: "easy", seed: 48213, arm });
      d.boxes.forEach((b) => {
        assert.ok(game.names.includes(b.name));
        b.rows.forEach((r) => {
          const e = JUNO.evaluate(panel.nodes, panel.nodes.map((x) => r.n[x].C), panel.nodes.map((x) => r.n[x].K), panel.nodes.map((x) => r.n[x].S), panel.nodes.map((x) => r.n[x].A));
          assert.equal(r.regime, e.regime);
          assert.equal(r.Vbar, e.metrics.Vbar);
          assert.equal(r.lambda2, e.metrics.lambda2);
        });
      });
      const file = game.blindFile(d);
      assert.ok(file.includes(d.id));
      const data = file.slice(file.indexOf("## DATA"));
      d.boxes.forEach((b) => assert.ok(!data.includes(b.name), "society name in the data section"));
    }
  }
  assert.deepEqual(game.parseDealId("LE-1-48213"), { legacy: true });
});

test("the blind-file CSV rows carry the kernel's system values", () => {
  const d = game.deal("line", "easy", 777, "real");
  const csv = game.blindFile(d).match(/```csv\n([\s\S]*?)```/)[1].trim().split("\n");
  const head = csv[0].split(",");
  const b = d.boxes[0];
  csv.slice(1).forEach((line, i) => {
    const c = Object.fromEntries(line.split(",").map((v, j) => [head[j], +v]));
    const r = b.rows[i];
    assert.equal(c.year, r.year);
    assert.ok(Math.abs(c.Vbar - r.Vbar) <= 5e-4 + 1e-9);
    assert.ok(Math.abs(c.Bbar - r.Bbar) <= 5e-5 + 1e-9);
    assert.ok(Math.abs(c.lambda2 - r.lambda2) <= 5e-4 + 1e-9);
  });
});

test("scoring credits a correct guess and a period within 25 years", () => {
  const d = game.deal("line", "easy", 48213);
  const b = d.boxes[0];
  const ans = "```json\n" + JSON.stringify({ mode: "whats_my_line", top_guesses: [{ society: b.name.toLowerCase(), probability: 0.6 }], era_guess: `${b.y0 + 10}-${b.y1 - 10}` }) + "\n```";
  const r = game.score(d, ans);
  assert.equal(r.max, 5);
  assert.equal(r.pts, 5);
  const box = game.deal("box", "hard", 5);
  const a2 = { mode: "pick_a_box", assignments: {} };
  "ABCD".split("").forEach((l, i) => { a2.assignments[l] = { society: box.boxes[i].name, confidence: 0.5 }; });
  assert.equal(game.score(box, JSON.stringify(a2)).pts, 8);
  assert.equal(game.normName("Britain"), "UK");
  assert.equal(game.normName("türkiye"), "Turkey");
});

test("the page loads the shared kernel and panel and has no maths of its own", () => {
  const html = read("narratives/index.html");
  const iCore = html.indexOf('src="../core/juno-v12.js"'), iStory = html.indexOf('src="story.js"'), iApp = html.indexOf('src="app.js"');
  assert.ok(iCore > 0 && iCore < iStory && iStory < iApp, "script order");
  const app = read("narratives/app.js"), story = read("narratives/story.js");
  assert.ok(app.includes('"../core/data/cams-panel-48.json"'));
  for (const src of [html, app, story]) {
    assert.ok(!/jacobiEig|classifyV12|classifyV101|junoFG/.test(src), "own JUNO copy");
    assert.ok(!/const DATA\s*=/.test(src), "embedded data");
  }
});

test("year and verdict labels keep a fixed width so the sliders do not move", () => {
  const css = read("narratives/styles.css");
  /* every rule for the selector, joined, so a later rule's width counts */
  const rule = (sel) => [...css.matchAll(new RegExp("(?:^|[}\\s])\\" + sel + "\\{([^}]*)\\}", "g"))].map((m) => m[1]).join(";");
  assert.match(rule(".vchip"), /width:19ch/);
  assert.match(rule(".vchip"), /white-space:nowrap/);
  assert.match(rule(".yr"), /width:4ch/);
  const longest = Math.max(...JUNO.REGIMES.map((r) => r.length));
  assert.ok(longest <= 18, `longest regime label is ${longest} characters`);
});

test("node descriptions follow Table 1 of the Functional Continuity working paper", () => {
  const TABLE1 = {
    Helm: "collective direction", Shield: "protection and security", Lore: "interpretation and legitimacy",
    Stewards: "allocation of resources", Craft: "specialised production", Hands: "practical execution",
    Archive: "institutional memory", Flow: "circulation and exchange"
  };
  for (const [node, work] of Object.entries(TABLE1)) {
    assert.equal(N.ROLE[node].what, work, node);
  }
  const file = game.blindFile(game.deal("line", "easy", 1));
  for (const [node, work] of Object.entries(TABLE1)) assert.ok(file.includes(`${node} (${work})`), node);
  assert.ok(!/schooling|administration/.test(read("narratives/story.js")));
});
