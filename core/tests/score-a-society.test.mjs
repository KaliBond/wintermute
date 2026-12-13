/* Score a Society (score-a-society/) on the shared core.
   Checks that the page reads scores with the shared kernel and panel, that its
   numbers equal the core's (and the Reference Library's) for every society-year,
   that it never fills a missing year, and that its online route still calls the
   same scoring service as the CAMS Scorer. */
import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";
import { JUNO, REPO, loadPanel } from "./helpers/common.mjs";
import { runSdrl } from "./helpers/sdrl-harness.mjs";

const require = createRequire(import.meta.url);
const R = require(path.join(REPO, "score-a-society/reader.js"));
const ScoreOne = require(path.join(REPO, "score-one.js"));
const panel = loadPanel();
const read = (p) => fs.readFileSync(path.join(REPO, p), "utf8");

const HEADER = "Entity,Year,Node,Coherence,Capacity,Stress,Abstraction";
/* A long-format CSV for some panel society-years, rows in the rubric's node order. */
function panelCsv(pairs, order = R.RUBRIC_NODES) {
  const lines = [HEADER];
  for (const [name, year] of pairs) {
    const s = panel.societies[name], k = s.years.indexOf(year);
    for (const n of order) {
      const i = panel.nodes.indexOf(n);
      lines.push([name.includes(",") ? `"${name}"` : name, year, n, s.C[k][i], s.K[k][i], s.S[k][i], s.A[k][i]].join(","));
    }
  }
  return lines.join("\n") + "\n";
}
const allPairs = Object.entries(panel.societies).flatMap(([name, s]) => s.years.map((y) => [name, y]));
const kernelAt = (name, year) => {
  const s = panel.societies[name], k = s.years.indexOf(year);
  return JUNO.evaluate(panel.nodes, s.C[k], s.K[k], s.S[k], s.A[k]);
};

test("the page loads the shared kernel, the shared panel and its own reader, from the site root", () => {
  const html = read("score-a-society/index.html");
  assert.match(html, /<base href="\/">/);
  const scripts = [...html.matchAll(/<script src="([^"]+)"/g)].map((m) => m[1]);
  assert.deepEqual(scripts.slice(0, 3), ["core/juno-v12.js", "score-a-society/reader.js", "score-a-society/app.js"]);
  assert.ok(scripts.includes("site-chrome.js"), "the shared site menu is loaded");
  assert.match(html, /<nav class="navbar" id="site-nav">/);
  const app = read("score-a-society/app.js");
  assert.match(app, /PANEL_URL = "core\/data\/cams-panel-48\.json"/);
  for (const f of ["score-a-society/app.js", "score-a-society/reader.js"]) {
    const src = read(f);
    // No bond, viability or classifier maths of its own: all of it is the kernel's.
    assert.doesNotMatch(src, /Math\.pow\(2|2 \*\* |\*\* *-|0\.6 \* |Math\.sqrt\(/, `${f} carries no formula of its own`);
    assert.doesNotMatch(src, /"Local Node Failure"|"Stable Adaptive"/, `${f} has no regime thresholds of its own`);
  }
  assert.equal(fs.existsSync(path.join(REPO, "score-a-society/juno-v12.js")), false, "no copy of the kernel");
});

test("the online route calls the same scoring service, with the same site token, as the CAMS Scorer", () => {
  const grab = (src, key) => (new RegExp(`var ${key} = "([^"]+)"`).exec(src) || [])[1];
  const scorer = read("cams-scorer.js"), app = read("score-a-society/app.js");
  for (const key of ["API_ENDPOINT", "API_TOKEN"]) {
    assert.ok(grab(scorer, key), `cams-scorer.js has ${key}`);
    assert.equal(grab(app, key), grab(scorer, key), key);
  }
  assert.match(app, /include_passes: false/);
  assert.match(app, /data\.mean_csv/);
});

test("every one of the panel's 5,548 society-years reads exactly as the kernel reads it", () => {
  const parsed = R.parseScores(panelCsv(allPairs));
  assert.deepEqual(parsed.problems, []);
  const out = R.readAll(JUNO, panel, parsed);
  assert.equal(out.length, 48);
  let n = 0;
  for (const e of out) {
    assert.equal(e.panelSociety, e.name, `${e.name} is matched to itself in the panel`);
    for (const y of e.years) {
      const k = kernelAt(e.name, y.year), r = y.reading, where = `${e.name} ${y.year}`;
      assert.ok(r, `${where} was read`);
      assert.equal(r.regime, k.regime, `${where} regime`);
      assert.equal(r.basin, k.basin.label, `${where} basin`);
      assert.equal(r.formalism, "JUNO v1.2-Final");
      for (const key of ["Vbar", "Vmin", "Vstd", "smin", "Bbar", "lambda2"]) assert.equal(r[key], k.metrics[key], `${where} ${key}`);
      r.nodes.forEach((d, i) => {
        assert.equal(d.node, panel.nodes[i]);
        assert.equal(d.V, k.metrics.V[i], `${where} ${d.node} V`);
        assert.equal(d.bond, k.metrics.nodeBond[i], `${where} ${d.node} bond`);
      });
      assert.equal(y.panel.regime, r.regime, `${where} panel comparison`);
      n++;
    }
  }
  assert.equal(n, 5548);
});

test("its V̄, V_min, B̄ and λ₂ equal the Reference Library's for every society-year", async () => {
  const lib = await runSdrl(REPO);
  const out = R.readAll(JUNO, panel, R.parseScores(panelCsv(allPairs)));
  for (const e of out) {
    const s = lib.data.societies[e.name];
    e.years.forEach((y, k) => {
      assert.equal(s.years[k], y.year);
      const where = `${e.name} ${y.year}`;
      assert.ok(Math.abs(y.reading.Vbar - s.V[k]) < 1e-9, `${where} V̄`);
      assert.ok(Math.abs(y.reading.Vmin - s.N[k]) < 1e-9, `${where} V_min`);
      assert.ok(Math.abs(y.reading.Bbar - s.B[k]) < 1e-9, `${where} B̄`);
      assert.ok(Math.abs(y.reading.lambda2 - s.L[k]) < 1e-9, `${where} λ₂`);
    });
  }
});

test("spot check: Australia 2026 reads Strained, Early strain, V̄ 8.90, λ₂ 2.008", () => {
  const [e] = R.readAll(JUNO, panel, R.parseScores(panelCsv([["Australia", 2026]])));
  const r = e.years[0].reading;
  assert.equal(r.regime, "Strained");
  assert.equal(r.basin, "Early strain");
  assert.equal(r.Vbar.toFixed(2), "8.90");
  assert.equal(r.lambda2.toFixed(3), "2.008");
});

test("rows are matched by node name, so their order does not change the reading", () => {
  const shuffled = ["Flow", "Archive", "Hands", "Craft", "Stewards", "Lore", "Shield", "Helm"];
  const a = R.readAll(JUNO, panel, R.parseScores(panelCsv([["Germany", 2026], ["USA", 2025]])));
  const b = R.readAll(JUNO, panel, R.parseScores(panelCsv([["Germany", 2026], ["USA", 2025]], shuffled)));
  assert.deepEqual(b, a);
});

test("a year with any score missing is listed but not read, and never filled from its neighbours", () => {
  const csv = panelCsv([["Australia", 2024], ["Australia", 2026]]).replace(/^Australia,2024,Helm,[^,]+,/m, "Australia,2024,Helm,NA,");
  const extra = "Australia,2025,Helm,6,6,5,6\n"; // one node only
  const parsed = R.parseScores(csv + extra);
  const [e] = R.readAll(JUNO, panel, parsed);
  assert.deepEqual(e.years.map((y) => y.year), [2024, 2025, 2026]);
  assert.equal(e.years[0].reading, null);
  assert.deepEqual(e.years[0].missing, ["Helm C"]);
  assert.equal(e.years[1].reading, null);
  assert.equal(e.years[0].missingCount, 1);
  assert.equal(e.years[1].missing.length, 7);
  assert.equal(e.years[1].missingCount, 28);
  assert.ok(e.years[2].reading);
  const csvOut = R.readingCsv([e], panel).trim().split("\n");
  assert.equal(csvOut[0], R.READING_HEADER.join(","));
  assert.equal(csvOut.length, 4);
  assert.match(csvOut[1], /not read: 1 of 32 scores missing/);
  assert.match(csvOut[3], /^Australia,2026,Strained,Early strain,8\.900,/);
});

test("scores outside 0 to 10 and unknown or repeated nodes are reported, not read", () => {
  const csv = HEADER + "\nX,2000,Helm,11,5,5,5\nX,2000,Helm,5,5,5,5\nX,2000,Senate,5,5,5,5\n" +
    R.RUBRIC_NODES.slice(1).map((n) => `X,2000,${n},5,5,5,5`).join("\n");
  const parsed = R.parseScores(csv);
  assert.ok(parsed.problems.some((p) => /Helm Coherence|Helm C is "11"/.test(p)));
  assert.ok(parsed.problems.some((p) => /Helm appears twice/.test(p)));
  assert.ok(parsed.problems.some((p) => /unknown node "Senate"/.test(p)));
  const [e] = R.readAll(JUNO, panel, parsed);
  assert.equal(e.years[0].reading, null);
  assert.equal(e.panelSociety, null);
});

test("Score One's long and wide CSVs read the same as the panel, and its V and bond match the kernel", () => {
  const s = panel.societies.France, k = s.years.indexOf(2020);
  const rows = R.RUBRIC_NODES.map((n) => {
    const i = panel.nodes.indexOf(n);
    return { Node: n, C: s.C[k][i], K: s.K[k][i], S: s.S[k][i], A: s.A[k][i] };
  });
  const req = { society: "France", year: "2020", session: "ABC234" };
  const kern = kernelAt("France", 2020);
  for (const text of [ScoreOne.longCsv(rows, req), ScoreOne.wideCsv(rows, req, "test", "2026-12-13")]) {
    const [e] = R.readAll(JUNO, panel, R.parseScores(text));
    assert.equal(e.years[0].reading.regime, kern.regime);
    assert.equal(e.years[0].reading.Vbar, kern.metrics.Vbar);
  }
  const nv = ScoreOne.nodeValues(rows);
  panel.nodes.forEach((n, i) => {
    assert.ok(Math.abs(nv.V[n] - kern.metrics.V[i]) < 1e-12, `${n} V`);
    assert.ok(Math.abs(nv.BS[n] - kern.metrics.nodeBond[i]) < 1e-12, `${n} bond`);
  });
});

test("a whole model reply with a csv block can be pasted", () => {
  const reply = "Here are the scores.\n\n```csv\n" + panelCsv([["Japan", 1900]]).replace(/^Entity/, "Society") + "```\n\nSESSION ABC234\n";
  const [e] = R.readAll(JUNO, panel, R.parseScores(reply));
  assert.equal(e.years[0].reading.regime, kernelAt("Japan", 1900).regime);
});

test("country names visitors type are matched to the panel's names", () => {
  for (const [typed, soc] of [["United States", "USA"], ["usa", "USA"], ["United Kingdom", "UK"], ["Türkiye", "Turkey"],
    ["DR Congo", "Democratic Republic of the Congo"], ["New Zealand", "New Zealand"], ["Hong Kong", "Hong Kong"]]) {
    assert.equal(R.matchPanelSociety(panel, typed), soc, typed);
  }
  for (const n of Object.keys(R.ALIASES)) assert.ok(panel.societies[n], `alias target ${n} is a panel society`);
  assert.equal(R.matchPanelSociety(panel, "Tesla"), null);
  assert.equal(R.matchPanelSociety(panel, "Detroit"), null);
});

test("the verdict and basin labels have a fixed width wide enough for the longest label", () => {
  const css = read("score-a-society/styles.css");
  const rule = (sel) => {
    const m = new RegExp(`(^|\\n)${sel.replace(".", "\\.")} \\{([^}]*)\\}`).exec(css);
    assert.ok(m, `${sel} rule`);
    return m[2];
  };
  const width = (sel) => +(/width: (\d+)ch/.exec(rule(sel)) || [])[1];
  const longest = (labels) => Math.max(...labels.map((l) => l.length));
  assert.ok(width(".verdict") >= longest([...JUNO.REGIMES, "Not read"]), "verdict chip fits every regime label");
  assert.ok(width(".basin") >= longest(Object.values(JUNO.BASINS)), "basin chip fits every basin label");
  const shared = /\.verdict, \.basin \{([^}]*)\}/.exec(css)[1];
  assert.match(shared, /white-space: nowrap/);
  assert.match(shared, /monospace/);
  assert.match(shared, /display: inline-block/);
  assert.match(css, /\.sas-year \{[^}]*grid-template-columns: 6ch minmax\(160px, 1fr\) 7ch/);
  assert.match(css, /\.sas-year-out \{[^}]*width: 7ch/);
});

test("all three routes name one rubric, CAMS RAW SCORER v1.2-OPT, and Score One quotes it from the rubric file", () => {
  const page = read("score-a-society/index.html");
  const rubrics = [...page.matchAll(/class="sas-rubric">([^<]*)</g)].map((m) => m[1]);
  assert.equal(rubrics.length, 3, "one rubric line per route");
  for (const r of rubrics) assert.doesNotMatch(r, /v2\.1/, r);
  assert.match(page, /<a href="CAMS_RAW_SCORER_V1_2_OPT\.md">CAMS RAW SCORER v1\.2-OPT<\/a>/);
  assert.match(read("cams-scorer.html"), /CAMS RAW SCORER v1\.2-OPT/);
  assert.match(read("cams-diy-kit.html"), /Rubric: CAMS RAW SCORER v1\.2-OPT/);
  const md = read("CAMS_RAW_SCORER_V1_2_OPT.md").replace(/\r\n/g, "\n");
  const block = /\n```text\n([\s\S]*?)\n```\n/.exec(md)[1];
  assert.equal(ScoreOne.PROTOCOL, block + "\n");
  assert.equal(ScoreOne.RUBRIC_VERSION, "CAMS RAW SCORER v1.2-OPT");
  const explore = read("explore.html");
  assert.doesNotMatch(explore, /CAMS_SCORING_PROTOCOL_V2_1\.md/, "Explore links the shared rubric, not Protocol v2.1");
  assert.match(explore, /blob\/main\/CAMS_RAW_SCORER_V1_2_OPT\.md/);
});

test("a Score One reply with NA is kept as NA by both Score One and the reader, never filled", () => {
  const s = panel.societies.France, k = s.years.indexOf(2020);
  const rows = R.RUBRIC_NODES.map((n) => {
    const i = panel.nodes.indexOf(n);
    return { Node: n, C: s.C[k][i], K: s.K[k][i], S: s.S[k][i], A: s.A[k][i] };
  });
  rows[2].S = null;
  const req = { society: "France", year: "2020", session: "ABC234" };
  const nv = ScoreOne.nodeValues(rows);
  assert.equal(nv.V.Lore, null);
  assert.equal(nv.BS.Helm, null);
  for (const text of [ScoreOne.longCsv(rows, req), ScoreOne.wideCsv(rows, req, "test", "2026-12-14")]) {
    const [e] = R.readAll(JUNO, panel, R.parseScores(text));
    assert.equal(e.years[0].reading, null);
    assert.equal(e.years[0].missingCount, 1);
  }
});
