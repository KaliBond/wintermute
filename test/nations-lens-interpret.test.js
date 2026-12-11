// Nations Lens interpreter, prompts, and capture. Run: node --test test/nations-lens-interpret.test.js
const test = require("node:test");
const assert = require("node:assert");
const fs = require("fs");
const path = require("path");
const NL = require("../nations-lens/interpret.js");
const P = require("../nations-lens/prompt.js");
const Cap = require("../nations-lens/capture.js");

const ROOT = path.join(__dirname, "..");
const NODES = NL.NODES;

function row(subject, year, end, node, C, K, A, S) {
  return { subject: subject, year: year, snapshot_end: end, node: node, C: C, K: K, A: A, S: S };
}

function panel(subject, start, count, scale, fill) {
  const rows = [];
  for (let i = 0; i < count; i += 1) {
    const year = start + i * scale;
    const end = year + scale - 1;
    NODES.forEach(function (node, n) {
      const scores = fill(i, node, n);
      rows.push(row(subject, year, end, node, scores[0], scores[1], scores[2], scores[3]));
    });
  }
  return rows;
}

const flat = function () { return [6, 6, 6, 4]; };

test("v0.2 changes only the NA sentence and the ledger sentence", function () {
  const a = fs.readFileSync(path.join(ROOT, "templates/Universal_CAMS_Scorer_v0.1.txt"), "utf8");
  const b = fs.readFileSync(path.join(ROOT, "templates/Universal_CAMS_Scorer_v0.2.txt"), "utf8");
  assert.ok(a.includes("Use NA where evidence is thin."));
  assert.ok(a.includes("separate justification ledger"));
  assert.ok(b.includes("NA is permitted only where no evidence can be found."));
  assert.ok(!b.includes("justification ledger"));
  assert.ok(b.includes("For every requested year"));
  assert.ok(b.includes("In a separate run record"));
  const drop = function (s) {
    return s
      .replace("Use NA where evidence is thin. Do not convert NA to zero, interpolate silently or infer a score from a desired narrative. Preserve uncertainty and contrary evidence in the separate justification ledger. ", "")
      .replace("NA is permitted only where no evidence can be found. Do not convert NA to zero, interpolate silently or infer a score from a desired narrative. ", "")
      .replace("In a separate justification ledger, provide each score identifier, year, node, public source identifiers, reasoning, uncertainty and source limitation. ", "");
  };
  assert.strictEqual(drop(a), drop(b));
});

test("placeholders are filled and the scorer sentences stay", function () {
  const template = fs.readFileSync(path.join(ROOT, "templates/Universal_CAMS_Scorer_v0.2.txt"), "utf8");
  const plan = P.planSnapshots({ startYear: 1900, count: 10, snapshotYears: 5, yearMin: 1900, yearMax: 2010, minSnapshots: 10 });
  assert.strictEqual(plan.ok, true);
  assert.strictEqual(plan.snapshots[0].label, "1900-1904");
  assert.strictEqual(plan.snapshots[9].label, "1945-1949");
  const built = P.buildPrompts({
    template: template,
    templateVersion: "0.2",
    plan: plan,
    sessions: ["RUN1"],
    batchSize: 10,
    subject: "Japan",
    subjectType: "Nation",
    identifier: "JP",
    question: "Score the subject on the eight functions for each listed snapshot. Do not write an interpretation.",
    protocolRef: "CAMS Scoring Protocol v2.1.",
    publicSources: "https://example.org/japan",
    gloss: ""
  });
  assert.strictEqual(built.ok, true);
  const text = built.prompts[0].text;
  assert.ok(text.includes("RUN1"));
  assert.ok(text.includes("SUBJECT: Japan"));
  assert.ok(text.includes("SUBJECT_TYPE: Nation"));
  assert.ok(text.includes("1 January 1900"));
  assert.ok(text.includes("31 December 1949"));
  assert.ok(text.includes("1900-1904"));
  assert.ok(text.includes("Five-year snapshots"));
  assert.ok(text.includes("For every requested year"));
  assert.ok(!text.includes("{SCALE_ROUTE}"));
  assert.ok(!/\u2014/.test(text.slice(text.indexOf("SCALE ROUTE"))));
});

test("an empty public source list is refused", function () {
  const plan = P.planSnapshots({ startYear: 1900, count: 10, snapshotYears: 1, yearMin: 1900, yearMax: 2010 });
  const built = P.buildPrompts({ template: "x", plan: plan, sessions: ["A"], publicSources: "  ", templateVersion: "0.2", subject: "Japan", subjectType: "Nation", question: "q", protocolRef: "p" });
  assert.strictEqual(built.ok, false);
  assert.strictEqual(built.errors[0].code, "sources_missing");
});

test("sets shorter than 10 are refused and the window caps the count", function () {
  const short = P.planSnapshots({ startYear: 2000, count: 9, snapshotYears: 1, yearMin: 1900, yearMax: 2010 });
  assert.strictEqual(short.ok, false);
  const late = P.planSnapshots({ startYear: 2005, count: 10, snapshotYears: 1, yearMin: 1900, yearMax: 2010 });
  assert.strictEqual(late.ok, false);
  assert.strictEqual(P.maxFit(1900, 5, 1900, 2010) >= 10, true);
  const CFG = require("../nations-lens/config.js");
  assert.strictEqual(CFG.nationYearMax, 2022);
  assert.strictEqual(CFG.orgYearMin, 1950);
  assert.strictEqual(CFG.orgYearMax, 2022);
  assert.ok(P.maxFit(CFG.nationYearMin, 1, CFG.nationYearMin, CFG.nationYearMax) >= 10);
  assert.ok(P.maxFit(CFG.nationYearMin, 5, CFG.nationYearMin, CFG.nationYearMax) >= 10);
  assert.ok(P.maxFit(CFG.orgYearMin, 1, CFG.orgYearMin, CFG.orgYearMax) >= 10);
  assert.ok(P.maxFit(CFG.orgYearMin, 5, CFG.orgYearMin, CFG.orgYearMax) >= 10);
  assert.ok(P.maxFit(1970, 5, CFG.orgYearMin, CFG.orgYearMax) >= 10);
  const edge = P.planSnapshots({ startYear: 2013, count: 10, snapshotYears: 1, yearMin: CFG.nationYearMin, yearMax: CFG.nationYearMax });
  assert.strictEqual(edge.ok, true);
  assert.strictEqual(edge.snapshots[9].snapshot_end, 2022);
  const past = P.planSnapshots({ startYear: 2014, count: 10, snapshotYears: 1, yearMin: CFG.nationYearMin, yearMax: CFG.nationYearMax });
  assert.strictEqual(past.ok, false);
});

test("long sets split into prompts of 10 and stitch without a gap", function () {
  const plan = P.planSnapshots({ startYear: 1900, count: 12, snapshotYears: 1, yearMin: 1900, yearMax: 2010 });
  const built = P.buildPrompts({
    template: fs.readFileSync(path.join(ROOT, "templates/Universal_CAMS_Scorer_v0.2.txt"), "utf8"),
    templateVersion: "0.2",
    plan: plan,
    sessions: ["AAAAAA", "BBBBBB"],
    batchSize: 10,
    subject: "Chile",
    subjectType: "Nation",
    question: "Score the subject on the eight functions for each listed snapshot. Do not write an interpretation.",
    protocolRef: "CAMS Scoring Protocol v2.1.",
    publicSources: "a book"
  });
  assert.strictEqual(built.prompts.length, 2);
  assert.ok(built.prompts[1].text.includes("1910"));
  assert.ok(!built.prompts[1].text.includes("1900,"));
  const groups = built.prompts.map(function (prompt) {
    return prompt.snapshots.flatMap(function (snap) {
      return NODES.map(function (node) {
        return { subject: "Chile", year: String(snap.year), snapshot_end: String(snap.snapshot_end), node: node, C: "6", K: "6", A: "6", S: "4" };
      });
    });
  });
  const stitched = P.stitchSnapshots(groups, plan);
  assert.strictEqual(stitched.ok, true, JSON.stringify(stitched.errors));
  groups[1][0].year = "1890";
  const broken = P.stitchSnapshots(groups, plan);
  assert.strictEqual(broken.ok, false);
});

test("a ledger is dropped and the run record names the model", function () {
  const csv = ["subject,snapshot_start,snapshot_end,node,Coherence,Capacity,Stress,Abstraction"];
  for (let y = 1900; y < 1910; y += 1) {
    NODES.forEach(function (node) { csv.push(["Chile", y, y, node, 6, 6, 6, 4].join(",")); });
  }
  const reply = [
    "```csv",
    csv.join("\n"),
    "```",
    "Justification ledger",
    "Helm 1900 reasoning: a long excuse that must not be stored",
    "Run record",
    "Exact model identifier: Example Model 1",
    "Template version: 0.2"
  ].join("\n");
  const parsed = P.parseReply(reply);
  assert.strictEqual(parsed.ok, true, JSON.stringify(parsed.errors));
  assert.strictEqual(parsed.model, "Example Model 1");
  assert.ok(parsed.runRecord.includes("Example Model 1"));
  assert.ok(!parsed.runRecord.includes("long excuse"));
  assert.ok(!JSON.stringify(parsed).includes("long excuse"));
});

test("bond operator matches the rank-1 form", function () {
  const bond = NL.pairBond(5, 5, 4, 5, 5, 4);
  assert.ok(Math.abs(bond - 0.5 * Math.pow(2, -0.8)) < 1e-12);
  assert.strictEqual(NL.pairBond(5, 5, 4, null, 5, 4), null);
});

test("published node value is not replaced, and a null vital is not filled", function () {
  const rows = panel("Testland", 1900, 10, 1, function () { return [1, 1, 1, 1]; });
  rows[0].C = null;
  const published = {};
  rows.forEach(function (r) { published[r.year + "|" + r.node] = 9; });
  const reading = NL.interpret(rows, NL.recordOptions(published, "record"));
  assert.strictEqual(reading.ok, true, JSON.stringify(reading.errors));
  assert.strictEqual(reading.snapshots[0].nodes[0].value, 9);
  assert.strictEqual(reading.snapshots[0].nodes[0].C, null);
  const computed = NL.interpret(panel("Testland", 1900, 10, 1, flat), {
    minSnapshots: 10, yearMin: 1900, yearMax: 1910, enforceWindow: true, valueMode: "computed"
  });
  assert.strictEqual(computed.snapshots[0].nodes[0].value, 6 + 6 - 4 + 0.5 * 6);
  const text = computed.series_narrative + computed.snapshots.map(function (s) { return s.narrative; }).join(" ");
  assert.ok(!/\bNA\b/.test(text));
  assert.ok(!/honest/i.test(text));
  assert.ok(!/validated/i.test(text));
  assert.ok(!/\u2014/.test(text));
});

test("a missing vital leaves the bond out and does not praise the hole", function () {
  const rows = panel("Testland", 1900, 10, 1, flat);
  rows.forEach(function (r) { if (r.node === "Flow") r.C = null; });
  const reading = NL.interpret(rows, { minSnapshots: 10, yearMin: 1900, yearMax: 1910, valueMode: "computed", integerScores: true });
  assert.strictEqual(reading.ok, true);
  const snap = reading.snapshots[3];
  assert.strictEqual(snap.nodes.find(function (n) { return n.node === "Flow"; }).value, null);
  assert.ok(snap.interplay.bonds.every(function (b) { return b.a !== "Flow" && b.b !== "Flow"; }));
  assert.ok(snap.narrative.includes("left out"));
  assert.ok(!/\d+ (scores|cells|vitals)/.test(snap.narrative));
  assert.strictEqual(JSON.parse(JSON.stringify(reading)).ok, true);
});

test("gaps and overlaps are refused for a visitor set", function () {
  const rows = panel("Testland", 1900, 10, 1, flat);
  rows.forEach(function (r) { if (r.year === 1904) r.year = 1905; });
  const gapped = NL.interpret(rows, { minSnapshots: 1, yearMin: 1900, yearMax: 1920 });
  assert.strictEqual(gapped.ok, false);
  assert.ok(gapped.errors.some(function (e) { return e.code === "gap" || e.code === "conflict" || e.code === "overlap"; }));
  const overlap = panel("Testland", 1900, 2, 5, flat);
  overlap.forEach(function (r) { if (r.year === 1905) { r.year = 1903; r.snapshot_end = 1907; } });
  const hit = NL.interpret(overlap, { minSnapshots: 1, yearMin: 1900, yearMax: 1920 });
  assert.strictEqual(hit.ok, false);
  assert.ok(hit.errors.some(function (e) { return e.code === "overlap" || e.code === "mixed_scale"; }));
});

test("five-year change is described per snapshot", function () {
  const rows = panel("Testland", 1900, 10, 5, function (i) { return [6, 6, 6, i < 5 ? 3 : 7]; });
  const reading = NL.interpret(rows, { minSnapshots: 10, yearMin: 1900, yearMax: 2010, snapshotScales: [1, 5] });
  assert.strictEqual(reading.ok, true, JSON.stringify(reading.errors));
  assert.strictEqual(reading.snapshot_years, 5);
  assert.ok(reading.series_narrative.includes("five-year snapshots"));
  assert.ok(reading.series_narrative.includes("not a yearly rate"));
  assert.ok(reading.snapshots[1].label === "1905-1909");
});

test("lead threshold is read from options", function () {
  const rows = panel("Testland", 1900, 12, 1, function (i, node) {
    if (node !== "Helm") return [6, 6, 6, 4];
    return [6, 6, 6, i === 5 ? 8 : 4];
  });
  const loose = NL.interpret(rows, { minSnapshots: 10, yearMin: 1900, yearMax: 1920, leadMin: 100, turnMean: 0.01 });
  assert.strictEqual(loose.ok, true);
  assert.ok(loose.snapshots.every(function (s) { return s.interplay.leaders.length === 0; }));
});

test("the nation list is every society in JUNO v3, sorted, with Russia included", function () {
  const text = fs.readFileSync(path.join(ROOT, "juno/v3/JUNO_Unified_Dataset_v3_2026-10-19.csv"), "utf8");
  const packed = NL.junoCsvToRows(text);
  const names = NL.sortedSubjects(packed.subjects);
  const fromFile = new Set();
  NL.parseCsv(text).slice(1).forEach(function (cells) {
    const society = String(cells[0] || "").trim();
    if (society) fromFile.add(society);
  });
  const expected = Array.from(fromFile).sort(function (a, b) { return a.localeCompare(b, "en"); });
  assert.deepStrictEqual(names, expected);
  assert.ok(names.includes("Russia"));
  assert.ok(names.length >= 42);
  const page = fs.readFileSync(path.join(ROOT, "nations-lens.js"), "utf8");
  assert.ok(page.includes("NL.sortedSubjects"));
  assert.ok(!/const NATIONS = \[/.test(page));
  const canada = NL.interpret(packed.subjects.Canada.rows, NL.recordOptions(packed.subjects.Canada.published, "JUNO v3"));
  assert.strictEqual(canada.ok, true);
  const span = canada.snapshots[canada.snapshots.length - 1].year - canada.snapshots[0].year + 1;
  assert.ok(canada.snapshots.length < span);
  assert.ok(canada.series_narrative.includes(String(canada.snapshots[0].year)));
  assert.ok(canada.series_narrative.includes(String(canada.snapshots[canada.snapshots.length - 1].year)));
});

test("a typed nation is sanitised, put in the prompt, and is not limited to the record", function () {
  assert.strictEqual(P.sanitiseSubject("  New   Atlantis \n{RUN_ID}<b> "), "New Atlantis RUN_IDb");
  assert.strictEqual(P.sanitiseSubject("   "), "");
  const template = fs.readFileSync(path.join(ROOT, "templates/Universal_CAMS_Scorer_v0.2.txt"), "utf8");
  const subject = P.sanitiseSubject("  Republic of Atlantis\n");
  const plan = P.planSnapshots({ startYear: 1900, count: 10, snapshotYears: 1, yearMin: 1900, yearMax: 2010 });
  const built = P.buildPrompts({
    template: template,
    templateVersion: "0.2",
    plan: plan,
    sessions: ["RUNX"],
    subject: subject,
    subjectType: "Nation",
    question: "Score the subject on the eight functions for each listed snapshot. Do not write an interpretation.",
    protocolRef: "CAMS Scoring Protocol v2.1.",
    publicSources: "a public history"
  });
  assert.strictEqual(built.ok, true);
  assert.ok(built.prompts[0].text.includes("SUBJECT: Republic of Atlantis"));
  assert.ok(!built.prompts[0].text.includes("SUBJECT: {SUBJECT}"));
  const page = fs.readFileSync(path.join(ROOT, "nations-lens.html"), "utf8");
  assert.ok(page.includes('id="score-nation"'));
  assert.ok(page.includes('list="juno-nations"'));
  assert.ok(!/id="score-nation"[\s\S]{0,80}<select/.test(page));
  assert.strictEqual((page.match(/class="diy-frame"/g) || []).length, 3);
  assert.ok(fs.readFileSync(path.join(ROOT, "style.css"), "utf8").includes(".diy-frame"));
  const diy = fs.readFileSync(path.join(ROOT, "diy.html"), "utf8");
  assert.ok(diy.includes("nations-lens.html#score"));
  assert.ok(diy.includes("nations-lens.html#org"));
  assert.ok(diy.includes("nations-lens.html#csv"));
});

test("JUNO v3 Russia 1917 is read from the file and not invented", function () {
  const text = fs.readFileSync(path.join(ROOT, "juno/v3/JUNO_Unified_Dataset_v3_2026-10-19.csv"), "utf8");
  const packed = NL.junoCsvToRows(text);
  const russia = packed.subjects.Russia;
  assert.ok(russia.rows.length > 80);
  const reading = NL.interpret(russia.rows, NL.recordOptions(russia.published, "JUNO v3"));
  assert.strictEqual(reading.ok, true, JSON.stringify(reading.errors.slice(0, 3)));
  const y1917 = reading.snapshots.find(function (s) { return s.year === 1917; });
  assert.ok(y1917);
  const shield = y1917.nodes.find(function (n) { return n.node === "Shield"; });
  assert.strictEqual(shield.S, 10);
  assert.strictEqual(shield.value, russia.published["1917|Shield"]);
  const fileLast = Math.max.apply(null, russia.rows.map(function (r) { return r.year; }));
  assert.strictEqual(reading.snapshots[reading.snapshots.length - 1].year, fileLast);
  assert.ok(fileLast > 2022);
  const story = y1917.narrative;
  assert.ok(!/revolution|bolshevik|validated/i.test(story));
  assert.ok(!/\bNA\b/.test(story));
});

test("capture sends only the request, and an empty endpoint does not call fetch", async function () {
  let calls = 0;
  const quiet = await Cap.captureRequest({
    route: "nation prompt",
    entity_name: "Japan",
    entity_type: "nation",
    snapshot_years: 1,
    start_year: 1900,
    snapshot_count: 10,
    span_end: 1909,
    scores: [1, 2, 3],
    csv: "secret",
    narrative: "secret story"
  }, { endpoint: "", fetch: function () { calls += 1; }, now: function () { return "2026-12-11T00:00:00.000Z"; } });
  assert.strictEqual(calls, 0);
  assert.strictEqual(quiet.sent, false);
  assert.deepStrictEqual(Object.keys(quiet.payload), Cap.FIELDS);
  assert.strictEqual(quiet.payload.scores, undefined);
  assert.strictEqual(quiet.payload.timestamp, "2026-12-11T00:00:00.000Z");

  let body = null;
  const sent = await Cap.captureRequest({
    route: "organisation prompt",
    entity_name: "Example Trust",
    entity_type: "NGO",
    country: "Australia",
    sector: "health",
    snapshot_years: 5,
    start_year: 1970,
    snapshot_count: 10,
    span_end: 2019
  }, {
    endpoint: "https://capture.example/requests",
    now: function () { return "2026-12-11T00:00:00.000Z"; },
    fetch: function (url, init) {
      body = { url: url, init: init };
      return Promise.resolve({ ok: true });
    }
  });
  assert.strictEqual(sent.sent, true);
  assert.strictEqual(body.init.credentials, "omit");
  const posted = JSON.parse(body.init.body);
  assert.strictEqual(posted.entity_type, "NGO");
  assert.strictEqual(posted.csv, undefined);
  assert.strictEqual(Object.keys(posted).length, Cap.FIELDS.length);
});
