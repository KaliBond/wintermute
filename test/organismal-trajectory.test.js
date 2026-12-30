// From the repository root: node --test test/*.test.js
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const {NODES, SOCIETIES, snapshot, signal, readSeries, compare, trace} = require("../organismal-trajectory.js");

const near = (x, y, tol = 1e-9) => assert.ok(Math.abs(x - y) < tol, x + " differs from " + y);
const base = {A: 5, C: 5, K: 6, S: 4};
const scores = (f = () => ({})) => Object.fromEntries(NODES.map((n, i) => [n, {...base, ...f(n, i)}]));
const series = name => readSeries(fs.readFileSync(path.join(__dirname, "..", SOCIETIES[name]), "utf8"));
const header = "\uFEFFSociety,Year,Node,Coherence,Capacity,Stress,Abstraction,Node Value,Bond Strength";
const block = year => NODES.map(n => `"Test, A",${year},${n},5,6.25,4,5,999,999`);

test("label-based CSV alignment, decimals, explicit zero, bad groups and irregular dates", () => {
  const blank = block(2001), zero = block(2005), high = block(2004);
  blank[0] = blank[0].replace(",6.25,", ",,");
  zero[1] = zero[1].replace(",6.25,", ",0,");
  high[2] = high[2].replace(",6.25,", ",11,");
  const input = [header, ...zero, ...block(2003).slice(1), ...block(2002), block(2002)[0],
    ...block(2000).reverse(), ...blank, ...high].join("\r\n");
  const s = readSeries(input);
  assert.equal(s.subject, "Test, A");
  assert.deepEqual(s.excluded.map(x => x.year), [2001, 2002, 2003, 2004]);
  assert.deepEqual(s.points.map(p => p.year), [2000, 2005]);
  assert.deepEqual(s.lowYears, [2005]);
  const p = s.points[0].nodes.Helm;
  near(p.sigma, 56.25);
  near(p.value, 9.75);
  near(p.bond, 0.5 * 2 ** -0.8);
  const span = trace(s.points, 0, 1);
  near(span.rate, span.distance / 5);
  assert.deepEqual(span.entered, ["Shield"]);
  assert.throws(() => readSeries(input.replace("Test, A", "Another")), /one society/);
  assert.throws(() => readSeries(input.replace("Stress", "X")), /Stress/);
  assert.throws(() => readSeries([header, ...blank].join("\n")), /No complete/);
});

test("zero, small and negative margins remain distinct from a zero multiplier", () => {
  const p = snapshot(1, scores((n, i) => [{K: 4}, {K: 3.98}, {K: 2, C: 0}][i]));
  assert.equal(p.nodes.Helm.description, "Balanced margin");
  near(p.nodes.Shield.sigma, -0.5);
  near(p.nodes.Lore.sigma, 0);
  assert.equal(p.nodes.Lore.description, "Zero multiplier");
  assert.deepEqual(p.deficits, ["Shield", "Lore"]);
  assert.equal(p.nodes.Craft.description, "Median integration");
});

test("pooling can reverse a sign and loses all three covariances and a third moment", () => {
  const child = scores((n, i) => i === 7 ? {A: 10, C: 10, K: 1, S: 5} : {A: 1, C: 2, K: 5});
  const p = snapshot(1, child);
  assert.ok(p.sigma < 0 && p.pooled > 0);
  const mean = f => NODES.reduce((sum, n) => sum + f(p.nodes[n]), 0) / 8;
  const A = mean(x => x.A), C = mean(x => x.C), M = mean(x => x.margin);
  const residual = A * mean(x => (x.C-C)*(x.margin-M)) + C * mean(x => (x.A-A)*(x.margin-M)) +
    M * mean(x => (x.A-A)*(x.C-C)) + mean(x => (x.A-A)*(x.C-C)*(x.margin-M));
  near(p.residual, residual);
  near(p.pooled, signal({A, C, K: mean(x => x.K), S: mean(x => x.S)}));
});

test("a common permutation preserves movement and permutes all scores and bonds", () => {
  const a = scores((n, i) => ({K: i+1, A: 10-i})), b = scores((n, i) => ({S: i+2, C: i+1}));
  const permute = x => scores((n, i) => x[NODES[7-i]]);
  const p = snapshot(1, a), q = snapshot(2, b);
  const r = snapshot(1, permute(a)), s = snapshot(2, permute(b));
  for (const k of ["level", "shape", "distance", "bondDistance"]) near(compare(p, q)[k], compare(r, s)[k]);
  NODES.forEach((n, i) => near(p.nodes[n].sigma, r.nodes[NODES[7-i]].sigma));
  assert.equal(r.bonds.length, 28);
  const flip = n => NODES[7 - NODES.indexOf(n)];
  for (const edge of r.bonds) {
    const other = p.bonds.find(e => e.a === flip(edge.b) && e.b === flip(edge.a));
    near(edge.weight, other.weight);
  }
  near(p.sigma, r.sigma);
  assert.ok(compare(p, snapshot(2, permute(a))).distance > 0);
});

test("common motion, redistribution, return and a static sample", () => {
  const a = snapshot(1, scores()), b = snapshot(2, scores(() => ({K: 7})));
  const c = snapshot(3, scores((n, i) => ({K: i % 2 ? 5 : 7}))), d = snapshot(8, scores());
  near(compare(a, b).level, 25);
  near(compare(a, b).shape, 0);
  near(compare(a, c).level, 0);
  near(compare(a, c).shape, 25);
  const span = trace([a, c, d], 0, 2);
  near(span.length, 50);
  near(span.distance, 0);
  assert.equal(span.furthest.year, 3);
  assert.equal(span.fastest.to, 3);
  assert.equal(trace([a], 0, 0).rate, null);
  assert.equal(trace([a, d], 0, 1).fastest, null);
  assert.throws(() => compare(b, a), /precede/);
});

test("a shrinking multiplier can conceal further loss of margin", () => {
  const a = snapshot(1, scores(() => ({K: 2})));
  const b = snapshot(2, scores(() => ({K: 1, S: 5, A: 1})));
  const c = compare(a, b);
  assert.deepEqual(c.masked, NODES);
  const x = c.nodes.Lore;
  near(x.delta, 30);
  near(x.capacity, -15);
  near(x.stress, -15);
  near(x.integration, 60);
  assert.equal(c.bondDistance > 0, true);
});

test("the two worked examples retain their dates and node identities", () => {
  const get = (name, first, last) => {
    const {points} = series(name);
    return trace(points, points.findIndex(p => p.year === first), points.findIndex(p => p.year === last));
  };
  const au = get("Australia", 1973, 1994);
  near(au.level, 0.675);
  near(au.nodes.Flow.delta, 156.08);
  near(au.nodes.Lore.delta, -132.48);
  assert.equal(au.furthest.year, 1984);
  const de = get("Germany", 1944, 1945);
  near(de.nodes.Flow.delta, 137.712);
  assert.equal(de.masked.length, 7);
  assert.deepEqual(de.entered, ["Craft"]);
});

test("every offered series satisfies node, geometry, bond and attribution identities", () => {
  for (const name of Object.keys(SOCIETIES)) {
    const {points} = series(name);
    assert.ok(points.length);
    for (const [i, p] of points.entries()) {
      near(p.bond, p.bonds.reduce((sum, e) => sum + e.weight, 0) / 28);
      assert.equal(p.bonds.length, 28);
      for (const e of p.bonds) assert.ok(e.a !== e.b && e.weight >= 0 && e.weight <= 1);
      if (!i) continue;
      const step = compare(points[i-1], p);
      assert.ok(step.years > 0);
      near(step.distance, Math.hypot(step.shape, step.level));
      for (const x of Object.values(step.nodes)) near(x.delta, x.capacity + x.stress + x.integration);
    }
  }
});
