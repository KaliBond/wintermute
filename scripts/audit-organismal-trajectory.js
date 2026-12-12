/* Reproduce the descriptive checks in analysis/organismal_trajectory.md.
   Run with Node from any working directory. Output is JSON on stdout. */
"use strict";
const fs = require("node:fs");
const path = require("node:path");
const {NODES, SOCIETIES, readSeries, compare, trace} = require("../organismal-trajectory.js");

const eps = 1e-9;
const sign = x => Math.abs(x) < eps ? 0 : Math.sign(x);
const sum = a => a.reduce((t, x) => t + x, 0);

function audit(series, strict) {
  const {points, lowYears} = series;
  const allowed = p => !strict || !lowYears.includes(p.year);
  const valid = points.filter(allowed);
  const zeroYears = valid.filter(p => NODES.some(n => {
    const {C, K, S, A} = p.nodes[n];
    return [C, K, S, A].includes(0);
  }));
  const results = {observations: valid.length, explicitZeroYears: zeroYears.length, intervals: 0, annual: 0,
    oppositeSigns: valid.filter(p => sign(p.sigma) * sign(p.pooled) < 0).length,
    nodeSteps: 0, deeperDeficit: 0, masked: 0, fixedMargin: 0,
    unequalSignalsAtFixedMargin: 0, signComparisons: 0, tenVote: 0, lastSign: 0,
    labelMatches: 0, expectedRandomMatches: 0};
  for (let i = 1; i < points.length; i++) {
    const a = points[i - 1], b = points[i];
    if (!allowed(a) || !allowed(b)) continue; // never bridge an exclusion for sensitivity
    const step = compare(a, b);
    results.intervals++;
    results.masked += step.masked.length;
    const annual = step.years === 1;
    if (annual) results.annual++;
    const window = points.slice(Math.max(0, i - 10), i);
    const full = window.length === 10 && b.year - window[0].year === 10 && window.every(allowed);
    for (const n of NODES) {
      const x = a.nodes[n], y = b.nodes[n];
      results.nodeSteps++;
      if (x.margin < 0 && y.margin < x.margin - eps) results.deeperDeficit++;
      if (Math.abs(x.margin - y.margin) < eps) {
        results.fixedMargin++;
        if (Math.abs(x.sigma - y.sigma) > eps) results.unequalSignalsAtFixedMargin++;
      }
      // Each endpoint is held fixed. Under random rematching, all eight
      // earlier labels are equally likely for a given later label.
      if (annual) {
        results.labelMatches += Number(sign(x.sigma) === sign(y.sigma));
        results.expectedRandomMatches += NODES.filter(m =>
          sign(a.nodes[m].sigma) === sign(y.sigma)).length / NODES.length;
      }
      if (full) {
        const vote = Math.sign(sum(window.map(p => sign(p.nodes[n].sigma))));
        results.signComparisons++;
        results.tenVote += Number(vote === sign(y.sigma));
        results.lastSign += Number(sign(x.sigma) === sign(y.sigma));
      }
    }
  }
  return results;
}

const data = Object.fromEntries(Object.entries(SOCIETIES).map(([name, file]) =>
  [name, readSeries(fs.readFileSync(path.resolve(__dirname, "..", file), "utf8"))]));
function totals(strict) {
  const rows = Object.values(data).map(s => audit(s, strict));
  return Object.fromEntries(Object.keys(rows[0]).map(k => [k, sum(rows.map(r => r[k]))]));
}
function example(name, from, to) {
  const {points} = data[name];
  const index = year => points.findIndex(p => p.year === year);
  return trace(points, index(from), index(to));
}
console.log(JSON.stringify({
  all: totals(false), restrictToOneThroughTen: totals(true),
  bySociety: Object.fromEntries(Object.entries(data).map(([name, s]) => [name,
    {source: SOCIETIES[name], excluded: s.excluded, belowOne: s.lowYears.length, ...audit(s, false)}])),
  examples: [example("Australia", 1973, 1994), example("Germany", 1944, 1945)]
}, null, 2));
