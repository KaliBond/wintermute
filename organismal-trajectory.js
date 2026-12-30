/* The CAMS trajectory is a dated sequence of labelled states.
   No imputation, classifier, smoothing, external dependencies or DOM. */
(function (root, factory) {
  if (typeof module !== "undefined" && module.exports) {
    module.exports = factory(require("./nations-lens/interpret.js"));
  } else {
    root.CamsTrajectory = factory(root.NationsLens);
  }
})(globalThis, function (lens) {
  "use strict";

  const NODES = Object.freeze(lens.NODES.slice());
  const SOCIETIES = {
    Germany: "data/germany_cams5_ensemble_mean.csv",
    Argentina: "data/argentina_cams5_ensemble_1950_2026.csv",
    Australia: "data/nations/Australia_ENS.csv",
    Canada: "data/nations/Canada_ENS.csv",
    Chile: "data/nations/Chile_ENS.csv",
    China: "data/nations/China_ENS.csv",
    Colombia: "data/nations/Colombia_ENS.csv",
    France: "data/nations/France_ENS.csv",
    India: "data/nations/India_ENS.csv",
    Iran: "data/nations/Iran_ENS.csv",
    Japan: "data/nations/Japan_ENS.csv",
    Norway: "data/nations/Norway_ENS.csv",
    Poland: "data/nations/Poland_ENS.csv",
    Russia: "data/nations/Russia_ENS.csv",
    Sweden: "data/nations/Sweden_ENS.csv",
    USA: "data/nations/USA_ENS.csv",
    Brazil: "data/nations/Brazil_ENS.csv",
    Denmark: "data/nations/Denmark_ENS.csv",
    "Hong Kong": "data/nations/Hong_Kong_ENS.csv",
    Indonesia: "data/nations/Indonesia_ENS.csv",
    Iraq: "data/nations/Iraq_ENS.csv",
    Israel: "data/nations/Israel_ENS.csv",
    Italy: "data/nations/Italy_ENS.csv",
    Lebanon: "data/nations/Lebanon_ENS.csv",
    Netherlands: "data/nations/Netherlands_ENS.csv",
    Pakistan: "data/nations/Pakistan_ENS.csv",
    "Saudi Arabia": "data/nations/Saudi_Arabia_ENS.csv",
    Singapore: "data/nations/Singapore_ENS.csv",
    "South Africa": "data/nations/South_Africa_ENS.csv",
    Syria: "data/nations/Syria_ENS.csv",
    Thailand: "data/nations/Thailand_ENS.csv",
    Turkiye: "data/nations/Turkiye_ENS.csv",
    UAE: "data/nations/UAE_ENS.csv",
    UK: "data/nations/UK_ENS.csv",
    Ukraine: "data/nations/Ukraine_ENS.csv",
    Venezuela: "data/nations/Venezuela_ENS.csv",
  };

  // Only used to suppress binary floating-point noise in comparisons.
  const EPS = 1e-9;
  const mean = xs => xs.reduce((sum, x) => sum + x, 0) / xs.length;
  const rms = xs => Math.sqrt(mean(xs.map(x => x * x)));
  const keyed = fn => Object.fromEntries(NODES.map(n => [n, fn(n)]));

  function signal({A, C, K, S}) {
    return A * C * (K - S);
  }

  // The four descriptions are relative to contemporaries. Do not break ties
  // by row order or infer a margin of zero from a vanishing multiplier.
  function describe({integration, margin}, median) {
    if (margin === 0) return "Balanced margin";
    if (integration === 0) return "Zero multiplier";
    if (Math.abs(integration - median) < EPS) return "Median integration";
    if (integration > median) return margin > 0 ? "Vital" : "Brilliant but fragile";
    return margin > 0 ? "Nascent / dim" : "Decoupled & anxious";
  }

  function snapshot(year, scores) {
    if (!Number.isSafeInteger(year) || Object.keys(scores).length !== NODES.length ||
        !NODES.every(n => scores[n])) throw new Error("Expected a year and eight named functions");
    const nodes = keyed(n => {
      const {C, K, S, A} = scores[n];
      if (![C, K, S, A].every(x => Number.isFinite(x) && x >= 0 && x <= 10)) {
        throw new Error("Invalid primitive for " + n + " in " + year);
      }
      return {C, K, S, A, integration: A * C, margin: K - S,
        sigma: signal(scores[n]), value: lens.computeValue(C, K, A, S)};
    });
    const average = key => mean(NODES.map(n => nodes[n][key]));
    const g = NODES.map(n => nodes[n].integration).sort((a, b) => a - b);
    const median = (g[3] + g[4]) / 2;
    const bonds = [];
    const sums = keyed(() => 0);
    NODES.forEach((n, i) => {
      const a = nodes[n];
      a.description = describe(a, median);
      for (const m of NODES.slice(i + 1)) {
        const b = nodes[m];
        const weight = lens.pairBond(a.C, a.A, a.S, b.C, b.A, b.S);
        sums[n] += weight;
        sums[m] += weight;
        bonds.push({a: n, b: m, weight});
      }
      a.bond = sums[n] / (NODES.length - 1);
    });
    const sigma = average("sigma");
    const pooled = average("A") * average("C") * average("margin");
    return {year, nodes, bonds, median, sigma, pooled, residual: sigma - pooled,
      value: average("value"), bond: average("bond"),
      deficits: NODES.filter(n => nodes[n].margin < 0)};
  }

  // Read one society at a time. Derived columns in legacy CSVs use other
  // conventions, so only the four primitives enter the calculation.
  function readSeries(csv) {
    const [header, ...rows] = lens.parseCsv(csv);
    const keys = ["Society", "Year", "Node", "Coherence", "Capacity", "Stress", "Abstraction"];
    const matches = (header || []).map(s => s.trim());
    const columns = keys.map(k => {
      const i = matches.indexOf(k);
      if (i < 0 || matches.lastIndexOf(k) !== i) throw new Error("Expected one " + k + " column");
      return i;
    });
    const groups = new Map();
    let subject;
    for (const row of rows) {
      if (row.every(cell => !cell.trim())) continue;
      const [name, date, node, ...raw] = columns.map(i => (row[i] || "").trim());
      if (!name || (subject && name !== subject)) throw new Error("Expected one society per file");
      subject = name;
      const year = Number(date);
      if (!/^-?\d+(\.0+)?$/.test(date) || !Number.isSafeInteger(year)) throw new Error("Invalid year");
      if (!groups.has(year)) groups.set(year, {scores: {}, errors: []});
      const {scores, errors} = groups.get(year);
      if (!NODES.includes(node)) errors.push("unknown function");
      else if (scores[node]) errors.push("duplicate " + node);
      else if (raw.some(s => !/^\d+(\.\d+)?$/.test(s) || Number(s) > 10)) errors.push("invalid " + node);
      else {
        const [C, K, S, A] = raw.map(Number);
        scores[node] = {C, K, S, A};
      }
    }

    const points = [], excluded = [], lowYears = [];
    for (const year of [...groups.keys()].sort((a, b) => a - b)) {
      const {scores, errors} = groups.get(year);
      const missing = NODES.filter(n => !scores[n]);
      if (missing.length) errors.push("missing " + missing.join(", "));
      if (errors.length) {
        excluded.push({year, errors});
        continue;
      }
      // Some existing ensembles contain explicit zeros. Preserve and flag
      // them separately from empty/NA values, which invalidate a snapshot.
      if (NODES.some(n => Object.values(scores[n]).some(x => x < 1))) lowYears.push(year);
      points.push(snapshot(year, scores));
    }
    if (!points.length) throw new Error("No complete eight-function observations");
    return {subject, points, excluded, lowYears};
  }

  // Symmetric endpoint identity: Δ(GM) = midpoint(G) ΔM + midpoint(M) ΔG.
  function change(a, b) {
    const g = (a.integration + b.integration) / 2;
    const m = (a.margin + b.margin) / 2;
    const delta = b.sigma - a.sigma;
    // If margin worsens in deficit, declining integration can lift σ towards zero.
    const maskedDeficit = delta > EPS && b.margin < a.margin - EPS && b.margin < 0;
    return {delta, maskedDeficit, capacity: g * (b.K - a.K),
      stress: -g * (b.S - a.S), integration: m * (b.integration - a.integration)};
  }

  function compare(a, b) {
    const years = b.year - a.year;
    if (years < 0) throw new Error("Start must precede end");
    const nodes = keyed(n => change(a.nodes[n], b.nodes[n]));
    const deltas = NODES.map(n => nodes[n].delta);
    const level = mean(deltas);
    const distance = rms(deltas);
    const shape = rms(deltas.map(x => x - level));
    const bondDistance = rms(b.bonds.map((edge, i) => edge.weight - a.bonds[i].weight));
    return {from: a.year, to: b.year, years, nodes, level, shape, distance, bondDistance,
      rate: years ? distance / years : null,
      masked: NODES.filter(n => nodes[n].maskedDeficit),
      entered: b.deficits.filter(n => !a.deficits.includes(n)),
      left: a.deficits.filter(n => !b.deficits.includes(n))};
  }

  // Path length includes every observed move. Displacement uses only endpoints.
  function trace(points, start, end) {
    if (![start, end].every(i => Number.isInteger(i) && i >= 0 && i < points.length)) {
      throw new Error("Select two available observations");
    }
    const span = compare(points[start], points[end]);
    let length = 0, fastest = null, furthest = null, maskedSteps = 0;
    for (let i = start + 1; i <= end; i++) {
      const step = compare(points[i - 1], points[i]);
      length += step.distance;
      maskedSteps += step.masked.length;
      const d = rms(NODES.map(n => points[i].nodes[n].sigma - points[start].nodes[n].sigma));
      if (d > 0 && (!furthest || d > furthest.distance)) furthest = {year: points[i].year, distance: d};
      if (step.rate > 0 && (!fastest || step.rate > fastest.rate)) fastest = step;
    }
    return {...span, length, fastest, furthest, maskedSteps};
  }

  return {NODES, SOCIETIES, readSeries, signal, snapshot, compare, trace};
});
