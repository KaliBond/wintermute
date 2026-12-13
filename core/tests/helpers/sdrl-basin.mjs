// Lifts the Reference Library's own basin code out of sdrl/app.js so tests can
// compare the shared core against it without a browser.
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";

function slice(src, start, end) {
  const a = src.indexOf(start);
  const b = src.indexOf(end, a + start.length);
  if (a < 0 || b < 0) throw new Error(`Could not find ${start} in sdrl/app.js`);
  return src.slice(a, b);
}

export function loadSdrlBasin(repo, nodes) {
  const src = fs.readFileSync(path.join(repo, "sdrl/app.js"), "utf8");
  const code = [
    "const NODES = __nodes; const NN = NODES.length;",
    slice(src, "const canon = (() => {", "/* ---------------- state"),
    "let __soc = null; const soc = () => __soc;",
    "const avg = a => a.reduce((x, y) => x + y, 0) / (a.length || 1);",
    slice(src, "function basinInputs(k) {", "function threatLevel(d) {"),
    "globalThis.__basinAt = (series, k) => { __soc = series; return classifyBasin(basinInputs(k)); };",
  ].join("\n");
  const ctx = { Math, Array, Float64Array, Object, Number, __nodes: nodes };
  vm.createContext(ctx);
  vm.runInContext(code, ctx);
  return ctx.__basinAt;
}
