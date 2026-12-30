/* The kernel reproduces the derived columns stored in juno/JUNO_Unified_Dataset.csv
   for every complete society-year, to the precision those columns were written at. */
import test from "node:test";
import assert from "node:assert/strict";
import { JUNO, readCsv } from "./helpers/common.mjs";

const NODES = ["Archive", "Craft", "Flow", "Hands", "Helm", "Lore", "Shield", "Stewards"];

test("kernel matches the unified panel's Calc columns", () => {
  const groups = new Map();
  for (const r of readCsv("juno/JUNO_Unified_Dataset.csv")) {
    const key = `${r.Society}|${r.Year}`;
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(r);
  }
  const worst = { V: 0, bond: 0, Bbar: 0, lambda2: 0, Vbar: 0, Vmin: 0 };
  for (const rows of groups.values()) {
    assert.equal(rows.length, 8);
    rows.sort((a, b) => NODES.indexOf(a.Node) - NODES.indexOf(b.Node));
    const col = (name) => rows.map((r) => Number(r[name]));
    const s = JUNO.system(col("Coherence"), col("Capacity"), col("Stress"), col("Abstraction"));
    const up = (k, v) => { worst[k] = Math.max(worst[k], Math.abs(v)); };
    rows.forEach((r, i) => {
      up("V", s.V[i] - Number(r.Node_Value_Calc));
      up("bond", s.nodeBond[i] - Number(r.Bond_Strength_Calc));
    });
    up("Bbar", s.Bbar - Number(rows[0].SBD_Calc));
    up("lambda2", s.lambda2 - Number(rows[0].Lambda2_Calc));
    up("Vbar", s.Vbar - Number(rows[0].V_Mean_Calc));
    up("Vmin", s.Vmin - Number(rows[0].V_Min_Calc));
  }
  assert.equal(groups.size, 5425);
  // Stored precision: node values exact, per-node bond 6 dp, SBD / λ2 / V̄ 4 dp.
  assert.ok(worst.V < 1e-9, `node value ${worst.V}`);
  assert.ok(worst.Vmin < 1e-9, `V_min ${worst.Vmin}`);
  assert.ok(worst.bond <= 5e-7 + 1e-12, `per-node bond ${worst.bond}`);
  assert.ok(worst.Bbar <= 5e-5 + 1e-12, `mean bond ${worst.Bbar}`);
  assert.ok(worst.lambda2 <= 5e-5 + 1e-12, `lambda2 ${worst.lambda2}`);
  assert.ok(worst.Vbar <= 5e-5 + 1e-12, `V̄ ${worst.Vbar}`);
});
