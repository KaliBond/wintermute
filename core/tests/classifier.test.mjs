/* The classifier reproduces every v1.2-Final label in juno/juno_v12_final_panel.csv,
   the 3,002 society-year blind corpus the formalism was finalised on. */
import test from "node:test";
import assert from "node:assert/strict";
import { JUNO, readCsv } from "./helpers/common.mjs";

test("all 3,002 blind-corpus labels reproduce", () => {
  const rows = readCsv("juno/juno_v12_final_panel.csv");
  assert.equal(rows.length, 3002);
  const misses = rows.filter((r) => JUNO.classifyRegime({
    Vbar: Number(r.Vbar), Vmin: Number(r.Vmin), smin: Number(r.smin), Bbar: Number(r.Bbar),
  }) !== r.r12);
  assert.deepEqual(misses, []);
});
