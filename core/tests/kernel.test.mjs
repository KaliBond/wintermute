/* Unit checks of the JUNO v1.2-Final operators against hand-worked values. */
import test from "node:test";
import assert from "node:assert/strict";
import { JUNO } from "./helpers/common.mjs";

const NODES = ["Archive", "Craft", "Flow", "Hands", "Helm", "Lore", "Shield", "Stewards"];
const close = (a, b, tol = 1e-12) => assert.ok(Math.abs(a - b) <= tol, `${a} is not within ${tol} of ${b}`);

test("node operators follow the formalism", () => {
  close(JUNO.nodeValue(5, 5, 4, 5), 8.5);
  close(JUNO.activation(5, 5, 4, 5), 0.25);          // (25/100) * +1 * max(1, 0.1)
  close(JUNO.activation(6, 3, 7, 5), -1.2);          // (30/100) * -1 * 4
  close(JUNO.activation(6, 5.05, 5, 5), 0.03);       // clip: max(0.05, 0.1) = 0.1
  close(JUNO.activation(6, 5, 5.05, 5), -0.03);      // the clip keeps the sign
  close(JUNO.quality(5, 5), 0.5);
});

test("bond matrix has a zero diagonal, is symmetric and rank-1", () => {
  const C = [5, 6, 4, 7, 5, 6, 3, 8], S = [4, 3, 6, 2, 5, 4, 7, 1], A = [5, 4, 6, 5, 7, 3, 4, 6];
  const B = JUNO.bondMatrix(C, S, A);
  const w = C.map((c, i) => Math.sqrt(JUNO.quality(c, A[i])) * Math.pow(2, -S[i] / 10));
  for (let i = 0; i < 8; i++) {
    assert.equal(B[i][i], 0);
    for (let j = 0; j < 8; j++) {
      close(B[i][j], B[j][i]);
      if (i !== j) close(B[i][j], w[i] * w[j]);
      assert.ok(B[i][j] >= 0 && B[i][j] <= 1);
    }
  }
  close(JUNO.bondMatrix([5, 5], [4, 4], [5, 5])[0][1], 0.5 * Math.pow(2, -0.8));
});

test("mean bond and per-node bond use off-diagonal edges only", () => {
  const C = Array(8).fill(5), S = Array(8).fill(4), A = Array(8).fill(5);
  const b = 0.5 * Math.pow(2, -0.8);
  const B = JUNO.bondMatrix(C, S, A);
  close(JUNO.meanBond(B), b);
  JUNO.nodeBonds(B).forEach((v) => close(v, b));
});

test("lambda2 of a uniform eight-node graph is 8b", () => {
  const B = JUNO.bondMatrix(Array(8).fill(5), Array(8).fill(4), Array(8).fill(5));
  close(JUNO.lambda2(B), 8 * 0.5 * Math.pow(2, -0.8), 1e-10);
});

test("classifier rounds to 6 dp before every threshold (formalism §2)", () => {
  // 3.9999999999999996 is 4.0 after rounding, so this is not Local Node Failure.
  assert.equal(JUNO.classifyRegime({ Vbar: 8, Vmin: 3.9999999999999996, smin: 0, Bbar: 0.25 }), "Strained");
  assert.equal(JUNO.classifyRegime({ Vbar: 8, Vmin: 3.9999994, smin: 0, Bbar: 0.25 }), "Local Node Failure");
  assert.equal(JUNO.classifyRegime({ Vbar: 10.0000001, Vmin: 6, smin: 0, Bbar: 0.3 }), "Strained");
});

test("classifier precedence and every regime", () => {
  const R = (Vbar, Vmin, smin, Bbar) => JUNO.classifyRegime({ Vbar, Vmin, smin, Bbar });
  assert.equal(R(-1, -4, 0, 0.1), "Freeze/Collapse");
  assert.equal(R(5, -1, -2, 0.19), "Systemic Crisis");      // beats Phantom Type II
  assert.equal(R(9, 2, -0.7, 0.3), "Phantom Type II");     // beats Local Node Failure
  assert.equal(R(9, 3.9, -0.5, 0.3), "Local Node Failure");
  assert.equal(R(11, 6, 0, 0.3), "Stable Adaptive");
  assert.equal(R(11, 6, -0.3, 0.3), "Strained");           // V̄ > 10 missing one Stable condition
  assert.equal(R(4, 4, 0, 0.3), "Strained");               // floor V̄ ≥ 4
  assert.equal(R(NaN, 4, 0, 0.3), "Unclassified");         // data-integrity tripwire
  assert.deepEqual([...JUNO.REGIMES], ["Freeze/Collapse", "Systemic Crisis", "Phantom Type II",
    "Local Node Failure", "Stable Adaptive", "Strained", "Unclassified"]);
});

test("basin reading keeps the Reference Library's rules", () => {
  assert.equal(JUNO.classifyBasin({ sk: 0.7, praetorian: 0.1, cog_gap: 0, b: 0.75 }), "PEAK_EXPANSION");
  assert.equal(JUNO.classifyBasin({ sk: 0.9, praetorian: 0, cog_gap: 0.2, b: 0.45 }), "NAVIGATIONAL");
  assert.equal(JUNO.classifyBasin({ sk: 1.5, praetorian: 0, cog_gap: -0.2, b: 0.2 }), "MASS_FORMATION");
  assert.equal(JUNO.classifyBasin({ sk: 1.4, praetorian: 0.4, cog_gap: 0, b: 0.35 }), "PRAETORIAN");
  assert.equal(JUNO.classifyBasin({ sk: 1.2, praetorian: 0, cog_gap: 0.2, b: 0.2 }), "PHANTOM");
  assert.equal(JUNO.classifyBasin({ sk: 1.2, praetorian: 0, cog_gap: 0, b: 0.25 }), "ARCHIPELAGO");
  assert.equal(JUNO.classifyBasin({ sk: 1, praetorian: 0, cog_gap: 0, b: 0.3 }), "EARLY_STRAIN");
});

test("evaluate returns the regime first and the basin as a separate label", () => {
  const e = JUNO.evaluate(NODES, Array(8).fill(5), Array(8).fill(5), Array(8).fill(4), Array(8).fill(5));
  assert.equal(e.formalism, "JUNO v1.2-Final");
  assert.equal(e.regime, "Strained");                       // V̄ = 8.5
  assert.equal(e.basin.key, "EARLY_STRAIN");
  assert.equal(e.basin.label, "Early strain");
  close(e.metrics.Vbar, 8.5);
});

test("missing scores are refused, never filled", () => {
  const ok = Array(8).fill(5);
  assert.throws(() => JUNO.system(ok, ok, [5, 5, 5, 5, 5, 5, 5, null], ok));
  assert.throws(() => JUNO.system(ok.slice(0, 7), ok, ok, ok));
});
