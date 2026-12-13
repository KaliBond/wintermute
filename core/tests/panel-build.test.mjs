/* The committed panel file is exactly what the builder makes from the current sources. */
import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import { REPO, PANEL_FILE, loadPanel } from "./helpers/common.mjs";
import { buildPanel, serialisePanel } from "../build-panel.mjs";

test("panel file is current with its source files", () => {
  const committed = fs.readFileSync(PANEL_FILE, "utf8");
  const rebuilt = serialisePanel(buildPanel(REPO, { built: loadPanel().meta.built }));
  assert.ok(rebuilt === committed, "core/data/cams-panel-48.json is stale: run node core/build-panel.mjs");
});

test("panel metadata and coverage", () => {
  const p = loadPanel();
  assert.equal(p.meta.id, "cams-panel-48");
  assert.equal(p.meta.formalism, "JUNO v1.2-Final");
  assert.equal(p.meta.societies, 48);
  assert.ok(p.meta.yearMin >= 1750 && p.meta.yearMax <= 2026);
  for (const [name, s] of Object.entries(p.societies)) {
    for (const key of ["C", "K", "S", "A"]) {
      assert.equal(s[key].length, s.years.length, `${name} ${key}`);
      s[key].forEach((row) => assert.ok(row.length === 8 && row.every(Number.isFinite), `${name} ${key}`));
    }
    s.years.slice(1).forEach((y, i) => assert.ok(y > s.years[i], `${name} years not increasing`));
  }
});
