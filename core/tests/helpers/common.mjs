import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";

export const REPO = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../..");
export const JUNO = createRequire(import.meta.url)(path.join(REPO, "core/juno-v12.js"));
export const PANEL_FILE = path.join(REPO, "core/data/cams-panel-48.json");
export const loadPanel = () => JSON.parse(fs.readFileSync(PANEL_FILE, "utf8"));

/* Small CSV reader for the repository's own files (quoted cells allowed). */
export function readCsv(rel) {
  const text = fs.readFileSync(path.join(REPO, rel), "utf8").replace(/^﻿/, "");
  const lines = text.split(/\r?\n/).filter((l) => l.trim());
  const split = (line) => {
    const out = []; let cell = "", q = false;
    for (let i = 0; i < line.length; i++) {
      const ch = line[i];
      if (ch === '"') { if (q && line[i + 1] === '"') { cell += '"'; i++; } else q = !q; }
      else if (ch === "," && !q) { out.push(cell); cell = ""; }
      else cell += ch;
    }
    out.push(cell);
    return out;
  };
  const head = split(lines[0]).map((h) => h.trim());
  return lines.slice(1).map((l) => {
    const c = split(l);
    return Object.fromEntries(head.map((h, i) => [h, c[i]]));
  });
}
