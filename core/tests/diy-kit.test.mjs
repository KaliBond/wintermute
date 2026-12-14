/* CAMS-CAN DIY Kit (cams-diy-kit/ and cams-diy-kit.html) on JUNO v1.2-Final.
   Checks that the kit's written CALC formulas, evaluated as written, give the
   shared core's Node Value and Bond Strength for every panel society-year; that
   the kit has no topology weight left; and that the page, the plain-text file and
   the downloadable zip carry the same instructions. */
import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import zlib from "node:zlib";
import { JUNO, REPO, loadPanel } from "./helpers/common.mjs";

const read = (p) => fs.readFileSync(path.join(REPO, p), "utf8");
const INSTR = read("cams-diy-kit/PROJECT_INSTRUCTIONS.txt");
const PAGE = read("cams-diy-kit.html");

/* The right-hand side of a formula line in the instructions, e.g. "q_i  = ...". */
function formula(name) {
  const m = INSTR.match(new RegExp(`^\\s*${name}\\s*=\\s*(.+)$`, "m"));
  assert.ok(m, `instructions have a ${name} line`);
  return m[1].trim();
}
/* Turn a formula as written in the kit into a JavaScript function of named values. */
function compile(expr, args) {
  const words = expr.match(/[A-Za-z_]+/g) || [];
  for (const w of words) assert.ok(w === "sqrt" || args.includes(w), `unexpected name ${w} in ${expr}`);
  assert.match(expr, /^[\w\s.+\-*/^()]+$/);
  const js = expr.replace(/sqrt\(/g, "Math.sqrt(").replace(/\^/g, "**");
  return new Function(...args, `return ${js};`);
}

/* Files inside a zip, read from its central directory (stored or deflated). */
function unzip(rel) {
  const buf = fs.readFileSync(path.join(REPO, rel));
  let eocd = buf.length - 22;
  while (eocd >= 0 && buf.readUInt32LE(eocd) !== 0x06054b50) eocd--;
  assert.ok(eocd >= 0, "zip has an end-of-central-directory record");
  const count = buf.readUInt16LE(eocd + 10);
  let p = buf.readUInt32LE(eocd + 16);
  const files = {};
  for (let k = 0; k < count; k++) {
    assert.equal(buf.readUInt32LE(p), 0x02014b50);
    const method = buf.readUInt16LE(p + 10);
    const csize = buf.readUInt32LE(p + 20);
    const nlen = buf.readUInt16LE(p + 28), xlen = buf.readUInt16LE(p + 30), clen = buf.readUInt16LE(p + 32);
    const local = buf.readUInt32LE(p + 42);
    const name = buf.toString("utf8", p + 46, p + 46 + nlen);
    const start = local + 30 + buf.readUInt16LE(local + 26) + buf.readUInt16LE(local + 28);
    const raw = buf.subarray(start, start + csize);
    files[name] = (method === 8 ? zlib.inflateRawSync(raw) : Buffer.from(raw)).toString("utf8");
    p += 46 + nlen + xlen + clen;
  }
  return files;
}

const decode = (s) => s.replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/&quot;/g, '"')
  .replace(/&#39;/g, "'").replace(/&amp;/g, "&");

test("the kit's CALC section is JUNO v1.2-Final, with no topology weight", () => {
  assert.match(INSTR, /^## FORMULAS — CALCULATION \(JUNO v1\.2-Final\)$/m);
  assert.doesNotMatch(INSTR, /v1\.0/);
  assert.doesNotMatch(INSTR, /T_ij/);
  assert.equal(formula("q_i"), "(0.6*C_i + 0.4*A_i) / 10");
  assert.equal(formula("B_ij"), "sqrt(q_i * q_j) * 2^(-(S_i+S_j)/10)");
  assert.match(INSTR, /If a node has NA in any dimension, its Node Value is NA\./);
  assert.match(INSTR, /If any score in the year is\s+NA, Bond Strength is NA for every node that year\./);
});

test("the kit's formulas, evaluated as written, equal the core for every panel society-year", () => {
  const nv = compile(formula("NV_i"), ["C_i", "K_i", "S_i", "A_i"]);
  const q = compile(formula("q_i"), ["C_i", "A_i"]);
  const b = compile(formula("B_ij"), ["q_i", "q_j", "S_i", "S_j"]);
  const panel = loadPanel();
  let years = 0;
  for (const s of Object.values(panel.societies)) {
    s.years.forEach((_, k) => {
      const [C, K, S, A] = [s.C[k], s.K[k], s.S[k], s.A[k]];
      const core = JUNO.evaluate(panel.nodes, C, K, S, A).metrics;
      const qs = C.map((c, i) => q(c, A[i]));
      for (let i = 0; i < 8; i++) {
        let sum = 0;
        for (let j = 0; j < 8; j++) if (j !== i) sum += b(qs[i], qs[j], S[i], S[j]);
        const bs = sum / 7;
        assert.ok(Math.abs(nv(C[i], K[i], S[i], A[i]) - core.V[i]) < 1e-9);
        assert.ok(Math.abs(bs - core.nodeBond[i]) < 1e-12, `${s.name ?? ""} node ${i}`);
        assert.ok(bs >= 0 && bs <= 1);
      }
      years++;
    });
  }
  assert.ok(years > 5000, `checked ${years} society-years`);
});

test("the page shows the same instructions as the file, and no topology weight", () => {
  const m = PAGE.match(/<code id="pi-block">([\s\S]*?)<\/code>/);
  assert.ok(m, "page has the instructions block");
  assert.equal(decode(m[1]) + "\n", INSTR);
  assert.doesNotMatch(PAGE, /T_ij|clamp\(/);
  assert.match(PAGE, /<strong>q_i<\/strong> = \(0\.6 &times; C_i \+ 0\.4 &times; A_i\) \/ 10/);
  assert.match(PAGE, /<strong>B_ij<\/strong> = &radic;\(q_i &times; q_j\) &times; 2<sup>&minus;\(S_i\+S_j\)\/10<\/sup>/);
  assert.match(PAGE, /Formula version: JUNO v1\.2-Final/);
});

test("the downloadable zip carries the same four files as the folder", () => {
  const files = unzip("cams-diy-kit/cams-diy-kit.zip");
  assert.deepEqual(Object.keys(files).sort(),
    ["PROJECT_INSTRUCTIONS.txt", "README.txt", "envelope_schema_template.csv", "schema_template.csv"]);
  for (const [name, text] of Object.entries(files)) assert.equal(text, read(`cams-diy-kit/${name}`), name);
});
