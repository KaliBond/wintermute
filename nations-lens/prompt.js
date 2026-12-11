/* Fills the universal scorer template and checks a pasted reply.
   The template text is supplied by the caller and is not rewritten here,
   except by replacing {PLACEHOLDERS}. */
(function (root, factory) {
  const api = factory();
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  root.NationsLensPrompt = api;
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  "use strict";

  const PLACEHOLDERS = [
    "RUN_ID", "TEMPLATE_VERSION", "SUBJECT", "SUBJECT_TYPE", "IDENTIFIER",
    "START_DATE", "END_DATE", "COMMISSION_QUESTION", "PROTOCOL_AND_SCHEMA",
    "SCALE_ROUTE", "PUBLIC_SOURCE_LIST"
  ];

  const CSV_HEADER = ["subject", "snapshot_start", "snapshot_end", "node", "Coherence", "Capacity", "Stress", "Abstraction"];

  const SCHEMA_TEXT = "CSV header exactly: subject,snapshot_start,snapshot_end,node,Coherence,Capacity,Stress,Abstraction. One row per snapshot and node. Node order for every snapshot: Helm, Shield, Lore, Stewards, Craft, Hands, Archive, Flow. Scores are whole numbers from 1 to 10, or NA. subject is the subject name. snapshot_start is the first year of the snapshot. snapshot_end is the last year. For a one-year snapshot the two years are the same. For a five-year snapshot they name its span, for example snapshot_start 1900 and snapshot_end 1904, and that row is one reading for the whole snapshot.";

  function lens() {
    if (typeof require === "function" && typeof module !== "undefined" && module.exports) {
      return require("./interpret.js");
    }
    return globalThis.NationsLens;
  }

  function err(code, message) {
    return { code: code, message: message };
  }

  /* Free-text subject for the scoring prompt. Not limited to the record. */
  function sanitiseSubject(name) {
    return String(name || "")
      .replace(/[\u0000-\u001F\u007F]/g, " ")
      .replace(/[{}<>]/g, "")
      .replace(/\s+/g, " ")
      .trim()
      .slice(0, 120);
  }

  function longStart(year) {
    return "1 January " + year;
  }

  function longEnd(year) {
    return "31 December " + year;
  }

  function labelOf(year, end) {
    return year === end ? String(year) : year + "-" + end;
  }

  function maxFit(start, scale, yearMin, yearMax) {
    if (start < yearMin || (scale !== 1 && scale !== 5)) return 0;
    if (scale === 1) return start > yearMax ? 0 : yearMax - start + 1;
    if (start + 4 > yearMax) return 0;
    return Math.floor((yearMax - start - 4) / 5) + 1;
  }

  function planSnapshots(spec) {
    const start = Number(spec.startYear);
    const count = Number(spec.count);
    const scale = Number(spec.snapshotYears);
    const yearMin = Number(spec.yearMin);
    const yearMax = Number(spec.yearMax);
    const minSnapshots = spec.minSnapshots == null ? 10 : Number(spec.minSnapshots);
    const errors = [];
    if (scale !== 1 && scale !== 5) errors.push(err("bad_scale", "Choose one-year snapshots or five-year snapshots."));
    if (!Number.isInteger(start)) errors.push(err("bad_year", "The start year must be a whole number."));
    if (!Number.isInteger(count) || count < 1) errors.push(err("bad_count", "Say how many snapshots you want."));
    if (errors.length) return { ok: false, errors: errors, snapshots: [], maxCount: 0 };
    const fit = maxFit(start, scale, yearMin, yearMax);
    const cap = spec.maxSnapshots == null ? fit : Math.min(fit, Number(spec.maxSnapshots));
    if (start < yearMin || start > yearMax) {
      errors.push(err("outside_window", "The start year must sit between " + yearMin + " and " + yearMax + "."));
    }
    if (count < minSnapshots) {
      errors.push(err("too_few", "A set needs at least " + minSnapshots + " snapshots."));
    }
    if (!errors.length && count > cap) {
      errors.push(err("too_many", "From " + start + " only " + cap + " " + (scale === 5 ? "five-year" : "one-year") + " snapshots fit before " + yearMax + "."));
    }
    if (errors.length) return { ok: false, errors: errors, snapshots: [], maxCount: cap };
    const snapshots = [];
    for (let i = 0; i < count; i += 1) {
      const year = start + i * scale;
      const end = year + scale - 1;
      snapshots.push({ year: year, snapshot_end: end, label: labelOf(year, end) });
    }
    return { ok: true, errors: [], snapshots: snapshots, maxCount: cap, snapshotYears: scale, startYear: start, count: count };
  }

  function fillTemplate(template, fields) {
    let text = String(template);
    PLACEHOLDERS.forEach(function (key) {
      const value = fields[key] == null ? "" : String(fields[key]);
      text = text.split("{" + key + "}").join(value);
    });
    return text;
  }

  function protocolAndSchema(protocolRef, gloss) {
    return protocolRef + " Schema: " + SCHEMA_TEXT + (gloss ? " " + gloss : "");
  }

  function scaleRoute(snapshots, scale, index, total) {
    const list = snapshots.map(function (s) { return s.label; }).join(", ");
    const kind = scale === 5
      ? "Five-year snapshots. Each snapshot is one reading for its span, not five separate years."
      : "One-year snapshots. Each snapshot is a single year.";
    const batch = total > 1 ? " This is prompt " + (index + 1) + " of " + total + ". Score only the snapshots listed here." : "";
    return kind + " Snapshots: " + list + "." + batch;
  }

  function buildPrompts(spec) {
    const sources = String(spec.publicSources || "").trim();
    if (!sources) {
      return { ok: false, errors: [err("sources_missing", "Add a public source list. The scorer stops when that list is missing.")], prompts: [] };
    }
    const plan = spec.plan;
    if (!plan || !plan.ok) return { ok: false, errors: (plan && plan.errors) || [err("bad_plan", "The snapshot list is not ready.")], prompts: [] };
    const batchSize = spec.batchSize == null ? 10 : Number(spec.batchSize);
    const batches = [];
    for (let i = 0; i < plan.snapshots.length; i += batchSize) batches.push(plan.snapshots.slice(i, i + batchSize));
    if (!spec.sessions || spec.sessions.length !== batches.length) {
      return { ok: false, errors: [err("session", "Each prompt needs its own session code.")], prompts: [] };
    }
    const gloss = spec.gloss ? String(spec.gloss).trim() : "";
    const prompts = batches.map(function (snaps, index) {
      const text = fillTemplate(spec.template, {
        RUN_ID: spec.sessions[index],
        TEMPLATE_VERSION: spec.templateVersion,
        SUBJECT: spec.subject,
        SUBJECT_TYPE: spec.subjectType,
        IDENTIFIER: spec.identifier || "none supplied",
        START_DATE: longStart(snaps[0].year),
        END_DATE: longEnd(snaps[snaps.length - 1].snapshot_end),
        COMMISSION_QUESTION: spec.question,
        PROTOCOL_AND_SCHEMA: protocolAndSchema(spec.protocolRef, gloss),
        SCALE_ROUTE: scaleRoute(snaps, plan.snapshotYears, index, batches.length),
        PUBLIC_SOURCE_LIST: sources
      });
      return {
        index: index,
        total: batches.length,
        session: spec.sessions[index],
        snapshots: snaps,
        text: text
      };
    });
    return { ok: true, errors: [], prompts: prompts, plan: plan };
  }

  function extractCsv(raw) {
    const text = String(raw || "");
    const fence = /```(?:csv)?\s*\n([\s\S]*?)\n```/i.exec(text);
    if (fence) return fence[1];
    const lines = text.split(/\r?\n/);
    const at = lines.findIndex(function (line) {
      return /subject\s*,\s*snapshot_start/i.test(line) || /^entity\s*,\s*year\s*,\s*node/i.test(line);
    });
    if (at < 0) return null;
    const body = [];
    for (let i = at; i < lines.length; i += 1) {
      const line = lines[i];
      if (i > at && !line.trim()) break;
      if (i > at && /^(run record|justification ledger)\b/i.test(line.trim())) break;
      body.push(line);
    }
    return body.join("\n");
  }

  function stripLedger(text) {
    let s = String(text || "");
    s = s.replace(/```(?:csv)?\s*\n[\s\S]*?\n```/gi, "\n");
    s = s.replace(/(?:^|\n)[ \t]*#{0,3}[ \t]*justification ledger[\s\S]*?(?=\n[ \t]*#{0,3}[ \t]*run record\b|$)/gi, "\n");
    return s;
  }

  function runRecordOf(raw) {
    const prose = stripLedger(raw);
    const headed = /(?:^|\n)[ \t]*#{0,3}[ \t]*run record\b[\s\S]*/i.exec(prose);
    if (headed) return headed[0].trim();
    if (/exact model identifier/i.test(prose) || /model family/i.test(prose)) return prose.trim();
    return null;
  }

  function modelFromRunRecord(text) {
    if (!text) return null;
    const patterns = [
      /exact model identifier\s*[:|]\s*([^\n|]+)/i,
      /model identifier\s*[:|]\s*([^\n|]+)/i,
      /model family\s*[:|]\s*([^\n|]+)/i
    ];
    for (let i = 0; i < patterns.length; i += 1) {
      const m = patterns[i].exec(text);
      if (m && m[1].trim()) return m[1].trim();
    }
    return null;
  }

  function parseScoreTable(csvText) {
    const NL = lens();
    const grid = NL.parseCsv(csvText || "");
    const errors = [];
    if (!grid.length) return { ok: false, errors: [err("no_csv", "No CSV found in the reply.")], rows: [] };
    const head = grid[0].map(function (h) { return String(h || "").trim().toLowerCase(); });
    function at(names) {
      for (let i = 0; i < names.length; i += 1) {
        const j = head.indexOf(names[i]);
        if (j >= 0) return j;
      }
      return -1;
    }
    const col = {
      subject: at(["subject", "nation", "society", "entity"]),
      year: at(["snapshot_start", "year"]),
      end: at(["snapshot_end"]),
      node: at(["node"]),
      C: at(["coherence", "c"]),
      K: at(["capacity", "k"]),
      A: at(["abstraction", "a"]),
      S: at(["stress", "s"])
    };
    if (col.subject < 0 || col.year < 0 || col.end < 0 || col.node < 0 || col.C < 0 || col.K < 0 || col.A < 0 || col.S < 0) {
      return { ok: false, errors: [err("bad_header", "The CSV header must be subject,snapshot_start,snapshot_end,node,Coherence,Capacity,Stress,Abstraction.")], rows: [] };
    }
    const rows = [];
    grid.slice(1).forEach(function (cells) {
      if (!cells.length || cells.every(function (c) { return !String(c || "").trim(); })) return;
      if (/^justification\b/i.test(String(cells[0] || "")) || /^run record\b/i.test(String(cells[0] || ""))) return;
      rows.push({
        subject: String(cells[col.subject] || "").trim(),
        year: String(cells[col.year] || "").trim(),
        snapshot_end: String(cells[col.end] || "").trim(),
        node: String(cells[col.node] || "").trim(),
        C: String(cells[col.C] || "").trim(),
        K: String(cells[col.K] || "").trim(),
        A: String(cells[col.A] || "").trim(),
        S: String(cells[col.S] || "").trim()
      });
    });
    if (!rows.length) errors.push(err("no_rows", "The CSV has a header but no score rows."));
    return { ok: errors.length === 0, errors: errors, rows: rows };
  }

  function parseReply(raw) {
    if (/^\s*contaminated\s*$/i.test(String(raw || ""))) {
      return { ok: false, errors: [err("contaminated", "The model reported CONTAMINATED. Start a fresh chat.")], rows: [], runRecord: null, model: null };
    }
    const csv = extractCsv(raw);
    if (!csv) return { ok: false, errors: [err("no_csv", "No CSV found in the reply.")], rows: [], runRecord: null, model: null };
    const table = parseScoreTable(csv);
    const runRecord = runRecordOf(raw);
    return {
      ok: table.ok,
      errors: table.errors,
      rows: table.rows,
      runRecord: runRecord,
      model: modelFromRunRecord(runRecord)
    };
  }

  function rowKey(row) {
    return String(row.year).trim() + "|" + String(row.snapshot_end).trim() + "|" + String(row.node).trim().toLowerCase();
  }

  function stitchSnapshots(groups, plan) {
    const errors = [];
    const merged = {};
    (groups || []).forEach(function (rows) {
      (rows || []).forEach(function (row) {
        const key = rowKey(row);
        if (merged[key]) {
          const prev = merged[key];
          if (["C", "K", "A", "S", "subject"].some(function (k) { return String(prev[k]) !== String(row[k]); })) {
            errors.push(err("conflict", row.node + " in " + row.year + " arrived twice with different scores. Nothing is averaged."));
          }
          return;
        }
        merged[key] = row;
      });
    });
    const expected = {};
    plan.snapshots.forEach(function (snap) {
      ["Helm", "Shield", "Lore", "Stewards", "Craft", "Hands", "Archive", "Flow"].forEach(function (node) {
        expected[snap.year + "|" + snap.snapshot_end + "|" + node.toLowerCase()] = snap.label + " " + node;
      });
    });
    Object.keys(expected).forEach(function (key) {
      if (!merged[key]) errors.push(err("missing_snapshot", "Still missing " + expected[key] + "."));
    });
    Object.keys(merged).forEach(function (key) {
      if (!expected[key]) errors.push(err("extra_snapshot", "The reply includes " + key + ", which is not in this set."));
    });
    return {
      ok: errors.length === 0,
      errors: errors,
      rows: Object.keys(merged).map(function (k) { return merged[k]; })
    };
  }

  function templateCsv() {
    return CSV_HEADER.join(",") + "\n";
  }

  return {
    PLACEHOLDERS: PLACEHOLDERS,
    CSV_HEADER: CSV_HEADER,
    SCHEMA_TEXT: SCHEMA_TEXT,
    sanitiseSubject: sanitiseSubject,
    maxFit: maxFit,
    planSnapshots: planSnapshots,
    fillTemplate: fillTemplate,
    protocolAndSchema: protocolAndSchema,
    buildPrompts: buildPrompts,
    parseReply: parseReply,
    parseScoreTable: parseScoreTable,
    stitchSnapshots: stitchSnapshots,
    templateCsv: templateCsv,
    modelFromRunRecord: modelFromRunRecord,
    stripLedger: stripLedger
  };
});
