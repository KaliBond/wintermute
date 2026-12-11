/* Nations Lens interpreter.
   Pure: parsed rows in, JSON-serialisable reading out.
   No DOM. Same file in the browser and in Node.
   Scores are never invented. A missing vital stays missing, and any
   derived number that needs it is left null. */
(function (root, factory) {
  const api = factory();
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  root.NationsLens = api;
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  "use strict";

  const NODES = ["Helm", "Shield", "Lore", "Stewards", "Craft", "Hands", "Archive", "Flow"];

  const DEFAULT_CONFIG = {
    nodes: NODES,
    snapshotScales: [1, 5],
    yearMin: 1900,
    yearMax: 2010,
    minSnapshots: 10,
    maxSnapshots: null,
    gaps: "reject",
    enforceWindow: true,
    requireAllNodes: true,
    integerScores: true,
    valueMode: "computed",
    publishedNodeValues: null,
    leadMin: 0.5,
    lagQuiet: 0.3,
    lagMove: 0.5,
    turnMean: 0.3,
    coherenceMove: 0.8,
    bondMove: 0.04,
    sharedMove: 0.5,
    sharpMove: 1,
    maxTurningPoints: 8,
    holdThin: 0.15,
    holdModest: 0.22,
    holdLocked: 0.35,
    origin: "supplied",
    sourceLabel: null
  };

  function cfgOf(options) {
    const cfg = Object.assign({}, DEFAULT_CONFIG, options || {});
    cfg.nodes = (options && options.nodes) ? options.nodes.slice() : NODES.slice();
    return cfg;
  }

  function err(code, message) {
    return { code: code, message: message };
  }

  function isNum(v) {
    return typeof v === "number" && isFinite(v);
  }

  function fmt(n, digits) {
    if (!isNum(n)) return "missing";
    const d = digits == null ? 1 : digits;
    const p = Math.pow(10, d);
    const r = Math.round(n * p) / p;
    if (Object.is(r, -0)) return (0).toFixed(d);
    return r.toFixed(d);
  }

  function labelOf(year, end) {
    return year === end ? String(year) : year + "-" + end;
  }

  function parseCsv(text) {
    const s = String(text || "").replace(/^\uFEFF/, "");
    const rows = [];
    let row = [];
    let field = "";
    let q = false;
    for (let i = 0; i < s.length; i += 1) {
      const c = s[i];
      if (q) {
        if (c === '"') {
          if (s[i + 1] === '"') { field += '"'; i += 1; continue; }
          q = false;
          continue;
        }
        field += c;
        continue;
      }
      if (c === '"') { q = true; continue; }
      if (c === ",") { row.push(field); field = ""; continue; }
      if (c === "\n" || c === "\r") {
        if (c === "\r" && s[i + 1] === "\n") i += 1;
        if (row.length || field.length) { row.push(field); rows.push(row); }
        row = [];
        field = "";
        continue;
      }
      field += c;
    }
    if (row.length || field.length) { row.push(field); rows.push(row); }
    return rows;
  }

  function headerMap(headers) {
    const h = headers.map(function (x) { return String(x || "").trim().toLowerCase().replace(/[^a-z0-9]+/g, ""); });
    function find(names) {
      for (let i = 0; i < names.length; i += 1) {
        const at = h.indexOf(names[i]);
        if (at >= 0) return at;
      }
      return -1;
    }
    return {
      subject: find(["subject", "nation", "society", "entity"]),
      year: find(["snapshotstart", "year", "startyear"]),
      end: find(["snapshotend", "endyear"]),
      years: find(["snapshotyears", "snapshotscale"]),
      node: find(["node"]),
      C: find(["coherence", "c"]),
      K: find(["capacity", "k"]),
      A: find(["abstraction", "a"]),
      S: find(["stress", "s"]),
      value: find(["nodevaluev2", "nodevalue", "value"]),
      note: find(["note", "sourcenote"]),
      flag: find(["flag"])
    };
  }

  function cellNum(raw) {
    if (raw == null) return { ok: true, value: null };
    const t = String(raw).trim();
    if (t === "" || /^na$/i.test(t)) return { ok: true, value: null };
    if (!/^[-+]?\d+(\.\d+)?$/.test(t)) return { ok: false, value: null };
    const n = Number(t);
    if (!isFinite(n)) return { ok: false, value: null };
    return { ok: true, value: n };
  }

  function yearNum(raw) {
    const t = String(raw == null ? "" : raw).trim();
    if (!/^\d{3,4}(\.0+)?$/.test(t)) return null;
    return Math.round(Number(t));
  }

  function canonicalNode(name, nodes) {
    const t = String(name || "").trim().toLowerCase();
    for (let i = 0; i < nodes.length; i += 1) {
      if (nodes[i].toLowerCase() === t) return nodes[i];
    }
    return null;
  }

  function weight(C, A, S) {
    if (!isNum(C) || !isNum(A) || !isNum(S)) return null;
    const q = (0.6 * C + 0.4 * A) / 10;
    if (q <= 0) return 0;
    return Math.sqrt(q) * Math.pow(2, -S / 10);
  }

  function pairBond(w1, w2) {
    if (w1 == null || w2 == null) return null;
    let b = w1 * w2;
    if (b < 0) b = 0;
    if (b > 1) b = 1;
    return b;
  }

  function computeValue(C, K, A, S) {
    if (!isNum(C) || !isNum(K) || !isNum(A) || !isNum(S)) return null;
    return C + K - S + 0.5 * A;
  }

  function emptyResult(errors) {
    return {
      ok: false,
      errors: errors || [],
      warnings: [],
      subject: null,
      snapshot_years: null,
      value_mode: null,
      origin: null,
      source_label: null,
      series_narrative: "",
      open_index: 0,
      turning_points: [],
      snapshots: []
    };
  }

  function normalise(rawRows, cfg, errors) {
    const out = [];
    rawRows.forEach(function (raw) {
      const subject = String(raw.subject != null ? raw.subject : raw.nation != null ? raw.nation : "").trim();
      const year = yearNum(raw.snapshot_start != null ? raw.snapshot_start : raw.year);
      let end = raw.snapshot_end == null || raw.snapshot_end === "" ? null : yearNum(raw.snapshot_end);
      if (end == null && raw.snapshot_years != null && year != null) {
        const span = Number(raw.snapshot_years);
        if (span === 1 || span === 5) end = year + span - 1;
      }
      if (end == null && year != null) end = year;
      const node = canonicalNode(raw.node, cfg.nodes);
      if (!node) {
        errors.push(err("bad_node", "Unrecognised node \"" + String(raw.node || "") + "\"."));
        return;
      }
      if (!subject || year == null || end == null) {
        errors.push(err("bad_row", "A row is missing a subject or a snapshot year."));
        return;
      }
      const scores = {};
      ["C", "K", "A", "S"].forEach(function (key) {
        const alt = { C: "Coherence", K: "Capacity", A: "Abstraction", S: "Stress" }[key];
        const src = raw[key] != null ? raw[key] : raw[alt];
        if (isNum(src)) scores[key] = src;
        else if (src == null || src === "" || /^na$/i.test(String(src).trim())) scores[key] = null;
        else {
          const parsed = cellNum(src);
          if (!parsed.ok) errors.push(err("bad_score", node + " in " + year + " has a score that is not a number."));
          scores[key] = parsed.ok ? parsed.value : null;
        }
      });
      ["C", "K", "A", "S"].forEach(function (key) {
        const v = scores[key];
        if (!cfg.integerScores || v == null) return;
        if (!Number.isInteger(v) || v < 1 || v > 10) {
          errors.push(err("bad_score", node + " in " + year + " must be a whole number from 1 to 10, or the token NA."));
        }
      });
      out.push({
        subject: subject,
        year: year,
        snapshot_end: end,
        node: node,
        C: scores.C,
        K: scores.K,
        A: scores.A,
        S: scores.S,
        flag: raw.flag ? String(raw.flag).trim() : null
      });
    });
    return out;
  }

  function indexSnapshots(rows, cfg, errors) {
    const subjects = {};
    rows.forEach(function (r) { subjects[r.subject] = true; });
    const names = Object.keys(subjects);
    if (!names.length) {
      errors.push(err("no_rows", "The set has no rows."));
      return null;
    }
    if (names.length > 1) {
      errors.push(err("mixed_subject", "This set names more than one subject (" + names.join(", ") + "). Read one subject at a time."));
      return null;
    }
    const byKey = {};
    rows.forEach(function (r) {
      const key = r.year + "|" + r.node;
      if (byKey[key]) {
        const prev = byKey[key];
        const same = ["C", "K", "A", "S", "snapshot_end"].every(function (k) { return prev[k] === r[k]; });
        if (!same) errors.push(err("conflict", r.node + " in " + r.year + " is scored twice with different values. Nothing is averaged."));
        return;
      }
      byKey[key] = r;
    });
    const yearSet = {};
    Object.keys(byKey).forEach(function (key) { yearSet[byKey[key].year] = byKey[key].snapshot_end; });
    const years = Object.keys(yearSet).map(Number).sort(function (a, b) { return a - b; });
    const spans = years.map(function (y) { return yearSet[y] - y + 1; });
    const span = spans.length ? spans[0] : null;
    if (spans.some(function (s) { return s !== span; })) {
      errors.push(err("mixed_scale", "This set mixes snapshot scales. Keep to one-year snapshots or five-year snapshots."));
      return null;
    }
    if (cfg.snapshotScales.indexOf(span) < 0) {
      errors.push(err("bad_scale", "Each snapshot must cover 1 year or 5 years."));
      return null;
    }
    years.forEach(function (y, i) {
      const end = yearSet[y];
      if (cfg.enforceWindow && (y < cfg.yearMin || end > cfg.yearMax)) {
        errors.push(err("outside_window", labelOf(y, end) + " sits outside " + cfg.yearMin + " to " + cfg.yearMax + "."));
      }
      if (i === 0) return;
      const prev = years[i - 1];
      const prevEnd = yearSet[prev];
      if (y <= prevEnd) {
        errors.push(err("overlap", labelOf(prev, prevEnd) + " overlaps " + labelOf(y, end) + "."));
        return;
      }
      const expected = prev + span;
      if (y !== expected) {
        if (cfg.gaps === "reject") {
          errors.push(err("gap", "There is a gap before " + labelOf(y, end) + ". Gaps are not filled."));
        }
      }
    });
    if (years.length < cfg.minSnapshots) {
      errors.push(err("too_few", "A set needs at least " + cfg.minSnapshots + " snapshots. This one has " + years.length + "."));
    }
    if (cfg.maxSnapshots != null && years.length > cfg.maxSnapshots) {
      errors.push(err("too_many", "This set has " + years.length + " snapshots. The maximum is " + cfg.maxSnapshots + "."));
    }
    const snapshots = years.map(function (y) {
      const end = yearSet[y];
      const nodes = {};
      let flags = [];
      cfg.nodes.forEach(function (node) {
        const row = byKey[y + "|" + node] || null;
        if (!row && cfg.requireAllNodes) {
          errors.push(err("missing_node", labelOf(y, end) + " has no row for " + node + "."));
        }
        if (row && row.flag && flags.indexOf(row.flag) < 0) flags.push(row.flag);
        nodes[node] = row || { subject: names[0], year: y, snapshot_end: end, node: node, C: null, K: null, A: null, S: null, flag: null };
      });
      return { year: y, snapshot_end: end, nodes: nodes, flags: flags };
    });
    return { subject: names[0], span: span, snapshots: snapshots };
  }

  function nodeValue(row, cfg) {
    if (cfg.valueMode === "published") {
      const key = row.year + "|" + row.node;
      const table = cfg.publishedNodeValues || {};
      if (!Object.prototype.hasOwnProperty.call(table, key)) return null;
      const v = table[key];
      return isNum(v) ? v : null;
    }
    return computeValue(row.C, row.K, row.A, row.S);
  }

  function measure(snap, cfg) {
    const nodes = cfg.nodes.map(function (name) {
      const row = snap.nodes[name];
      const value = nodeValue(row, cfg);
      const w = weight(row.C, row.A, row.S);
      return {
        node: name,
        C: row.C,
        K: row.K,
        A: row.A,
        S: row.S,
        value: value,
        weight: w,
        delta_value: null,
        mean_bond: null
      };
    });
    const bonds = [];
    let bondSum = 0;
    let bondN = 0;
    let skipped = false;
    for (let i = 0; i < nodes.length; i += 1) {
      let acc = 0;
      let n = 0;
      for (let j = 0; j < nodes.length; j += 1) {
        if (i === j) continue;
        const b = pairBond(nodes[i].weight, nodes[j].weight);
        if (i < j) {
          if (b == null) skipped = true;
          else { bonds.push({ a: nodes[i].node, b: nodes[j].node, bond: b }); bondSum += b; bondN += 1; }
        }
        if (b != null) { acc += b; n += 1; }
      }
      nodes[i].mean_bond = n ? acc / n : null;
    }
    bonds.sort(function (a, b) { return b.bond - a.bond; });
    function best(pick, dir) {
      let chosen = null;
      nodes.forEach(function (node, index) {
        const metric = pick(node);
        if (!isNum(metric)) return;
        if (!chosen || dir * metric > dir * chosen.metric || (metric === chosen.metric && index < chosen.index)) {
          chosen = { name: node.node, metric: metric, index: index };
        }
      });
      return chosen;
    }
    const lead = best(function (n) { return n.value; }, 1);
    const weak = best(function (n) { return n.value; }, -1);
    const strain = best(function (n) { return n.S; }, 1);
    const values = nodes.map(function (n) { return n.value; }).filter(isNum);
    const coher = nodes.map(function (n) { return n.C; }).filter(isNum);
    const stress = nodes.map(function (n) { return n.S; }).filter(isNum);
    const mean = function (arr) { return arr.length ? arr.reduce(function (a, b) { return a + b; }, 0) / arr.length : null; };
    const tightest = bonds.length ? bonds[0] : null;
    const loosest = bonds.length ? bonds[bonds.length - 1] : null;
    let least = null;
    nodes.forEach(function (n) {
      if (!isNum(n.mean_bond)) return;
      if (!least || n.mean_bond < least.mean_bond) least = n;
    });
    return {
      nodes: nodes.map(function (n) {
        return { node: n.node, C: n.C, K: n.K, A: n.A, S: n.S, value: n.value, delta_value: null, mean_bond: n.mean_bond };
      }),
      interplay: {
        mean_value: mean(values),
        mean_coherence: mean(coher),
        mean_stress: mean(stress),
        mean_bond: bondN ? bondSum / bondN : null,
        n_bonds: bondN,
        skipped_bond: skipped,
        lead: lead ? lead.name : null,
        lead_value: lead ? lead.metric : null,
        weak: weak ? weak.name : null,
        weak_value: weak ? weak.metric : null,
        strain: strain ? strain.name : null,
        strain_stress: strain ? strain.metric : null,
        tightest: tightest,
        loosest: loosest,
        least_coupled: least ? least.node : null,
        rising: null,
        falling: null,
        leaders: [],
        laggards: [],
        delta_mean_value: null,
        delta_mean_coherence: null,
        delta_mean_bond: null,
        bonds: bonds
      }
    };
  }

  function applyDeltas(snapshots, cfg) {
    snapshots.forEach(function (snap, i) {
      if (i === 0) return;
      const prev = snapshots[i - 1];
      snap.nodes.forEach(function (node, ni) {
        const a = node.value;
        const b = prev.nodes[ni].value;
        node.delta_value = isNum(a) && isNum(b) ? a - b : null;
      });
      const ip = snap.interplay;
      const pp = prev.interplay;
      if (isNum(ip.mean_value) && isNum(pp.mean_value)) ip.delta_mean_value = ip.mean_value - pp.mean_value;
      if (isNum(ip.mean_coherence) && isNum(pp.mean_coherence)) ip.delta_mean_coherence = ip.mean_coherence - pp.mean_coherence;
      if (isNum(ip.mean_bond) && isNum(pp.mean_bond)) ip.delta_mean_bond = ip.mean_bond - pp.mean_bond;
      const deltas = snap.nodes.filter(function (n) { return isNum(n.delta_value); });
      if (deltas.length) {
        const rising = deltas.slice().sort(function (a, b) { return b.delta_value - a.delta_value; })[0];
        const falling = deltas.slice().sort(function (a, b) { return a.delta_value - b.delta_value; })[0];
        if (rising.delta_value > 0.05) ip.rising = { node: rising.node, delta: rising.delta_value };
        if (falling.delta_value < -0.05) ip.falling = { node: falling.node, delta: falling.delta_value };
      }
      if (i < 2 || !isNum(ip.delta_mean_value) || Math.abs(ip.delta_mean_value) < cfg.turnMean) return;
      const dir = ip.delta_mean_value > 0 ? 1 : -1;
      const leaders = [];
      const laggards = [];
      snap.nodes.forEach(function (node, ni) {
        const earlier = prev.nodes[ni].delta_value;
        const now = node.delta_value;
        if (isNum(earlier) && Math.sign(earlier) === dir && Math.abs(earlier) >= cfg.leadMin) leaders.push(node.node);
        const quiet = !isNum(earlier) || Math.abs(earlier) < cfg.lagQuiet || Math.sign(earlier) !== dir;
        if (isNum(now) && Math.sign(now) === dir && Math.abs(now) >= cfg.lagMove && quiet) laggards.push(node.node);
      });
      ip.leaders = leaders.filter(function (name) { return laggards.indexOf(name) < 0; });
      ip.laggards = laggards.filter(function (name) { return ip.leaders.indexOf(name) < 0; });
    });
  }

  function holdPhrase(bond, cfg) {
    if (bond >= cfg.holdLocked) return "are locked together";
    if (bond >= cfg.holdModest) return "are holding each other";
    if (bond >= cfg.holdThin) return "are the closest pair, with a modest hold";
    return "are the closest pair, and even that hold is thin";
  }

  function loosePhrase(bond) {
    if (bond < 0.1) return "have nearly let go of each other";
    if (bond < 0.18) return "are loosely tied";
    return "are the loosest pair";
  }

  function narrateOne(snap, prev, cfg) {
    const ip = snap.interplay;
    const bits = [snap.label + "."];
    if (ip.lead) bits.push(ip.lead + " leads, with a node value of " + fmt(ip.lead_value) + ".");
    else bits.push("This snapshot has no node value to rank a lead.");
    if (ip.strain) bits.push(ip.strain + " is under the most stress, at " + fmt(ip.strain_stress) + ".");
    if (ip.weak && ip.weak !== ip.lead) bits.push(ip.weak + " is the weakest function, at " + fmt(ip.weak_value) + ".");
    if (!prev) {
      bits.push("This is the first snapshot in the set.");
    } else {
      if (snap.year > prev.snapshot_end + 1) bits.push("The previous scored snapshot is " + prev.label + ".");
      if (isNum(ip.delta_mean_value) && isNum(prev.interplay.mean_value)) {
        const verb = ip.delta_mean_value < -0.05 ? "falls" : ip.delta_mean_value > 0.05 ? "rises" : "holds";
        bits.push("From " + prev.label + " to this snapshot, mean node value " + verb + " from " + fmt(prev.interplay.mean_value) + " to " + fmt(ip.mean_value) + ".");
      }
      if (ip.rising) bits.push(ip.rising.node + " rises the most, up " + fmt(ip.rising.delta) + ".");
      if (ip.falling) bits.push(ip.falling.node + " gives the most ground, down " + fmt(Math.abs(ip.falling.delta)) + ".");
      const fell = snap.nodes.filter(function (n) { return isNum(n.delta_value) && n.delta_value <= -cfg.sharedMove; }).length;
      const rose = snap.nodes.filter(function (n) { return isNum(n.delta_value) && n.delta_value >= cfg.sharedMove; }).length;
      if (fell >= 5 && rose === 0) bits.push("The fall is shared.");
      else if (rose >= 5 && fell === 0) bits.push("The rise is shared.");
      else if (fell >= 2 && rose >= 2) bits.push("The move is split.");
      if (isNum(ip.delta_mean_value) && Math.abs(ip.delta_mean_value) >= cfg.turnMean) {
        if (ip.leaders.length) bits.push("On the snapshot before that, " + ip.leaders[0] + " had already moved the same way. It led the change.");
        if (ip.laggards.length) bits.push(ip.laggards[0] + " is later to the move.");
      } else if (isNum(ip.delta_mean_value)) {
        bits.push("The mean barely moves, so this snapshot is not a turn.");
      }
    }
    if (ip.tightest && ip.loosest) {
      bits.push(ip.tightest.a + " and " + ip.tightest.b + " " + holdPhrase(ip.tightest.bond, cfg) + ", bond " + fmt(ip.tightest.bond, 2) + ".");
      bits.push(ip.loosest.a + " and " + ip.loosest.b + " " + loosePhrase(ip.loosest.bond) + ", bond " + fmt(ip.loosest.bond, 2) + ".");
    }
    if (isNum(ip.mean_bond)) {
      if (isNum(ip.delta_mean_bond) && ip.delta_mean_bond <= -cfg.bondMove) {
        bits.push("They loosen their hold. Mean bond falls from " + fmt(prev.interplay.mean_bond, 2) + " to " + fmt(ip.mean_bond, 2) + ".");
      } else if (isNum(ip.delta_mean_bond) && ip.delta_mean_bond >= cfg.bondMove) {
        bits.push("They draw back together. Mean bond rises from " + fmt(prev.interplay.mean_bond, 2) + " to " + fmt(ip.mean_bond, 2) + ".");
      } else {
        bits.push("Mean bond is " + fmt(ip.mean_bond, 2) + ".");
      }
    }
    if (isNum(ip.mean_coherence)) {
      if (isNum(ip.delta_mean_coherence) && ip.delta_mean_coherence <= -cfg.coherenceMove) {
        bits.push("Coherence breaks, from " + fmt(prev.interplay.mean_coherence) + " to " + fmt(ip.mean_coherence) + ".");
      } else if (isNum(ip.delta_mean_coherence) && ip.delta_mean_coherence >= cfg.coherenceMove) {
        bits.push("Coherence recovers, from " + fmt(prev.interplay.mean_coherence) + " to " + fmt(ip.mean_coherence) + ".");
      } else {
        bits.push("Mean coherence is " + fmt(ip.mean_coherence) + ".");
      }
    }
    if (ip.skipped_bond) bits.push("Some vitals are missing, so the bonds that need them are left out.");
    return bits.join(" ");
  }

  function seriesNarrative(subject, snapshots, span) {
    if (!snapshots.length) return "";
    const kind = span === 5 ? "five-year snapshots" : "one-year snapshots";
    const first = snapshots[0];
    const last = snapshots[snapshots.length - 1];
    let text = subject + " has " + snapshots.length + " " + kind + " in this set, from " + first.label + " to " + last.label + ". ";
    const leads = {};
    snapshots.forEach(function (s) {
      if (s.interplay.lead) leads[s.interplay.lead] = (leads[s.interplay.lead] || 0) + 1;
    });
    const ranked = Object.keys(leads).sort(function (a, b) { return leads[b] - leads[a] || a.localeCompare(b); });
    if (ranked.length) {
      const top = leads[ranked[0]];
      const tied = ranked.filter(function (name) { return leads[name] === top; });
      text += tied.join(" and ") + (tied.length > 1 ? " each lead" : " leads") + " in " + top + " of them. ";
    }
    let fall = null;
    let rise = null;
    snapshots.forEach(function (s) {
      const d = s.interplay.delta_mean_value;
      if (!isNum(d)) return;
      if (!fall || d < fall.d) fall = { d: d, s: s };
      if (!rise || d > rise.d) rise = { d: d, s: s };
    });
    if (fall && fall.d < 0) {
      const from = fall.s.interplay.mean_value - fall.d;
      text += "The steepest fall in mean node value is " + fall.s.label + ", from " + fmt(from) + " to " + fmt(fall.s.interplay.mean_value) + ". ";
    }
    if (rise && rise.d > 0) {
      const from = rise.s.interplay.mean_value - rise.d;
      text += "The steepest rise is " + rise.s.label + ", from " + fmt(from) + " to " + fmt(rise.s.interplay.mean_value) + ". ";
    }
    text += span === 5
      ? "Each snapshot covers five years. Change is from one snapshot to the next, not a yearly rate."
      : "Each snapshot is a single year. Change is from one snapshot to the next.";
    return text;
  }

  function turningPoints(snapshots, cfg) {
    const moves = [];
    snapshots.forEach(function (s, index) {
      if (!isNum(s.interplay.delta_mean_value)) return;
      moves.push({
        year: s.year,
        snapshot_end: s.snapshot_end,
        label: s.label,
        index: index,
        delta_mean_value: s.interplay.delta_mean_value,
        abs: Math.abs(s.interplay.delta_mean_value)
      });
    });
    if (!moves.length) return { open_index: 0, turning_points: [] };
    const open = moves.slice().sort(function (a, b) { return b.abs - a.abs || b.index - a.index; })[0];
    let picked = moves.filter(function (m) { return m.abs >= cfg.sharpMove; });
    picked.sort(function (a, b) { return b.abs - a.abs; });
    if (picked.length > cfg.maxTurningPoints) picked = picked.slice(0, cfg.maxTurningPoints);
    if (!picked.length) picked = [open];
    picked.sort(function (a, b) { return a.year - b.year; });
    return {
      open_index: open.index,
      turning_points: picked.map(function (m) {
        return { year: m.year, snapshot_end: m.snapshot_end, label: m.label, index: m.index, delta_mean_value: m.delta_mean_value };
      })
    };
  }

  function publicNode(n) {
    return {
      node: n.node,
      C: n.C,
      K: n.K,
      A: n.A,
      S: n.S,
      value: n.value,
      delta_value: n.delta_value,
      mean_bond: n.mean_bond
    };
  }

  function publicInterplay(ip) {
    return {
      mean_value: ip.mean_value,
      mean_coherence: ip.mean_coherence,
      mean_stress: ip.mean_stress,
      mean_bond: ip.mean_bond,
      n_bonds: ip.n_bonds,
      lead: ip.lead,
      lead_value: ip.lead_value,
      weak: ip.weak,
      weak_value: ip.weak_value,
      strain: ip.strain,
      strain_stress: ip.strain_stress,
      tightest: ip.tightest,
      loosest: ip.loosest,
      least_coupled: ip.least_coupled,
      rising: ip.rising,
      falling: ip.falling,
      leaders: ip.leaders.slice(),
      laggards: ip.laggards.slice(),
      delta_mean_value: ip.delta_mean_value,
      delta_mean_coherence: ip.delta_mean_coherence,
      delta_mean_bond: ip.delta_mean_bond,
      bonds: ip.bonds.map(function (b) { return { a: b.a, b: b.b, bond: b.bond }; })
    };
  }

  function interpret(rawRows, options) {
    const cfg = cfgOf(options);
    const errors = [];
    const rows = normalise(rawRows || [], cfg, errors);
    const indexed = errors.some(function (e) { return e.code === "bad_node" || e.code === "bad_score"; })
      ? null
      : indexSnapshots(rows, cfg, errors);
    const fatal = errors.filter(function (e) {
      return e.code !== "gap" || cfg.gaps === "reject";
    });
    if (!indexed || fatal.length) return emptyResult(fatal.length ? fatal : errors);
    const snapshots = indexed.snapshots.map(function (snap) {
      const measured = measure(snap, cfg);
      return {
        year: snap.year,
        snapshot_end: snap.snapshot_end,
        label: labelOf(snap.year, snap.snapshot_end),
        flags: snap.flags.slice(),
        nodes: measured.nodes,
        interplay: measured.interplay,
        narrative: ""
      };
    });
    applyDeltas(snapshots, cfg);
    snapshots.forEach(function (snap, i) {
      snap.narrative = narrateOne(snap, i ? snapshots[i - 1] : null, cfg);
    });
    const turns = turningPoints(snapshots, cfg);
    const result = {
      ok: true,
      errors: [],
      warnings: [],
      subject: indexed.subject,
      snapshot_years: indexed.span,
      value_mode: cfg.valueMode,
      origin: cfg.origin,
      source_label: cfg.sourceLabel,
      series_narrative: seriesNarrative(indexed.subject, snapshots, indexed.span),
      open_index: turns.open_index,
      turning_points: turns.turning_points,
      snapshots: snapshots.map(function (snap, index) {
        return {
          year: snap.year,
          snapshot_end: snap.snapshot_end,
          label: snap.label,
          index: index,
          flags: snap.flags,
          narrative: snap.narrative,
          nodes: snap.nodes.map(publicNode),
          interplay: publicInterplay(snap.interplay)
        };
      })
    };
    JSON.stringify(result);
    return result;
  }

  function junoCsvToRows(text) {
    const grid = parseCsv(text);
    if (!grid.length) return { subjects: {}, warnings: [err("no_rows", "The record file is empty.")] };
    const map = headerMap(grid[0]);
    ["subject", "year", "node", "C", "K", "A", "S", "value"].forEach(function (key) {
      if (map[key] < 0) throw new Error("JUNO file is missing a column: " + key);
    });
    const noteAt = headerMap(grid[0]).note;
    const subjects = {};
    const warnings = [];
    grid.slice(1).forEach(function (cells) {
      if (!cells.length || cells.every(function (c) { return !String(c || "").trim(); })) return;
      const subject = String(cells[map.subject] || "").trim();
      const year = yearNum(cells[map.year]);
      const node = canonicalNode(cells[map.node], NODES);
      if (!subject || year == null || !node) return;
      const pack = subjects[subject] || (subjects[subject] = { rows: [], published: {} });
      const num = function (i) { return cellNum(cells[i]); };
      const C = num(map.C), K = num(map.K), A = num(map.A), S = num(map.S), V = num(map.value);
      const note = noteAt >= 0 ? String(cells[noteAt] || "").trim() : "";
      const flag = /FLAG|RESCORE/i.test(note) ? note : null;
      const key = year + "|" + node;
      if (pack.published[key] !== undefined) {
        warnings.push(err("conflict", subject + " " + year + " " + node + " is duplicated. The value is left missing."));
        pack.published[key] = null;
      } else {
        pack.published[key] = V.ok ? V.value : null;
      }
      pack.rows.push({
        subject: subject,
        year: year,
        snapshot_end: year,
        snapshot_years: 1,
        node: node,
        C: C.ok ? C.value : null,
        K: K.ok ? K.value : null,
        A: A.ok ? A.value : null,
        S: S.ok ? S.value : null,
        flag: flag
      });
    });
    return { subjects: subjects, warnings: warnings };
  }

  function recordOptions(published, sourceLabel, extra) {
    return Object.assign({
      gaps: "mark",
      enforceWindow: false,
      minSnapshots: 1,
      requireAllNodes: false,
      integerScores: false,
      valueMode: "published",
      publishedNodeValues: published || {},
      origin: "record",
      sourceLabel: sourceLabel || null
    }, extra || {});
  }

  function sortedSubjects(subjects) {
    return Object.keys(subjects || {}).sort(function (a, b) {
      return a.localeCompare(b, "en");
    });
  }

  return {
    NODES: NODES,
    DEFAULT_CONFIG: DEFAULT_CONFIG,
    sortedSubjects: sortedSubjects,
    parseCsv: parseCsv,
    interpret: interpret,
    junoCsvToRows: junoCsvToRows,
    recordOptions: recordOptions,
    formatNumber: fmt,
    computeValue: computeValue,
    pairBond: function (C1, A1, S1, C2, A2, S2) {
      return pairBond(weight(C1, A1, S1), weight(C2, A2, S2));
    }
  };
});
