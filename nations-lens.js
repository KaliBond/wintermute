/* Nations Lens page. The reading itself lives in nations-lens/interpret.js. */
"use strict";

const CFG = NationsLensConfig;
const NL = NationsLens;
const PR = NationsLensPrompt;
const CAP = NationsLensCapture;

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s == null ? "" : s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const fmt = NL.formatNumber;

const state = {
  subjects: null,
  colour: { min: -8, max: 20 },
  readings: {},
  current: null,
  index: 0,
  scrubbed: false,
  template: "",
  seenCapture: "",
  sourceDirty: { score: false, org: false }
};

function sessionCode() {
  const abc = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789";
  const bytes = crypto.getRandomValues(new Uint8Array(6));
  return Array.from(bytes, (b) => abc[b % abc.length]).join("");
}

function noteRequest(fields) {
  const key = ["route", "entity_name", "entity_type", "country", "sector", "snapshot_years", "start_year", "snapshot_count", "span_end"]
    .map((k) => String(fields[k] == null ? "" : fields[k])).join("|");
  if (key === state.seenCapture) return;
  state.seenCapture = key;
  CAP.captureRequest(fields, { endpoint: CFG.captureEndpoint });
}

function colourOf(v) {
  if (v == null || !isFinite(v)) return "rgba(23,28,22,.08)";
  const mix = (a, b, t) => {
    const p = (h) => [parseInt(h.slice(1, 3), 16), parseInt(h.slice(3, 5), 16), parseInt(h.slice(5, 7), 16)];
    const A = p(a);
    const B = p(b);
    return "rgb(" + A.map((n, i) => Math.round(n + (B[i] - n) * t)).join(",") + ")";
  };
  if (v >= 0) return mix("#FBF8EF", "#1B2A33", Math.max(0, Math.min(1, v / Math.max(state.colour.max, 1))));
  return mix("#fdf5f4", "#C84C3E", Math.max(0, Math.min(1, -v / Math.max(-state.colour.min, 1))));
}

function showCell(v) {
  return v == null || !isFinite(v) ? "<span class=\"miss\">missing</span>" : esc(fmt(v));
}

function mountJourney(root, reading, opts) {
  const options = opts || {};
  let index = reading.open_index;
  let scrubbed = false;
  const n = reading.snapshots.length;
  root.innerHTML = `
    <p class="series">${esc(reading.series_narrative)}</p>
    <div class="chart-card">
      <p class="sec-label">Mean node value</p>
      <div class="line-chart"></div>
      <p class="sec-label" style="margin-top:16px">Eight functions</p>
      <div class="heat-chart"></div>
      <p class="hint">Colour uses the same node-value range for every nation in the JUNO v3 file. Empty stretches have no row.</p>
    </div>
    <div class="scrub">
      <button type="button" class="btn btn-secondary year-prev" aria-label="Previous snapshot">Prev</button>
      <div class="scrub-mid">
        <p class="year-now"></p>
        <input type="range" class="year-slider" min="0" max="${n - 1}" value="${index}" aria-label="Snapshot">
      </div>
      <button type="button" class="btn btn-secondary year-next" aria-label="Next snapshot">Next</button>
    </div>
    <div class="turns"></div>
    <article class="reading" aria-live="polite"></article>
    <p class="hint value-note"></p>`;
  const ui = {
    line: root.querySelector(".line-chart"),
    heat: root.querySelector(".heat-chart"),
    now: root.querySelector(".year-now"),
    slider: root.querySelector(".year-slider"),
    turns: root.querySelector(".turns"),
    reading: root.querySelector(".reading"),
    note: root.querySelector(".value-note")
  };
  function paint(i) {
    index = i;
    const snap = reading.snapshots[index];
    ui.slider.value = String(index);
    ui.now.textContent = snap.label;
    const open = !scrubbed && index === reading.open_index;
    const flag = snap.flags && snap.flags.length ? `<p class="jn-flag">The file says: ${esc(snap.flags[0])}</p>` : "";
    const moves = snap.nodes.map((node) => {
      const d = node.delta_value;
      const word = d == null ? "" : d > 0.05 ? "up " + fmt(d) : d < -0.05 ? "down " + fmt(Math.abs(d)) : "holds";
      return `<div class="move"><span>${esc(node.node)}</span><b>${showCell(node.value)}</b><i>${word}</i></div>`;
    }).join("");
    const ip = snap.interplay;
    const couple = ip.tightest ? `<p class="couple">${esc(ip.tightest.a)} and ${esc(ip.tightest.b)}, bond ${fmt(ip.tightest.bond, 2)}. ${esc(ip.loosest.a)} and ${esc(ip.loosest.b)}, bond ${fmt(ip.loosest.bond, 2)}.</p>` : "";
    ui.reading.innerHTML = `
      ${open ? `<p class="open-note">Opened on the largest move in mean node value.</p>` : ""}
      <p class="fortune">${esc(snap.narrative)}</p>
      ${flag}
      ${couple}
      <div class="moves">${moves}</div>
      <div class="nodes">${snap.nodes.map((node) => `<div class="node"><b>${esc(node.node)}</b><span>C ${showCell(node.C)}</span><span>K ${showCell(node.K)}</span><span>A ${showCell(node.A)}</span><span>S ${showCell(node.S)}</span></div>`).join("")}</div>`;
    ui.note.textContent = reading.value_mode === "published"
      ? "Node value is the published Node_Value_v2. A blank cell stays blank. Bonds are computed here with the JUNO bond operator."
      : "Node value is computed here as C + K - S + 0.5A, and only when all four vitals are present. Bonds use the JUNO bond operator.";
    ui.turns.innerHTML = reading.turning_points.map((t) =>
      `<button type="button" class="chip${t.index === index ? " on" : ""}" data-i="${t.index}">${esc(t.label)}</button>`).join("");
    ui.turns.querySelectorAll(".chip").forEach((btn) => btn.addEventListener("click", () => {
      scrubbed = true;
      paint(Number(btn.dataset.i));
    }));
    movePlayhead(ui, reading, snap);
    if (options.onIndex) options.onIndex(snap, scrubbed);
  }
  drawCharts(ui, reading, index);
  ui.slider.addEventListener("input", (e) => { scrubbed = true; paint(Number(e.target.value)); });
  root.querySelector(".year-prev").addEventListener("click", () => { scrubbed = true; paint(Math.max(0, index - 1)); });
  root.querySelector(".year-next").addEventListener("click", () => { scrubbed = true; paint(Math.min(n - 1, index + 1)); });
  ui.heat.addEventListener("click", (event) => {
    const svg = ui.heat.querySelector("svg");
    if (!svg) return;
    const rect = svg.getBoundingClientRect();
    const a = reading.snapshots[0].year;
    const b = reading.snapshots[reading.snapshots.length - 1].snapshot_end;
    const x = ((event.clientX - rect.left) / rect.width) * 720;
    if (x < 78) return;
    const year = a + ((x - 78) / (720 - 78 - 8)) * Math.max(1, b - a);
    let best = 0;
    let dist = Infinity;
    reading.snapshots.forEach((s, i) => {
      const dd = Math.abs((s.year + s.snapshot_end) / 2 - year);
      if (dd < dist) { dist = dd; best = i; }
    });
    scrubbed = true;
    paint(best);
  });
  paint(index);
  return { show: (i) => { scrubbed = true; paint(i); } };
}

function xOf(year, reading, x0, x1) {
  const a = reading.snapshots[0].year;
  const b = reading.snapshots[reading.snapshots.length - 1].snapshot_end;
  if (b === a) return (x0 + x1) / 2;
  return x0 + ((year - a) / (b - a)) * (x1 - x0);
}

function movePlayhead(ui, reading, snap) {
  const line = ui.line.querySelector(".ph");
  const heat = ui.heat.querySelector(".ph");
  if (line) {
    const x = xOf(snap.year, reading, 36, 712);
    line.setAttribute("x1", x.toFixed(1));
    line.setAttribute("x2", x.toFixed(1));
  }
  if (heat) {
    const a = reading.snapshots[0].year;
    const b = reading.snapshots[reading.snapshots.length - 1].snapshot_end;
    const x = 78 + ((snap.year - a) / Math.max(1, b - a)) * (720 - 78 - 8);
    heat.setAttribute("x1", x.toFixed(1));
    heat.setAttribute("x2", x.toFixed(1));
  }
}

function drawCharts(ui, reading, index) {
  const snaps = reading.snapshots;
  const means = snaps.map((s) => s.interplay.mean_value).filter((v) => v != null && isFinite(v));
  const y0 = Math.min(0, ...means);
  const y1 = Math.max(0, ...means);
  const padY = Math.max(1, (y1 - y0) * 0.08);
  const min = y0 - padY;
  const max = y1 + padY;
  const W = 720;
  const H = 168;
  const L = 36;
  const R = 8;
  const T = 12;
  const B = 22;
  const X = (year) => xOf(year, reading, L, W - R);
  const Y = (v) => T + (1 - (v - min) / (max - min)) * (H - T - B);
  let d = "";
  let pen = false;
  snaps.forEach((s, i) => {
    const v = s.interplay.mean_value;
    const broken = i && s.year > snaps[i - 1].snapshot_end + 1;
    if (v == null || broken) { pen = false; return; }
    d += (pen ? "L" : "M") + X(s.year).toFixed(1) + "," + Y(v).toFixed(1);
    pen = true;
  });
  const zero = Y(0);
  const x0 = X(snaps[index].year);
  ui.line.innerHTML = `<svg viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="Mean node value over time">
    <line x1="${L}" y1="${zero.toFixed(1)}" x2="${W - R}" y2="${zero.toFixed(1)}" stroke="rgba(23,28,22,.25)" stroke-dasharray="3 4"/>
    <path d="${d}" fill="none" stroke="#1B2A33" stroke-width="2" stroke-linejoin="round"/>
    <line class="ph" x1="${x0}" y1="${T}" x2="${x0}" y2="${H - B}" stroke="#C84C3E" stroke-width="1.5"/>
    <text x="4" y="${Y(max).toFixed(1)}" font-size="11" font-family="ui-monospace,Consolas,monospace" fill="#6B7480">${fmt(max)}</text>
    <text x="4" y="${(H - 6)}" font-size="11" font-family="ui-monospace,Consolas,monospace" fill="#6B7480">${snaps[0].year}</text>
    <text x="${W - 48}" y="${(H - 6)}" font-size="11" font-family="ui-monospace,Consolas,monospace" fill="#6B7480">${snaps[snaps.length - 1].year}</text>
  </svg>`;

  const rowH = 18;
  const labelW = 78;
  const top = 4;
  const heatH = top + NODES().length * rowH + 8;
  const a = snaps[0].year;
  const b = snaps[snaps.length - 1].snapshot_end;
  const span = Math.max(1, b - a);
  let cells = "";
  snaps.forEach((s) => {
    const x = labelW + ((s.year - a) / span) * (W - labelW - 8);
    const w = Math.max(1.2, ((s.snapshot_end - s.year + 1) / span) * (W - labelW - 8));
    s.nodes.forEach((node, ni) => {
      const y = top + ni * rowH;
      cells += `<rect x="${x.toFixed(2)}" y="${y}" width="${w.toFixed(2)}" height="${rowH - 2}" fill="${colourOf(node.value)}"><title>${esc(node.node)} ${esc(s.label)} ${node.value == null ? "missing" : fmt(node.value)}</title></rect>`;
    });
  });
  const hx = (labelW + ((snaps[index].year - a) / span) * (W - labelW - 8)).toFixed(1);
  const labels = NODES().map((name, i) => `<text x="0" y="${top + i * rowH + 13}" font-size="11" font-family="ui-monospace,Consolas,monospace" fill="#1B2A33">${name}</text>`).join("");
  ui.heat.innerHTML = `<svg viewBox="0 0 ${W} ${heatH}" width="100%" role="img" aria-label="Eight functions across the snapshots">
    ${labels}${cells}
    <line class="ph" x1="${hx}" y1="0" x2="${hx}" y2="${heatH}" stroke="#C84C3E" stroke-width="1.4"/>
  </svg>`;
}

function NODES() { return NL.NODES; }

function readSubject(name) {
  if (state.readings[name]) return state.readings[name];
  const pack = state.subjects[name];
  const reading = NL.interpret(pack.rows, NL.recordOptions(pack.published, CFG.junoLabel));
  state.readings[name] = reading;
  return reading;
}

function selectNation(name) {
  const reading = readSubject(name);
  if (!reading.ok) {
    $("journey").innerHTML = `<div class="problems"><h3>This subject could not be read</h3><ul>${reading.errors.map((e) => `<li>${esc(e.message)}</li>`).join("")}</ul></div>`;
    return;
  }
  $("nation-select").value = name;
  const first = reading.snapshots[0];
  const last = reading.snapshots[reading.snapshots.length - 1];
  noteRequest({
    route: "nation run-on-empty",
    entity_name: name,
    entity_type: "nation",
    snapshot_years: 1,
    start_year: first.year,
    snapshot_count: reading.snapshots.length,
    span_end: last.snapshot_end
  });
  return mountJourney($("journey"), reading, {
    onIndex: (snap) => {
      const hash = "#" + reading.subject.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "") + "-" + snap.year;
      if (location.hash !== hash) history.replaceState(null, "", hash);
    }
  });
}

function bootRecord(payload) {
  state.subjects = payload.subjects;
  let min = Infinity;
  let max = -Infinity;
  Object.keys(payload.subjects).forEach((name) => {
    Object.keys(payload.subjects[name].published).forEach((key) => {
      const v = payload.subjects[name].published[key];
      if (typeof v === "number" && isFinite(v)) { min = Math.min(min, v); max = Math.max(max, v); }
    });
  });
  if (isFinite(min) && isFinite(max)) state.colour = { min: min, max: max };
  const names = NL.sortedSubjects(payload.subjects);
  $("nation-select").innerHTML = names.map((n) => `<option>${esc(n)}</option>`).join("");
  const hints = $("juno-nations");
  if (hints) hints.innerHTML = names.map((n) => `<option value="${esc(n)}"></option>`).join("");
  $("record-source").innerHTML = `Scores from <a href="${esc(CFG.junoFile)}">${esc(CFG.junoLabel)}</a>. This view uses that file only.`;
  let name = names.includes("Russia") ? "Russia" : names[0];
  let year = null;
  const hash = decodeURIComponent(location.hash.replace(/^#/, ""));
  const m = /^([a-z0-9-]+)-(\d{3,4})$/.exec(hash);
  if (m) {
    const found = names.find((n) => n.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "") === m[1]);
    if (found) { name = found; year = Number(m[2]); }
  }
  const view = selectNation(name);
  if (year != null && view) {
    const at = readSubject(name).snapshots.findIndex((s) => s.year === year);
    if (at >= 0) view.show(at);
  }
}

function problems(el, list) {
  if (!list || !list.length) { el.innerHTML = ""; return; }
  el.innerHTML = `<div class="problems" role="alert"><ul>${list.map((e) => `<li>${esc(e.message || e)}</li>`).join("")}</ul></div>`;
}

function identifierOf(id, country, sector) {
  const parts = [id, country, sector].map((s) => String(s || "").trim()).filter(Boolean);
  return parts.length ? parts.join("; ") : "none supplied";
}

function wireCount(prefix, yearMin, yearMax) {
  const preview = $(prefix + "-preview");
  const refresh = () => {
    const scale = Number($(prefix + "-scale").value);
    const start = Number($(prefix + "-start").value);
    const count = Number($(prefix + "-count").value);
    const fit = PR.maxFit(start, scale, yearMin, yearMax);
    const cap = CFG.maxSnapshots == null ? fit : Math.min(fit, CFG.maxSnapshots);
    $(prefix + "-count").max = String(Math.max(CFG.minSnapshots, cap));
    const plan = PR.planSnapshots({
      startYear: start, count: count, snapshotYears: scale,
      yearMin: yearMin, yearMax: yearMax, minSnapshots: CFG.minSnapshots, maxSnapshots: CFG.maxSnapshots
    });
    if (!plan.ok) {
      preview.textContent = plan.errors.map((e) => e.message).join(" ");
      return null;
    }
    const batches = Math.ceil(plan.snapshots.length / CFG.promptBatch);
    const head = plan.snapshots.slice(0, 3).map((s) => s.label).join(", ");
    const tail = plan.snapshots[plan.snapshots.length - 1].label;
    preview.textContent = plan.snapshots.length > 4
      ? head + ", … " + tail + ". " + plan.count + " snapshots, " + batches + (batches === 1 ? " prompt." : " prompts of up to 10.")
      : plan.snapshots.map((s) => s.label).join(", ") + ". " + batches + " prompt.";
    return plan;
  };
  [prefix + "-scale", prefix + "-start", prefix + "-count"].forEach((id) => $(id).addEventListener("input", refresh));
  refresh();
  return refresh;
}

function renderPromptSet(box, built) {
  box.innerHTML = built.prompts.map((prompt) => `
    <details class="prompt-box" ${prompt.index === 0 ? "open" : ""}>
      <summary>Prompt ${prompt.index + 1} of ${prompt.total}: ${esc(prompt.snapshots[0].label)} to ${esc(prompt.snapshots[prompt.snapshots.length - 1].label)}</summary>
      <div class="btn-row"><button type="button" class="btn btn-secondary" data-copy="${prompt.index}">Copy prompt</button></div>
      <pre class="prompt-view" id="prompt-text-${box.id}-${prompt.index}">${esc(prompt.text)}</pre>
      <label class="f"><span class="lab">Paste the reply</span>
        <textarea class="code" data-paste="${prompt.index}" placeholder="CSV, or CSV and run record."></textarea>
      </label>
      <div data-err="${prompt.index}"></div>
    </details>`).join("");
  box.querySelectorAll("[data-copy]").forEach((btn) => btn.addEventListener("click", async () => {
    const text = built.prompts[Number(btn.dataset.copy)].text;
    try { await navigator.clipboard.writeText(text); btn.textContent = "Copied"; }
    catch { btn.textContent = "Select the prompt and copy"; }
    setTimeout(() => { btn.textContent = "Copy prompt"; }, 1500);
  }));
}

function watchPastes(box, built, readingEl, errEl, meta) {
  const got = built.prompts.map(() => null);
  const models = built.prompts.map(() => null);
  const records = built.prompts.map(() => null);
  const check = () => {
    let waiting = false;
    built.prompts.forEach((prompt, i) => {
      const area = box.querySelector(`[data-paste="${i}"]`);
      const slot = box.querySelector(`[data-err="${i}"]`);
      if (!area.value.trim()) { got[i] = null; waiting = true; slot.innerHTML = ""; return; }
      const parsed = PR.parseReply(area.value);
      if (!parsed.ok) { got[i] = null; waiting = true; problems(slot, parsed.errors); return; }
      const part = PR.stitchSnapshots([parsed.rows], { snapshots: prompt.snapshots });
      if (!part.ok) { got[i] = null; waiting = true; problems(slot, part.errors); return; }
      got[i] = parsed.rows;
      models[i] = parsed.model;
      records[i] = parsed.runRecord;
      slot.innerHTML = "";
    });
    if (waiting || got.some((g) => !g)) { readingEl.innerHTML = ""; return; }
    const whole = PR.stitchSnapshots(got, built.plan);
    if (!whole.ok) { problems(errEl, whole.errors); return; }
    errEl.innerHTML = "";
    const named = models.filter(Boolean);
    const unique = [...new Set(named)];
    const typed = meta.modelField.value.trim();
    const model = unique.length ? unique.join("; ") : typed || "not named";
    const reading = NL.interpret(whole.rows, {
      gaps: "reject",
      enforceWindow: true,
      yearMin: meta.yearMin,
      yearMax: meta.yearMax,
      minSnapshots: CFG.minSnapshots,
      maxSnapshots: CFG.maxSnapshots,
      requireAllNodes: true,
      integerScores: true,
      valueMode: "computed",
      origin: meta.origin,
      sourceLabel: "Visitor-supplied scores. Model: " + model + "."
    });
    if (!reading.ok) { problems(errEl, reading.errors); return; }
    if (reading.subject.toLowerCase() !== meta.subject.toLowerCase()) {
      problems(errEl, [{ message: "The reply names " + reading.subject + ". The prompt asked for " + meta.subject + ". The page has not merged them." }]);
      return;
    }
    const kept = records.filter(Boolean).map(esc).join("<hr>");
    readingEl.innerHTML = `
      <p class="banner">Visitor-supplied scores for ${esc(meta.subject)}. Model: ${esc(model)}. ${esc(meta.apart)}</p>
      <div class="visitor-journey"></div>
      ${kept ? `<details class="prompt-box"><summary>Run record</summary><pre class="prompt-view">${kept}</pre></details>` : ""}`;
    mountJourney(readingEl.querySelector(".visitor-journey"), reading);
  };
  box.querySelectorAll("[data-paste]").forEach((area) => area.addEventListener("input", check));
}

function generate(prefix, meta) {
  const errEl = $(prefix + "-error");
  const sources = $(prefix + "-sources").value.trim();
  if (!sources) {
    problems(errEl, [{ message: "Add a public source list before writing the prompt. The scorer stops when that list is missing." }]);
    return;
  }
  if (!state.template) {
    problems(errEl, [{ message: "The scorer template did not load. Nothing has been substituted." }]);
    return;
  }
  const plan = PR.planSnapshots({
    startYear: Number($(prefix + "-start").value),
    count: Number($(prefix + "-count").value),
    snapshotYears: Number($(prefix + "-scale").value),
    yearMin: meta.yearMin,
    yearMax: meta.yearMax,
    minSnapshots: CFG.minSnapshots,
    maxSnapshots: CFG.maxSnapshots
  });
  if (!plan.ok) { problems(errEl, plan.errors); return; }
  const batches = Math.ceil(plan.snapshots.length / CFG.promptBatch);
  const built = PR.buildPrompts({
    template: state.template,
    templateVersion: CFG.templateVersion,
    plan: plan,
    sessions: Array.from({ length: batches }, sessionCode),
    batchSize: CFG.promptBatch,
    subject: meta.subject,
    subjectType: meta.subjectType,
    identifier: meta.identifier,
    question: $(prefix + "-question").value.trim() || CFG.defaultQuestion,
    protocolRef: CFG.protocolRef,
    publicSources: sources,
    gloss: meta.gloss || ""
  });
  if (!built.ok) { problems(errEl, built.errors); return; }
  errEl.innerHTML = "";
  noteRequest({
    route: meta.route,
    entity_name: meta.subject,
    entity_type: meta.entityType,
    country: meta.country || null,
    sector: meta.sector || null,
    snapshot_years: plan.snapshotYears,
    start_year: plan.snapshots[0].year,
    snapshot_count: plan.count,
    span_end: plan.snapshots[plan.snapshots.length - 1].snapshot_end
  });
  const box = $(prefix + "-prompts");
  renderPromptSet(box, built);
  watchPastes(box, built, $(prefix + "-reading"), errEl, {
    subject: meta.subject,
    modelField: $(prefix + "-model"),
    yearMin: meta.yearMin,
    yearMax: meta.yearMax,
    origin: meta.origin,
    apart: meta.apart
  });
}

function setupScoreForms() {
  $("score-question").value = CFG.defaultQuestion;
  $("org-question").value = CFG.defaultQuestion;
  $("score-sources").value = CFG.sourceDefaults.Nation;
  $("org-sources").value = CFG.sourceDefaults.Corporation;
  $("score-start").value = "2001";
  $("org-start").value = "1970";
  $("score-count").value = "10";
  $("org-count").value = "10";
  const refreshScore = wireCount("score", CFG.nationYearMin, CFG.nationYearMax);
  const refreshOrg = wireCount("org", CFG.orgYearMin, CFG.orgYearMax);
  $("org-type").addEventListener("change", () => {
    if (!state.sourceDirty.org) {
      $("org-sources").value = CFG.sourceDefaults[$("org-type").value] || "";
      refreshOrg();
    }
  });
  $("score-sources").addEventListener("input", () => { state.sourceDirty.score = true; });
  $("org-sources").addEventListener("input", () => { state.sourceDirty.org = true; });
  $("btn-score").addEventListener("click", () => {
    const name = PR.sanitiseSubject($("score-nation").value);
    if (!name) { problems($("score-error"), [{ message: "Name the nation." }]); return; }
    $("score-nation").value = name;
    refreshScore();
    generate("score", {
      subject: name,
      subjectType: "Nation",
      entityType: "nation",
      identifier: identifierOf($("score-id").value, "", ""),
      route: "nation prompt",
      yearMin: CFG.nationYearMin,
      yearMax: CFG.nationYearMax,
      origin: "model",
      apart: "Not from the JUNO v3 record, and not mixed with it.",
      gloss: ""
    });
  });
  $("btn-org").addEventListener("click", () => {
    const name = PR.sanitiseSubject($("org-name").value);
    $("org-name").value = name;
    const type = $("org-type").value;
    if (!name) { problems($("org-error"), [{ message: "Name the organisation." }]); return; }
    refreshOrg();
    generate("org", {
      subject: name,
      subjectType: type,
      entityType: type,
      identifier: identifierOf($("org-id").value, $("org-country").value, $("org-sector").value),
      country: $("org-country").value.trim(),
      sector: $("org-sector").value.trim(),
      route: "organisation prompt",
      yearMin: CFG.orgYearMin,
      yearMax: CFG.orgYearMax,
      origin: "model",
      apart: "Not from the JUNO v3 record, and not mixed with it.",
      gloss: CFG.orgGlosses[type] || ""
    });
  });
}

function setupUpload() {
  $("btn-template").addEventListener("click", () => {
    const blob = new Blob([PR.templateCsv()], { type: "text/csv" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "nations-lens-template.csv";
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  });
  $("upload-file").addEventListener("change", () => {
    const file = $("upload-file").files && $("upload-file").files[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => { $("upload-paste").value = String(reader.result || ""); };
    reader.readAsText(file);
  });
  $("btn-upload").addEventListener("click", () => {
    const errEl = $("upload-error");
    const parsed = PR.parseReply($("upload-paste").value);
    if (!parsed.ok) { problems(errEl, parsed.errors); return; }
    const type = $("upload-type").value;
    const nation = type === "nation";
    const reading = NL.interpret(parsed.rows, {
      gaps: "reject",
      enforceWindow: true,
      yearMin: nation ? CFG.nationYearMin : CFG.orgYearMin,
      yearMax: nation ? CFG.nationYearMax : CFG.orgYearMax,
      minSnapshots: CFG.minSnapshots,
      maxSnapshots: CFG.maxSnapshots,
      requireAllNodes: true,
      integerScores: true,
      valueMode: "computed",
      origin: "upload",
      sourceLabel: "Visitor-supplied scores from your file."
    });
    if (!reading.ok) { problems(errEl, reading.errors); return; }
    errEl.innerHTML = "";
    const first = reading.snapshots[0];
    const last = reading.snapshots[reading.snapshots.length - 1];
    noteRequest({
      route: "own scores upload",
      entity_name: reading.subject,
      entity_type: type === "nation" ? "nation" : type,
      snapshot_years: reading.snapshot_years,
      start_year: first.year,
      snapshot_count: reading.snapshots.length,
      span_end: last.snapshot_end
    });
    const model = parsed.model || $("upload-model").value.trim() || "not named";
    $("upload-reading").innerHTML = `
      <p class="banner">Visitor-supplied scores for ${esc(reading.subject)}. Model: ${esc(model)}. Not from the JUNO v3 record, and not mixed with it.</p>
      <div class="visitor-journey"></div>
      ${parsed.runRecord ? `<details class="prompt-box"><summary>Run record</summary><pre class="prompt-view">${esc(parsed.runRecord)}</pre></details>` : ""}`;
    mountJourney($("upload-reading").querySelector(".visitor-journey"), reading);
  });
}

async function boot() {
  setupScoreForms();
  setupUpload();
  $("btn-surprise").addEventListener("click", () => {
    const names = Object.keys(state.subjects || {});
    if (!names.length) return;
    let pick = names[Math.floor(Math.random() * names.length)];
    if (pick === $("nation-select").value && names.length > 1) {
      pick = names[(names.indexOf(pick) + 1) % names.length];
    }
    selectNation(pick);
  });
  $("nation-select").addEventListener("change", () => {
    selectNation($("nation-select").value);
  });
  try {
    const [csvRes, templateRes] = await Promise.all([
      fetch(CFG.junoFile),
      fetch(CFG.templateFile)
    ]);
    if (!templateRes.ok) throw new Error("template");
    state.template = await templateRes.text();
    if (!csvRes.ok) throw new Error("record");
    const csv = await csvRes.text();
    bootRecord(NL.junoCsvToRows(csv));
  } catch (e) {
    if (!state.template) {
      $("journey").innerHTML = `<div class="problems"><h3>The page could not load</h3><ul><li>The record file or the scorer template did not load. Nothing has been substituted.</li></ul></div>`;
    } else if (e && e.message === "record") {
      $("journey").innerHTML = `<div class="problems"><h3>The record did not load</h3><ul><li>JUNO v3 could not be read. You can still score a subject below. Nothing has been substituted.</li></ul></div>`;
    } else {
      $("journey").innerHTML = `<div class="problems"><h3>The record could not be read</h3><ul><li>${esc(e.message || "Unknown error")}</li></ul></div>`;
    }
  }
}

boot();
