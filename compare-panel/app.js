/* Compare and Panel: page logic.
   All numbers come from ComparePanel (data.js), which takes them from the shared
   kernel (core/juno-v12.js) applied to the shared panel (core/data/cams-panel-48.json).
   This file only draws. Charts are plain SVG, so the page needs no outside library. */
(function () {
  "use strict";
  const CP = window.ComparePanel, JUNO = window.JUNO;
  const COL_A = "#1c8c99", COL_B = "#cc7a1f", INK = "#1b2a33", GRID = "rgba(90,110,120,0.16)";
  const SVGNS = "http://www.w3.org/2000/svg";
  const fmt = (v, d) => (v === null || v === undefined || !Number.isFinite(v)) ? "—" : v.toFixed(d);
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const $ = (id) => document.getElementById(id);

  let D = null, SCALE = null, HISTORY = null;
  const state = {
    view: "compare", a: "Australia", b: "Argentina",
    years: [], idx: 0, playing: false, speed: 1,
    pYear: 2026, pMode: "latest", sortKey: "regime", sortAsc: true,
  };

  /* ---------------- small SVG helpers ---------------- */
  function el(name, attrs, parent) {
    const n = document.createElementNS(SVGNS, name);
    for (const [k, v] of Object.entries(attrs || {})) n.setAttribute(k, v);
    if (parent) parent.appendChild(n);
    return n;
  }
  function svg(w, h) { return el("svg", { viewBox: `0 0 ${w} ${h}`, preserveAspectRatio: "xMidYMid meet", role: "img" }); }
  function niceTicks(lo, hi, n) {
    const span = hi - lo || 1, raw = span / n, mag = Math.pow(10, Math.floor(Math.log10(raw)));
    const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => span / s <= n) || 10 * mag;
    const out = [];
    for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(+v.toFixed(10));
    return out;
  }
  /* Path that breaks across a gap of more than five years, so a missing stretch is never drawn as a line. */
  function pathFor(points, x, y) {
    let d = "", prev = null;
    for (const p of points) {
      d += (prev === null || p.x - prev > 5 ? "M" : "L") + x(p.x).toFixed(1) + "," + y(p.y).toFixed(1);
      prev = p.x;
    }
    return d;
  }

  /* Line chart over calendar years. series: [{ color, points:[{x,y}], label }] */
  function lineChart(container, opts) {
    const W = 560, H = opts.height || 190, m = { l: 44, r: 10, t: 8, b: 22 };
    const s = svg(W, H);
    if (opts.title) el("title", {}, s).textContent = opts.title;
    const pts = opts.series.flatMap((x) => x.points);
    if (!pts.length) { container.replaceChildren(); container.textContent = "No years to show."; return; }
    const xLo = opts.xMin, xHi = opts.xMax;
    let yLo = Math.min(...pts.map((p) => p.y), ...(opts.refs || []).map((r) => r.y));
    let yHi = Math.max(...pts.map((p) => p.y), ...(opts.refs || []).map((r) => r.y));
    if (opts.zeroLine) { yLo = Math.min(yLo, 0); yHi = Math.max(yHi, 0); }
    const pad = (yHi - yLo) * 0.08 || 0.5; yLo -= pad; yHi += pad;
    const x = (v) => m.l + (v - xLo) / (xHi - xLo || 1) * (W - m.l - m.r);
    const y = (v) => H - m.b - (v - yLo) / (yHi - yLo) * (H - m.t - m.b);
    for (const t of niceTicks(yLo, yHi, 4)) {
      el("line", { x1: m.l, x2: W - m.r, y1: y(t), y2: y(t), stroke: GRID }, s);
      el("text", { x: m.l - 5, y: y(t) + 3, "text-anchor": "end" }, s).textContent = Math.abs(t) < 1e-9 ? "0" : String(t);
    }
    for (const t of niceTicks(xLo, xHi, 6)) {
      el("text", { x: x(t), y: H - 6, "text-anchor": "middle" }, s).textContent = String(Math.round(t));
    }
    if (opts.zeroLine) el("line", { x1: m.l, x2: W - m.r, y1: y(0), y2: y(0), stroke: "#8a7e63", "stroke-width": 1 }, s);
    for (const r of opts.refs || []) {
      el("line", { x1: m.l, x2: W - m.r, y1: y(r.y), y2: y(r.y), stroke: "#8a7e63", "stroke-dasharray": "2 3" }, s);
      el("text", { x: W - m.r - 2, y: y(r.y) - 3, "text-anchor": "end" }, s).textContent = r.label;
    }
    for (const ser of opts.series) {
      if (!ser.points.length) continue;
      el("path", { d: pathFor(ser.points, x, y), fill: "none", stroke: ser.color, "stroke-width": 1.8, "stroke-linejoin": "round" }, s);
      // Mark every scored year when the record is not annual, so sampling is visible.
      const span = ser.points[ser.points.length - 1].x - ser.points[0].x + 1;
      if (ser.points.length < span * 0.6) for (const p of ser.points) el("circle", { cx: x(p.x), cy: y(p.y), r: 1.8, fill: ser.color }, s);
    }
    if (opts.year !== undefined && opts.year >= xLo && opts.year <= xHi) {
      el("line", { x1: x(opts.year), x2: x(opts.year), y1: m.t, y2: H - m.b, stroke: "rgba(27,42,51,.45)", "stroke-dasharray": "4 3" }, s);
      for (const ser of opts.series) {
        const p = ser.points.find((q) => q.x === opts.year);
        if (p) el("circle", { cx: x(p.x), cy: y(p.y), r: 4, fill: "#fff", stroke: ser.color, "stroke-width": 2 }, s);
      }
    }
    container.replaceChildren(s);
  }

  /* ---------------- compare view ---------------- */
  function socA() { return D.societies[state.a]; }
  function socB() { return D.societies[state.b]; }
  function year() { return state.years[state.idx]; }

  function rebuildYears(keepYear) {
    const set = new Set([...socA().years, ...socB().years]);
    state.years = [...set].sort((x, y) => x - y);
    const target = keepYear !== undefined ? keepYear : state.years[state.years.length - 1];
    state.idx = nearestIndex(state.years, target);
    const sl = $("yearSlider");
    sl.max = String(state.years.length - 1);
    $("yearInput").min = state.years[0]; $("yearInput").max = state.years[state.years.length - 1];
  }
  function nearestIndex(list, y) {
    let best = 0;
    for (let i = 0; i < list.length; i++) if (Math.abs(list[i] - y) < Math.abs(list[best] - y)) best = i;
    return best;
  }

  function card(s, color, y) {
    const k = CP.indexOf(s, y);
    if (k < 0) {
      const before = s.years.filter((v) => v < y).pop(), after = s.years.find((v) => v > y);
      const near = [before, after].filter((v) => v !== undefined).join(" and ");
      return `<div class="card-head"><h2>${esc(s.name)}</h2><span class="yr">${y}</span></div>
        <div class="verdict-row"><span class="verdict none">No score</span><span class="basin-tag">&nbsp;</span></div>
        <p class="card-note">No score for ${y}. ${near ? `Nearest scored years: ${near}.` : ""} Nothing is filled in.</p>
        <div class="metrics">${CP.METRIC_KEYS.map((key) => `<div class="metric"><div class="k">${CP.METRICS[key].label} ${esc(CP.METRICS[key].name.toLowerCase())}</div><div class="v">—</div></div>`).join("")}</div>`;
    }
    const regime = s.regime[k], vi = s.V[k];
    const weakest = D.nodes[vi.indexOf(Math.min(...vi))];
    const warn = { Vmin: s.Vmin[k] < 4, smin: s.smin[k] < -0.65, Bbar: s.Bbar[k] < 0.2 };
    return `<div class="card-head"><h2 style="color:${color}">${esc(s.name)}</h2><span class="yr">${y}</span></div>
      <div class="verdict-row">
        <span class="verdict" style="background:${CP.REGIME_COLOR[regime]}" title="JUNO v1.2-Final regime">${esc(regime)}</span>
        <span class="basin-tag">basin <span class="basin" title="Reference Library basin reading, a secondary label">${esc(s.basin[k])}</span></span>
      </div>
      <p class="card-note">Weakest node: ${esc(weakest)} (V ${fmt(s.Vmin[k], 2)}). Source: ${esc(sourceLabel(s.source))}.</p>
      <div class="metrics">${CP.METRIC_KEYS.map((key) => `<div class="metric"><div class="k">${CP.METRICS[key].label} ${esc(CP.METRICS[key].name.toLowerCase())}</div><div class="v${warn[key] ? " warn" : ""}">${fmt(s[key][k], CP.METRICS[key].digits)}</div></div>`).join("")}</div>`;
  }
  function sourceLabel(src) {
    if (!src) return "shared panel";
    if (src.kind === "unified") return "JUNO unified panel";
    if (src.kind === "annual-ens") return "annual ENS file";
    if (src.kind === "annual-ensemble") return "five-pass annual ensemble";
    if (src.kind === "claude-m5n") return "Claude-only five-pass run (companion panel)";
    return src.kind;
  }

  function ribbon(s, color, xLo, xHi, y) {
    const W = 1000, H = 26;
    const node = svg(W, H);
    node.classList.add("ribbon");
    node.setAttribute("tabindex", "0");
    node.setAttribute("aria-label", `${s.name}: regime by year. Click to choose a year.`);
    const x = (v) => (v - xLo) / (xHi - xLo + 1) * W, w = W / (xHi - xLo + 1);
    el("rect", { x: 0, y: 0, width: W, height: H, fill: "#fafaf7", stroke: "#e7dfc9" }, node);
    // Run-length: one rectangle per stretch of consecutive scored years with the same regime.
    let k = 0;
    while (k < s.years.length) {
      let j = k;
      while (j + 1 < s.years.length && s.years[j + 1] === s.years[j] + 1 && s.regime[j + 1] === s.regime[k]) j++;
      const r = el("rect", { x: x(s.years[k]), y: 3, width: Math.max(w * (s.years[j] - s.years[k] + 1), 1), height: H - 6, fill: CP.REGIME_COLOR[s.regime[k]] }, node);
      el("title", {}, r).textContent = `${s.name} ${s.years[k]}${j > k ? "–" + s.years[j] : ""}: ${s.regime[k]}`;
      k = j + 1;
    }
    if (y >= xLo && y <= xHi) el("rect", { x: x(y) - 1, y: 0, width: Math.max(w, 2) + 2, height: H, fill: "none", stroke: INK, "stroke-width": 2 }, node);
    node.addEventListener("click", (e) => {
      const r = node.getBoundingClientRect();
      const yr = Math.round(xLo + (e.clientX - r.left) / r.width * (xHi - xLo + 1) - 0.5);
      goToYear(yr);
    });
    node.addEventListener("keydown", (e) => {
      if (e.key === "ArrowLeft") { step(-1); e.preventDefault(); }
      if (e.key === "ArrowRight") { step(1); e.preventDefault(); }
    });
    return node;
  }

  function renderRibbons() {
    const a = socA(), b = socB(), y = year();
    const xLo = state.years[0], xHi = state.years[state.years.length - 1];
    const wrap = $("ribbons");
    wrap.replaceChildren();
    for (const [s, color] of [[a, COL_A], [b, COL_B]]) {
      const row = document.createElement("div");
      row.className = "ribbon-row";
      row.innerHTML = `<span class="name" style="color:${color}">${esc(s.name)}</span>`;
      row.appendChild(ribbon(s, color, xLo, xHi, y));
      wrap.appendChild(row);
    }
    const axis = document.createElement("div");
    axis.className = "ribbon-row axis-row";
    axis.innerHTML = "<span></span>";
    const ax = svg(1000, 18);
    for (const t of niceTicks(xLo, xHi, 10)) {
      const px = (t - xLo + 0.5) / (xHi - xLo + 1) * 1000;
      el("text", { x: px, y: 12, "text-anchor": "middle", style: "font-size:11px" }, ax).textContent = String(t);
    }
    axis.appendChild(ax);
    wrap.appendChild(axis);
  }

  const CHARTS = [
    { key: "Vbar", title: "V̄  mean node value", refs: [{ y: 10, label: "10" }, { y: 4, label: "4" }] },
    { key: "Vmin", title: "V_min  weakest node", refs: [{ y: 4, label: "4 (node failure)" }] },
    { key: "smin", title: "s_min  lowest cognitive activation", refs: [{ y: -0.65, label: "−0.65 (Phantom II)" }] },
    { key: "Bbar", title: "B̄  mean bond strength", refs: [{ y: 0.28, label: "0.28" }, { y: 0.2, label: "0.20" }] },
    { key: "lambda2", title: "λ₂  algebraic connectivity (diagnostic, not a classifier input)", refs: [] },
  ];
  function seriesPoints(s, key) { return s.years.map((yy, k) => ({ x: yy, y: s[key][k] })); }
  function renderCharts() {
    const a = socA(), b = socB(), y = year();
    const box = $("charts");
    if (box.children.length !== CHARTS.length) {
      box.replaceChildren(...CHARTS.map((c) => {
        const d = document.createElement("div");
        d.className = "chart";
        const h = document.createElement("h3");
        h.textContent = c.title;
        d.appendChild(h);
        d.appendChild(document.createElement("div"));
        return d;
      }));
    }
    CHARTS.forEach((c, i) => lineChart(box.children[i].lastElementChild, {
      title: c.title, xMin: state.years[0], xMax: state.years[state.years.length - 1], year: y, refs: c.refs,
      series: [{ color: COL_A, points: seriesPoints(a, c.key) }, { color: COL_B, points: seriesPoints(b, c.key) }],
    }));
  }

  function renderNodeBars() {
    const a = socA(), b = socB(), y = year();
    $("nodeYear").textContent = String(y);
    const ka = CP.indexOf(a, y), kb = CP.indexOf(b, y);
    const box = $("nodeBars");
    if (ka < 0 && kb < 0) { box.innerHTML = `<p class="empty">Neither society has a score for ${y}.</p>`; return; }
    const vals = [ka >= 0 ? a.V[ka] : [], kb >= 0 ? b.V[kb] : []].flat();
    const lo = Math.min(0, ...vals), hi = Math.max(4, ...vals);
    const W = 560, rowH = 26, m = { l: 74, r: 40, t: 6, b: 18 }, H = m.t + m.b + rowH * D.nodes.length;
    const s = svg(W, H);
    const x = (v) => m.l + (v - lo) / (hi - lo || 1) * (W - m.l - m.r);
    for (const t of niceTicks(lo, hi, 6)) {
      el("line", { x1: x(t), x2: x(t), y1: m.t, y2: H - m.b, stroke: GRID }, s);
      el("text", { x: x(t), y: H - 5, "text-anchor": "middle" }, s).textContent = String(t);
    }
    el("line", { x1: x(4), x2: x(4), y1: m.t, y2: H - m.b, stroke: "#8a7e63", "stroke-dasharray": "2 3" }, s);
    el("line", { x1: x(0), x2: x(0), y1: m.t, y2: H - m.b, stroke: "#8a7e63" }, s);
    D.nodes.forEach((n, i) => {
      const yy = m.t + i * rowH;
      el("text", { x: m.l - 6, y: yy + rowH / 2 + 3, "text-anchor": "end", style: "font-size:11px;fill:#1b2a33" }, s).textContent = n;
      [[ka, a, COL_A, 3], [kb, b, COL_B, 13]].forEach(([k, soc, color, off]) => {
        if (k < 0) return;
        const v = soc.V[k][i];
        const r = el("rect", { x: Math.min(x(0), x(v)), y: yy + off, width: Math.max(Math.abs(x(v) - x(0)), 1), height: 9, fill: color, rx: 2 }, s);
        el("title", {}, r).textContent = `${soc.name} ${n}: V ${v.toFixed(2)}`;
        el("text", { x: Math.max(x(0), x(v)) + 4, y: yy + off + 8, style: "font-size:9.5px" }, s).textContent = v.toFixed(1);
      });
    });
    box.replaceChildren(s);
  }

  function renderDivergence() {
    const a = socA(), b = socB();
    const d = CP.divergence(a, b, "Vbar");
    $("divSub").textContent = `V̄ of ${a.name} minus V̄ of ${b.name}, over the ${d.length} years both have a score. Above zero, ${a.name} reads higher.`;
    if (!d.length) { $("divChart").innerHTML = `<p class="empty">${esc(a.name)} and ${esc(b.name)} share no scored year.</p>`; return; }
    lineChart($("divChart"), {
      title: "Gap in V̄", xMin: d[0].year, xMax: d[d.length - 1].year, year: year(), zeroLine: true, height: 230,
      series: [{ color: "#2f6f7d", points: d.map((p) => ({ x: p.year, y: p.value })) }],
    });
  }

  function renderEvents() {
    for (const [s, list, head] of [[socA(), "evA", "evHeadA"], [socB(), "evB", "evHeadB"]]) {
      const ev = CP.regimeChanges(s);
      $(head).textContent = `${s.name}: ${ev.length} change${ev.length === 1 ? "" : "s"}`;
      const ol = $(list);
      if (!ev.length) { ol.innerHTML = `<li class="empty">One regime across the whole record (${esc(s.regime[0])}).</li>`; continue; }
      ol.innerHTML = ev.slice().reverse().map((e) =>
        `<li><button type="button" data-year="${e.year}">${e.year}</button>
          <span class="dot" style="background:${CP.REGIME_COLOR[e.from]}"></span>${esc(e.from)} → <span class="dot" style="background:${CP.REGIME_COLOR[e.to]}"></span><strong>${esc(e.to)}</strong>${e.gap > 1 ? ` <span class="dist">after a ${e.gap}-year gap</span>` : ""}</li>`).join("");
    }
  }

  function renderAnalogues() {
    const y = year();
    for (const [s, list, head] of [[socA(), "anA", "anHeadA"], [socB(), "anB", "anHeadB"]]) {
      $(head).textContent = `${s.name} in ${y}`;
      const ol = $(list);
      if (CP.indexOf(s, y) < 0) { ol.innerHTML = `<li class="empty">No score for ${y}.</li>`; continue; }
      const an = CP.analogues(D, s.name, y, 5, SCALE);
      ol.innerHTML = an.map((p) =>
        `<li><button type="button" data-soc="${esc(p.society)}" data-year="${p.year}" title="Compare ${esc(p.society)} ${p.year} as Society B">${p.year}</button>
          <span class="dot" style="background:${CP.REGIME_COLOR[p.regime]}"></span>${esc(p.society)} <span class="dist">distance ${p.distance.toFixed(2)}</span></li>`).join("");
    }
  }

  function renderYearControls() {
    const y = year();
    $("yearSlider").value = String(state.idx);
    $("yearInput").value = String(y);
    const has = [socA(), socB()].filter((s) => CP.indexOf(s, y) >= 0).length;
    $("yearNote").textContent = has === 2 ? "Both societies have a score" : "Only one society has a score";
  }

  function renderCompare(full) {
    const y = year();
    renderYearControls();
    $("cardA").innerHTML = card(socA(), COL_A, y);
    $("cardB").innerHTML = card(socB(), COL_B, y);
    renderRibbons();
    renderCharts();
    renderNodeBars();
    renderAnalogues();
    if (full) { renderDivergence(); renderEvents(); }
    else updateDivergenceYear();
    writeUrl();
  }
  function updateDivergenceYear() { renderDivergence(); }

  function goToYear(y) {
    state.idx = nearestIndex(state.years, y);
    renderCompare(false);
  }
  function step(d) {
    state.idx = Math.max(0, Math.min(state.years.length - 1, state.idx + d));
    renderCompare(false);
  }
  function setSocieties(a, b, keepYear) {
    state.a = a; state.b = b;
    $("selA").value = a; $("selB").value = b;
    rebuildYears(keepYear !== undefined ? keepYear : year());
    renderCompare(true);
  }

  /* ---------------- playback ---------------- */
  let raf = null, lastT = 0;
  function tick(t) {
    if (!state.playing) return;
    // Normal speed sweeps the shared years in about a minute, never faster than 250 ms a step.
    const interval = Math.max(250, 60000 / state.years.length) / (state.speed || 1);
    if (t - lastT > interval) {
      lastT = t;
      if (state.idx >= state.years.length - 1) { togglePlay(false); return; }
      step(1);
    }
    raf = requestAnimationFrame(tick);
  }
  function togglePlay(force) {
    state.playing = force !== undefined ? force : !state.playing;
    const btn = $("playBtn");
    btn.classList.toggle("playing", state.playing);
    btn.setAttribute("aria-pressed", state.playing ? "true" : "false");
    const label = state.playing ? "Pause playback" : "Play through the years";
    btn.title = label; btn.setAttribute("aria-label", label);
    $("playText").textContent = state.playing ? "Pause" : "Play";
    btn.querySelector(".ic-play").hidden = state.playing;
    btn.querySelector(".ic-pause").hidden = !state.playing;
    if (state.playing) {
      if (state.idx >= state.years.length - 1) { state.idx = 0; renderCompare(false); }
      lastT = 0; raf = requestAnimationFrame(tick);
    } else if (raf) cancelAnimationFrame(raf);
  }

  /* ---------------- panel view ---------------- */
  function panelRows() {
    if (state.pMode === "year") return CP.panelAtYear(D, state.pYear);
    // Latest score at or before the panel year, for each society; the year is shown in the row.
    const rows = [], missing = [];
    for (const name of D.names) {
      const s = D.societies[name];
      let k = -1;
      for (let j = 0; j < s.years.length; j++) if (s.years[j] <= state.pYear) k = j;
      if (k < 0) { missing.push(name); continue; }
      const row = { society: name, year: s.years[k], regime: s.regime[k], basin: s.basin[k] };
      for (const key of CP.METRIC_KEYS) row[key] = s[key][k];
      rows.push(row);
    }
    const counts = Object.fromEntries(CP.REGIME_ORDER.map((r) => [r, 0]));
    for (const r of rows) counts[r.regime]++;
    return { year: state.pYear, rows, missing, counts };
  }

  function renderPanel() {
    const P = panelRows();
    $("pYearSlider").value = String(state.pYear);
    $("pYearInput").value = String(state.pYear);
    const latest = state.pMode === "latest";
    $("pYearNote").textContent = latest ? `Latest score at or before ${state.pYear}` : `Scores dated ${state.pYear} only`;
    $("countsTitle").textContent = `Regimes: ${P.rows.length} of ${D.names.length} societies`;
    const total = P.rows.length || 1;
    $("countBar").innerHTML = CP.REGIME_ORDER.filter((r) => P.counts[r]).map((r) =>
      `<div style="flex:${P.counts[r]} 0 0;background:${CP.REGIME_COLOR[r]}" title="${esc(r)}: ${P.counts[r]}">${P.counts[r] / total > 0.06 ? P.counts[r] : ""}</div>`).join("");
    $("countsNote").innerHTML = CP.REGIME_ORDER.filter((r) => P.counts[r]).map((r) =>
      `<span class="legend-inline"><i style="display:inline-block;width:10px;height:10px;border-radius:2px;background:${CP.REGIME_COLOR[r]}"></i> ${esc(r)} ${P.counts[r]}</span>`).join(" &nbsp; ");
    $("tableTitle").textContent = latest ? `The panel, latest score at or before ${state.pYear}` : `The panel in ${state.pYear}`;

    const key = state.sortKey, dir = state.sortAsc ? 1 : -1;
    const rank = (r) => CP.REGIME_ORDER.indexOf(r);
    const rows = P.rows.slice().sort((x, y) => {
      let c;
      if (key === "regime") c = rank(x.regime) - rank(y.regime) || x.Vbar - y.Vbar;
      else if (key === "society" || key === "basin") c = String(x[key]).localeCompare(String(y[key]));
      else c = x[key] - y[key];
      return c * dir || x.society.localeCompare(y.society);
    });
    document.querySelectorAll("#panelTable th[data-sort]").forEach((th) => {
      th.classList.toggle("sorted", th.dataset.sort === key);
      th.classList.toggle("asc", th.dataset.sort === key && state.sortAsc);
    });
    $("panelTable").tBodies[0].innerHTML = rows.map((r) => `<tr>
      <td class="t-left">${esc(r.society)}</td>
      <td class="${r.year !== state.pYear ? "old" : ""}">${r.year}</td>
      <td class="t-left"><span class="verdict" style="background:${CP.REGIME_COLOR[r.regime]}">${esc(r.regime)}</span></td>
      <td class="t-left"><span class="basin">${esc(r.basin)}</span></td>
      <td>${fmt(r.Vbar, 2)}</td><td>${fmt(r.Vmin, 2)}</td><td>${fmt(r.smin, 3)}</td><td>${fmt(r.Bbar, 3)}</td><td>${fmt(r.lambda2, 3)}</td>
      <td><button type="button" data-compare="${esc(r.society)}" data-year="${r.year}">Compare</button></td></tr>`).join("");
    $("missingNote").textContent = P.missing.length
      ? (latest ? `No score at or before ${state.pYear}: ${P.missing.join(", ")}.` : `No score dated ${state.pYear}: ${P.missing.join(", ")}.`)
      : "";
    renderHeatmap();
    renderHistory();
  }

  function renderHeatmap() {
    const lo = D.meta.yearMin, hi = D.meta.yearMax, n = hi - lo + 1;
    const rowH = 13, m = { l: 150, r: 8, t: 4, b: 20 }, W = 1100, H = m.t + m.b + rowH * D.names.length;
    const s = svg(W, H);
    const cw = (W - m.l - m.r) / n, x = (yy) => m.l + (yy - lo) * cw;
    D.names.forEach((name, i) => {
      const so = D.societies[name], g = el("g", { class: "hrow", "data-soc": name }, s);
      const yy = m.t + i * rowH;
      el("rect", { x: 0, y: yy, width: W, height: rowH, fill: i % 2 ? "#fff" : "#fbf8ef" }, g);
      el("text", { x: m.l - 6, y: yy + rowH - 3, "text-anchor": "end", class: "hname", style: "font-size:10px;fill:#1b2a33" }, g).textContent = name;
      let k = 0;
      while (k < so.years.length) {
        let j = k;
        while (j + 1 < so.years.length && so.years[j + 1] === so.years[j] + 1 && so.regime[j + 1] === so.regime[k]) j++;
        const r = el("rect", { x: x(so.years[k]), y: yy + 1, width: Math.max(cw * (so.years[j] - so.years[k] + 1), 1.2), height: rowH - 2, fill: CP.REGIME_COLOR[so.regime[k]] }, g);
        el("title", {}, r).textContent = `${name} ${so.years[k]}${j > k ? "–" + so.years[j] : ""}: ${so.regime[k]}`;
        k = j + 1;
      }
    });
    for (const t of niceTicks(lo, hi, 12)) el("text", { x: x(t) + cw / 2, y: H - 6, "text-anchor": "middle" }, s).textContent = String(t);
    el("line", { x1: x(state.pYear) + cw / 2, x2: x(state.pYear) + cw / 2, y1: 0, y2: H - m.b, stroke: INK, "stroke-dasharray": "4 3", "stroke-width": 1.2 }, s);
    s.addEventListener("click", (e) => {
      const g = e.target.closest(".hrow");
      if (g) openCompare(g.dataset.soc);
    });
    $("heatmap").replaceChildren(s);
  }

  function renderHistory() {
    const W = 1100, H = 170, m = { l: 44, r: 8, t: 6, b: 20 };
    const s = svg(W, H);
    const lo = D.meta.yearMin, hi = D.meta.yearMax;
    const maxN = Math.max(...HISTORY.map((h) => h.n), 1);
    const x = (v) => m.l + (v - lo) / (hi - lo) * (W - m.l - m.r);
    const y = (v) => H - m.b - v / maxN * (H - m.t - m.b);
    for (const t of niceTicks(0, maxN, 4)) {
      el("line", { x1: m.l, x2: W - m.r, y1: y(t), y2: y(t), stroke: GRID }, s);
      el("text", { x: m.l - 5, y: y(t) + 3, "text-anchor": "end" }, s).textContent = String(t);
    }
    // Stacked areas, one band per regime, in the classifier's display order.
    const base = HISTORY.map(() => 0);
    for (const r of CP.REGIME_ORDER) {
      if (!HISTORY.some((h) => h.counts[r])) continue;
      const top = HISTORY.map((h, i) => base[i] + h.counts[r]);
      let d = HISTORY.map((h, i) => `${i ? "L" : "M"}${x(h.year).toFixed(1)},${y(top[i]).toFixed(1)}`).join("");
      for (let i = HISTORY.length - 1; i >= 0; i--) d += `L${x(HISTORY[i].year).toFixed(1)},${y(base[i]).toFixed(1)}`;
      const p = el("path", { d: d + "Z", fill: CP.REGIME_COLOR[r], stroke: "none" }, s);
      el("title", {}, p).textContent = r;
      top.forEach((v, i) => { base[i] = v; });
    }
    for (const t of niceTicks(lo, hi, 12)) el("text", { x: x(t), y: H - 6, "text-anchor": "middle" }, s).textContent = String(t);
    el("line", { x1: x(state.pYear), x2: x(state.pYear), y1: m.t, y2: H - m.b, stroke: INK, "stroke-dasharray": "4 3" }, s);
    $("historyChart").replaceChildren(s);
  }

  function openCompare(name, yr) {
    const b = name === state.b ? state.a : state.b;
    setView("compare");
    setSocieties(name, b, yr !== undefined ? Number(yr) : year());
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  /* ---------------- views, URL, wiring ---------------- */
  function setView(v) {
    state.view = v;
    for (const t of document.querySelectorAll(".view-tab")) {
      const on = t.dataset.view === v;
      t.classList.toggle("active", on); t.setAttribute("aria-selected", on ? "true" : "false");
    }
    $("viewCompare").hidden = v !== "compare";
    $("viewPanel").hidden = v !== "panel";
    if (v === "panel") { if (state.playing) togglePlay(false); renderPanel(); }
    writeUrl();
  }
  function writeUrl() {
    const q = new URLSearchParams();
    q.set("a", state.a); q.set("b", state.b);
    if (state.years.length) q.set("year", String(year()));
    if (state.view === "panel") { q.set("view", "panel"); q.set("pyear", String(state.pYear)); q.set("show", state.pMode); }
    history.replaceState(null, "", "?" + q.toString());
  }
  function readUrl() {
    const q = new URLSearchParams(location.search);
    const ok = (n) => n && D.societies[n];
    if (ok(q.get("a"))) state.a = q.get("a");
    if (ok(q.get("b"))) state.b = q.get("b");
    if (state.a === state.b) state.b = D.names.find((n) => n !== state.a);
    const py = Number(q.get("pyear"));
    if (py >= D.meta.yearMin && py <= D.meta.yearMax) state.pYear = py;
    if (q.get("show") === "year") state.pMode = "year";
    return { year: Number(q.get("year")) || undefined, view: q.get("view") === "panel" ? "panel" : "compare" };
  }

  function updateFooter() {
    const m = D.meta;
    $("sourceFoot").textContent = `Panel ${m.panel} version ${m.panelVersion}, built ${m.built} · ${m.societies} societies, ${m.observations.toLocaleString("en")} society-years, ${m.yearMin} to ${m.yearMax} · ${m.formalism} kernel ${m.kernelVersion}`;
  }

  function init(panel) {
    D = CP.buildCompareData(panel, JUNO);
    SCALE = CP.analogueScale(D);
    HISTORY = CP.regimeHistory(D);
    if (!D.societies[state.a]) state.a = D.names[0];
    if (!D.societies[state.b]) state.b = D.names[1];
    const start = readUrl();

    const opts = D.names.map((n) => `<option value="${esc(n)}">${esc(n)}</option>`).join("");
    $("selA").innerHTML = opts; $("selB").innerHTML = opts;
    $("selA").value = state.a; $("selB").value = state.b;
    $("regimeLegend").innerHTML = CP.REGIME_ORDER.map((r) => `<span><i style="background:${CP.REGIME_COLOR[r]}"></i>${esc(r)}</span>`).join("");

    $("selA").addEventListener("change", (e) => setSocieties(e.target.value, state.b));
    $("selB").addEventListener("change", (e) => setSocieties(state.a, e.target.value));
    $("yearSlider").addEventListener("input", (e) => { state.idx = Number(e.target.value); renderCompare(false); });
    $("yearInput").addEventListener("change", (e) => { const v = Number(e.target.value); if (Number.isFinite(v)) goToYear(v); });
    $("yearPrev").addEventListener("click", () => step(-1));
    $("yearNext").addEventListener("click", () => step(1));
    $("playBtn").addEventListener("click", () => togglePlay());
    $("playSpeed").addEventListener("change", (e) => { const v = Number(e.target.value); state.speed = v > 0 ? v : 1; });
    for (const id of ["evA", "evB"]) $(id).addEventListener("click", (e) => {
      const b = e.target.closest("button[data-year]"); if (b) goToYear(Number(b.dataset.year));
    });
    for (const id of ["anA", "anB"]) $(id).addEventListener("click", (e) => {
      const b = e.target.closest("button[data-soc]");
      if (!b) return;
      const other = b.dataset.soc, yr = Number(b.dataset.year);
      if (id === "anA") setSocieties(state.a, other === state.a ? state.b : other, yr);
      else setSocieties(other === state.b ? state.a : other, state.b, yr);
    });
    for (const t of document.querySelectorAll(".view-tab")) t.addEventListener("click", () => setView(t.dataset.view));

    const ps = $("pYearSlider");
    ps.min = String(D.meta.yearMin); ps.max = String(D.meta.yearMax);
    $("pYearInput").min = D.meta.yearMin; $("pYearInput").max = D.meta.yearMax;
    const setPYear = (v) => { state.pYear = Math.max(D.meta.yearMin, Math.min(D.meta.yearMax, Math.round(v))); renderPanel(); writeUrl(); };
    ps.addEventListener("input", (e) => setPYear(Number(e.target.value)));
    $("pYearInput").addEventListener("change", (e) => { const v = Number(e.target.value); if (Number.isFinite(v)) setPYear(v); });
    $("pYearPrev").addEventListener("click", () => setPYear(state.pYear - 1));
    $("pYearNext").addEventListener("click", () => setPYear(state.pYear + 1));
    for (const r of document.querySelectorAll('input[name="pMode"]')) {
      r.checked = r.value === state.pMode;
      r.addEventListener("change", (e) => { state.pMode = e.target.value; renderPanel(); writeUrl(); });
    }
    document.querySelectorAll("#panelTable th[data-sort]").forEach((th) => th.addEventListener("click", () => {
      const k = th.dataset.sort;
      if (state.sortKey === k) state.sortAsc = !state.sortAsc; else { state.sortKey = k; state.sortAsc = k === "society" || k === "regime" || k === "basin"; }
      renderPanel();
    }));
    $("panelTable").addEventListener("click", (e) => {
      const b = e.target.closest("button[data-compare]"); if (b) openCompare(b.dataset.compare, b.dataset.year);
    });

    rebuildYears(start.year);
    updateFooter();
    $("bootStatus").hidden = true;
    $("app").hidden = false;
    renderCompare(true);
    setView(start.view);
  }

  Promise.all([
    fetch(CP.PANEL_URL, { cache: "default" })
      .then((r) => { if (!r.ok) throw new Error(`${r.status} ${r.statusText}`); return r.json(); }),
    fetch(CP.COMPANION_URL, { cache: "default" }).then((r) => (r.ok ? r.json() : null)).catch(() => null),
  ])
    .then(([main, companion]) => init(JUNO.mergePanels(main, companion)))
    .catch((err) => {
      console.error("Compare and Panel startup failed", err);
      const s = $("bootStatus");
      s.hidden = false; s.classList.add("error");
      s.textContent = "The tool could not load the shared panel. Reload to try again.";
    });
})();
