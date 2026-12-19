/* Dynamics Lab views. Every number comes from DynamicsLab (lab-data.js), which takes
   all of its maths from the shared kernel (core/juno-v12.js). This file only draws. */
(function () {
  "use strict";

  const J = window.JUNO;
  const L = window.DynamicsLab;

  /* Regime colours as the Society Instrument uses them, by label. */
  const REGIME_COLOR = {
    "Stable Adaptive": "#46c08a", "Strained": "#e0a83e", "Unclassified": "#8b98a5",
    "Local Node Failure": "#9d7bd0", "Systemic Crisis": "#e05d44",
    "Freeze/Collapse": "#7fc4e8", "Phantom Type II": "#d063a8",
  };
  /* Ring order for the bond network: executive, cognitive, material layers. */
  const RING = ["Helm", "Shield", "Archive", "Lore", "Stewards", "Craft", "Flow", "Hands"];
  const INK = "#1b2a33", MUTED = "#5a6e78", GRID = "#e7dfc9", ACCENT = "#2f6f7d";

  let panel = null, data = null;
  const state = { society: "Australia", k: 0, x: "Vmin", y: "Vbar", cloud: true,
    nodeMetric: "V", playing: false, speed: 1, timer: null, wiNode: "Hands" };

  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const fmt = (x, d = 2) => (Number.isFinite(x) ? x.toFixed(d) : "—");
  const sgn = (x, d = 2) => (x > 0 ? "+" : x < 0 ? "−" : "±") + Math.abs(x).toFixed(d);
  const soc = () => data.societies[state.society];
  const row = () => soc().rows[state.k];

  /* ---------------- canvas helpers ---------------- */
  function prep(canvas) {
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth || 300, h = canvas.clientHeight || 150;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
    }
    const ctx = canvas.getContext("2d");
    if (!ctx) return null;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    return { ctx, w, h };
  }
  const extent = (vals, pad = 0.05) => {
    let lo = Math.min(...vals), hi = Math.max(...vals);
    if (lo === hi) { lo -= 1; hi += 1; }
    const p = (hi - lo) * pad;
    return [lo - p, hi + p];
  };
  function ticks(lo, hi, n = 5) {
    const step0 = (hi - lo) / n, mag = Math.pow(10, Math.floor(Math.log10(step0)));
    const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= step0) || step0;
    const out = [];
    for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-12; v += step) out.push(Math.round(v / step) * step);
    return out;
  }

  /* ---------------- phase portrait ---------------- */
  let cloudCache = null;
  function cloudPoints() {
    if (cloudCache) return cloudCache;
    cloudCache = [];
    for (const s of Object.values(data.societies)) for (const r of s.rows) cloudCache.push(r);
    return cloudCache;
  }
  const measure = (r, key) => (key === "sk" ? r.sk : r[key]);

  function drawPhase() {
    const g = prep($("phase")); if (!g) return;
    const { ctx, w, h } = g;
    const all = cloudPoints(), rows = soc().rows;
    const xs = (state.cloud ? all : rows).map((r) => measure(r, state.x));
    const ys = (state.cloud ? all : rows).map((r) => measure(r, state.y));
    const [x0, x1] = extent(xs), [y0, y1] = extent(ys);
    const m = { l: 48, r: 14, t: 12, b: 36 };
    const X = (v) => m.l + (v - x0) / (x1 - x0) * (w - m.l - m.r);
    const Y = (v) => h - m.b - (v - y0) / (y1 - y0) * (h - m.t - m.b);

    ctx.font = "11px ui-monospace, Menlo, Consolas, monospace"; ctx.fillStyle = MUTED;
    ctx.strokeStyle = GRID; ctx.lineWidth = 1;
    for (const t of ticks(x0, x1)) { ctx.beginPath(); ctx.moveTo(X(t), m.t); ctx.lineTo(X(t), h - m.b); ctx.stroke(); ctx.textAlign = "center"; ctx.fillText(+t.toFixed(3), X(t), h - m.b + 14); }
    for (const t of ticks(y0, y1)) { ctx.beginPath(); ctx.moveTo(m.l, Y(t)); ctx.lineTo(w - m.r, Y(t)); ctx.stroke(); ctx.textAlign = "right"; ctx.fillText(+t.toFixed(3), m.l - 6, Y(t) + 4); }
    ctx.textAlign = "center"; ctx.fillStyle = INK;
    ctx.fillText(L.MEASURES[state.x].label, (m.l + w - m.r) / 2, h - 6);
    ctx.save(); ctx.translate(12, (m.t + h - m.b) / 2); ctx.rotate(-Math.PI / 2); ctx.fillText(L.MEASURES[state.y].label, 0, 0); ctx.restore();

    // classifier thresholds on each axis
    ctx.setLineDash([4, 4]); ctx.strokeStyle = "rgba(47,111,125,.55)";
    for (const t of L.THRESHOLDS[state.x]) if (t > x0 && t < x1) { ctx.beginPath(); ctx.moveTo(X(t), m.t); ctx.lineTo(X(t), h - m.b); ctx.stroke(); }
    for (const t of L.THRESHOLDS[state.y]) if (t > y0 && t < y1) { ctx.beginPath(); ctx.moveTo(m.l, Y(t)); ctx.lineTo(w - m.r, Y(t)); ctx.stroke(); }
    ctx.setLineDash([]);

    if (state.cloud) {
      ctx.fillStyle = "rgba(90,110,120,.13)";
      for (const r of all) { if (r === undefined) continue; ctx.fillRect(X(measure(r, state.x)) - 1, Y(measure(r, state.y)) - 1, 2, 2); }
    }
    // trail up to the selected observation; the rest of the series is faint
    ctx.lineWidth = 1.2;
    for (let k = 1; k < rows.length; k++) {
      ctx.strokeStyle = k <= state.k ? "rgba(27,42,51,.45)" : "rgba(27,42,51,.10)";
      ctx.beginPath();
      ctx.moveTo(X(measure(rows[k - 1], state.x)), Y(measure(rows[k - 1], state.y)));
      ctx.lineTo(X(measure(rows[k], state.x)), Y(measure(rows[k], state.y)));
      ctx.stroke();
    }
    rows.forEach((r, k) => {
      ctx.globalAlpha = k <= state.k ? 1 : 0.25;
      ctx.fillStyle = REGIME_COLOR[r.regime];
      ctx.beginPath(); ctx.arc(X(measure(r, state.x)), Y(measure(r, state.y)), 3, 0, Math.PI * 2); ctx.fill();
    });
    ctx.globalAlpha = 1;
    const r = row(), cx = X(measure(r, state.x)), cy = Y(measure(r, state.y));
    ctx.fillStyle = REGIME_COLOR[r.regime]; ctx.strokeStyle = INK; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(cx, cy, 7, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
    ctx.font = "600 12px -apple-system, Segoe UI, Roboto, sans-serif"; ctx.fillStyle = INK; ctx.textAlign = cx > w - 90 ? "right" : "left";
    ctx.fillText(String(r.year), cx + (cx > w - 90 ? -11 : 11), cy - 9);
  }

  function drawLegend() {
    const present = new Set(soc().rows.map((r) => r.regime));
    $("regimeLegend").innerHTML = data.regimes.filter((r) => r !== "Unclassified" || present.has(r))
      .map((r) => `<span style="opacity:${present.has(r) ? 1 : 0.45}"><i style="background:${REGIME_COLOR[r]}"></i>${esc(r)}</span>`).join("");
  }

  /* ---------------- classifier trace ---------------- */
  const SHORT = { Vbar: "V̄", Vmin: "V_min", smin: "s_min", Bbar: "B̄" };
  const OP = { "<": "<", ">": ">", ">=": "≥" };
  function drawTrace() {
    const t = L.classifierTrace(row(), J);
    let seen = false;
    $("traceBody").innerHTML = t.rules.map((rule) => {
      const cls = rule.first ? "rule first" : seen ? "rule after" : "rule";
      if (rule.first) seen = true;
      const tag = rule.first ? "verdict" : rule.holds ? "holds, but an earlier rule wins" : "does not hold";
      return `<div class="${cls}"><div class="rule-head"><span><span class="swatch" style="background:${REGIME_COLOR[rule.regime]}"></span>${esc(rule.regime)}</span><span class="tag">${tag}</span></div>` +
        rule.conditions.map((c) => `<div class="cond"><span>${SHORT[c.key]} ${OP[c.op]} ${c.threshold}</span><span>${fmt(c.value, 3)}</span><span class="${c.holds ? "ok" : "no"}">${c.holds ? "✓" : "✗"} ${sgn(c.margin, 3)}</span></div>`).join("") +
        `</div>`;
    }).join("") + (t.verdict === "Unclassified" ? `<div class="rule first"><div class="rule-head"><span>Unclassified</span><span class="tag">no rule holds: a data-integrity flag</span></div></div>` : "");
  }

  /* ---------------- node trajectories ---------------- */
  function buildMultiples() {
    $("nodeMultiples").innerHTML = data.nodes.map((n, i) =>
      `<div class="mult" id="mult-${i}"><div class="mult-head"><b>${esc(n)}</b><span id="multv-${i}">—</span></div><canvas id="multc-${i}" aria-label="${esc(n)} trajectory"></canvas></div>`).join("");
  }
  function nodeSeries(r, key, i) { return key === "V" ? r.V[i] : key === "s" ? r.s[i] : r[key][i]; }
  function drawMultiples() {
    const rows = soc().rows, key = state.nodeMetric;
    const vals = []; rows.forEach((r) => data.nodes.forEach((_, i) => vals.push(nodeSeries(r, key, i))));
    const [y0, y1] = extent(vals);
    const t0 = rows[0].year, t1 = rows[rows.length - 1].year || t0 + 1;
    const cur = row();
    data.nodes.forEach((n, i) => {
      const box = $(`mult-${i}`);
      box.classList.toggle("weakest", key === "V" && cur.weakest === n);
      $(`multv-${i}`).textContent = fmt(nodeSeries(cur, key, i), key === "s" ? 3 : 2);
      const g = prep($(`multc-${i}`)); if (!g) return;
      const { ctx, w, h } = g;
      const X = (yr) => 3 + (yr - t0) / Math.max(1, t1 - t0) * (w - 6);
      const Y = (v) => h - 4 - (v - y0) / (y1 - y0) * (h - 8);
      if (y0 < 0 && y1 > 0) { ctx.strokeStyle = GRID; ctx.beginPath(); ctx.moveTo(0, Y(0)); ctx.lineTo(w, Y(0)); ctx.stroke(); }
      ctx.strokeStyle = ACCENT; ctx.lineWidth = 1.3; ctx.beginPath();
      rows.forEach((r, k) => {
        const px = X(r.year), py = Y(nodeSeries(r, key, i));
        // break the line across gaps of more than one year, so no year looks filled
        if (k === 0 || r.year - rows[k - 1].year > 1) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      });
      ctx.stroke();
      ctx.strokeStyle = "rgba(27,42,51,.6)"; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(X(cur.year), 0); ctx.lineTo(X(cur.year), h); ctx.stroke();
    });
  }

  /* ---------------- change since previous observation ---------------- */
  function drawChange() {
    const c = L.nodeChange(soc(), state.k);
    const g = prep($("change")); if (!g) return;
    const { ctx, w, h } = g;
    if (!c) {
      $("changeSub").textContent = `${row().year} is the first scored observation for ${state.society}, so there is nothing to compare it with.`;
      return;
    }
    $("changeSub").textContent = `Change in each node value from ${c.fromYear} to ${row().year}` +
      (c.gap > 1 ? ` (a ${c.gap}-year step: the source has no scores in between)` : "") + `. V̄ moved ${sgn(c.dVbar)}.`;
    const lim = Math.max(1, ...c.dV.map(Math.abs));
    const m = { l: 74, r: 46 }, bh = (h - 16) / data.nodes.length;
    const X = (v) => m.l + (v + lim) / (2 * lim) * (w - m.l - m.r);
    ctx.strokeStyle = GRID; ctx.beginPath(); ctx.moveTo(X(0), 4); ctx.lineTo(X(0), h - 4); ctx.stroke();
    ctx.font = "12px -apple-system, Segoe UI, Roboto, sans-serif";
    data.nodes.forEach((n, i) => {
      const y = 8 + i * bh, v = c.dV[i];
      ctx.fillStyle = INK; ctx.textAlign = "right"; ctx.fillText(n, m.l - 8, y + bh * 0.62);
      ctx.fillStyle = v >= 0 ? "#46a07a" : "#d0654f";
      const a = X(Math.min(0, v)), b = X(Math.max(0, v));
      ctx.fillRect(a, y + bh * 0.18, Math.max(1, b - a), bh * 0.6);
      ctx.fillStyle = MUTED; ctx.textAlign = "left";
      ctx.font = "11px ui-monospace, Menlo, Consolas, monospace";
      ctx.fillText(sgn(v), w - m.r + 4, y + bh * 0.62);
      ctx.font = "12px -apple-system, Segoe UI, Roboto, sans-serif";
    });
  }

  /* ---------------- bond network ---------------- */
  function drawBonds() {
    const r = row(), svg = $("bondSvg");
    const B = J.bondMatrix(r.C, r.S, r.A);
    const cx = 180, cy = 150, R = 112;
    const pos = {};
    RING.forEach((n, j) => { const a = -Math.PI / 2 + j * 2 * Math.PI / RING.length; pos[n] = [cx + R * Math.cos(a), cy + R * Math.sin(a)]; });
    let edges = "";
    for (let a = 0; a < RING.length; a++) for (let b = a + 1; b < RING.length; b++) {
      const i = data.nodes.indexOf(RING[a]), j = data.nodes.indexOf(RING[b]), v = B[i][j];
      const [x1, y1] = pos[RING[a]], [x2, y2] = pos[RING[b]];
      edges += `<line x1="${x1.toFixed(1)}" y1="${y1.toFixed(1)}" x2="${x2.toFixed(1)}" y2="${y2.toFixed(1)}" stroke="${ACCENT}" stroke-opacity="${(0.15 + 0.75 * v).toFixed(3)}" stroke-width="${(0.4 + 7 * v).toFixed(2)}"><title>${RING[a]}–${RING[b]}: ${v.toFixed(3)}</title></line>`;
    }
    let nodes = "";
    for (const n of RING) {
      const i = data.nodes.indexOf(n), [x, y] = pos[n], nb = r.nodeBond[i];
      const weak = n === r.weakest;
      nodes += `<g><circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${(7 + 18 * nb).toFixed(1)}" fill="#fbf8ef" stroke="${weak ? "#c0392b" : INK}" stroke-width="${weak ? 2.5 : 1.2}"><title>${n}: mean bond ${nb.toFixed(3)}, V ${r.V[i].toFixed(2)}</title></circle>` +
        `<text x="${x.toFixed(1)}" y="${(y + (y < cy ? -22 : 30)).toFixed(1)}" text-anchor="middle" font-size="11" fill="${INK}">${n}</text></g>`;
    }
    svg.innerHTML = edges + nodes;
    $("bondReadout").innerHTML = `<span>B̄ <b>${fmt(r.Bbar, 3)}</b></span><span>λ₂ <b>${fmt(r.lambda2, 3)}</b></span>` +
      `<span>strongest node bond <b>${esc(data.nodes[r.nodeBond.indexOf(Math.max(...r.nodeBond))])}</b></span>` +
      `<span>weakest node bond <b>${esc(data.nodes[r.nodeBond.indexOf(Math.min(...r.nodeBond))])}</b></span>`;
  }

  /* ---------------- what-if ---------------- */
  function readEdits() {
    const d = {};
    for (const key of ["C", "K", "S", "A"]) {
      const v = Number($(`wi${key}`).value);
      d[key] = Number.isFinite(v) ? Math.max(-10, Math.min(10, v)) : 0;
    }
    return { [state.wiNode]: d };
  }
  function drawWhatIf() {
    const r = row();
    const res = L.whatIf(panel, J, state.society, r.year, readEdits());
    const b = res.before, a = res.after, i = data.nodes.indexOf(state.wiNode);
    const scoreRow = (key, label) => {
      const was = r[key][i], now = res.scores[key][i];
      return `<tr><td>${state.wiNode} ${label}</td><td class="num">${fmt(was, 1)}</td><td class="num ${now !== was ? "changed" : ""}">${fmt(now, 1)}</td></tr>`;
    };
    const mrow = (label, x, y, d = 3) => `<tr><td>${label}</td><td class="num">${fmt(x, d)}</td><td class="num ${Math.abs(y - x) > 1e-12 ? "changed" : ""}">${fmt(y, d)}</td></tr>`;
    const same = b.regime === a.regime;
    $("wiBody").innerHTML = `<table><thead><tr><th>${esc(state.society)} ${r.year}</th><th>Scored</th><th>What if</th></tr></thead><tbody>` +
      scoreRow("C", "C coherence") + scoreRow("K", "K capacity") + scoreRow("S", "S stress") + scoreRow("A", "A abstraction") +
      mrow("V̄", b.metrics.Vbar, a.metrics.Vbar, 2) + mrow("V_min", b.metrics.Vmin, a.metrics.Vmin, 2) +
      mrow("s_min", b.metrics.smin, a.metrics.smin) + mrow("B̄", b.metrics.Bbar, a.metrics.Bbar) + mrow("λ₂", b.metrics.lambda2, a.metrics.lambda2) +
      `<tr><td>JUNO regime</td><td><span class="swatch" style="background:${REGIME_COLOR[b.regime]}"></span>${esc(b.regime)}</td><td class="${same ? "" : "changed"}"><span class="swatch" style="background:${REGIME_COLOR[a.regime]}"></span>${esc(a.regime)}</td></tr>` +
      `<tr><td>Basin (secondary)</td><td>${esc(b.basin.label)}</td><td class="${b.basin.key === a.basin.key ? "" : "changed"}">${esc(a.basin.label)}</td></tr>` +
      `</tbody></table><p class="whatif-note">${same ? `With these changes the verdict stays ${esc(a.regime)}.` : `With these changes the verdict moves from ${esc(b.regime)} to ${esc(a.regime)}.`}</p>`;
  }

  /* ---------------- transitions ---------------- */
  function drawTransitions() {
    const changes = L.regimeChanges(soc()), y = row().year;
    $("transSocHead").textContent = `${state.society}: ${changes.length} regime ${changes.length === 1 ? "change" : "changes"}`;
    $("transList").innerHTML = changes.length ? changes.map((c) =>
      `<li class="${c.year === y ? "current" : ""}"><span class="yr">${c.year}</span><span><span class="swatch" style="background:${REGIME_COLOR[c.from]}"></span>${esc(c.from)} → <span class="swatch" style="background:${REGIME_COLOR[c.to]}"></span>${esc(c.to)}</span>${c.gap > 1 ? `<span class="gap">${c.gap}-year step</span>` : ""}</li>`).join("")
      : `<li>No change of regime across ${soc().rows.length} scored observations.</li>`;
    const tm = data.transitions, k = state.k, rows = soc().rows;
    const from = k > 0 ? rows[k - 1].regime : null, to = rows[k].regime;
    const used = tm.regimes.filter((r, i) => tm.counts[i].some((n) => n) || tm.counts.some((rw) => rw[i]));
    const head = `<tr><th>before \\ after</th>${used.map((r) => `<th><span class="swatch" style="background:${REGIME_COLOR[r]}"></span>${esc(r)}</th>`).join("")}<th>steps</th></tr>`;
    const body = used.map((rf) => {
      const i = tm.regimes.indexOf(rf), total = tm.counts[i].reduce((s, n) => s + n, 0);
      return `<tr><th><span class="swatch" style="background:${REGIME_COLOR[rf]}"></span>${esc(rf)}</th>` + used.map((rt) => {
        const n = tm.counts[i][tm.regimes.indexOf(rt)], share = total ? n / total : 0;
        const here = rf === from && rt === to ? " class=\"here\"" : "";
        return `<td${here} style="background:rgba(47,111,125,${(0.04 + 0.5 * share).toFixed(3)})">${total ? Math.round(share * 100) + "%" : "—"}<small>${n}</small></td>`;
      }).join("") + `<td>${total}</td></tr>`;
    }).join("");
    $("transMatrix").innerHTML = `<table><thead>${head}</thead><tbody>${body}</tbody></table>` +
      `<p class="fineprint">${tm.pairs.toLocaleString("en-AU")} steps between successive scored observations across ${data.meta.societies} societies. The outlined cell is the step into the selected year.</p>`;
  }

  /* ---------------- header and controls ---------------- */
  function syncHeader() {
    const r = row(), rows = soc().rows;
    $("yearSlider").max = String(rows.length - 1); $("yearSlider").value = String(state.k);
    $("yearInput").value = String(r.year); $("yearInput").min = String(rows[0].year); $("yearInput").max = String(rows[rows.length - 1].year);
    $("yearPrev").disabled = state.k === 0; $("yearNext").disabled = state.k === rows.length - 1;
    $("chipYear").textContent = String(r.year);
    $("chipRegime").textContent = r.regime; $("chipRegime").style.color = REGIME_COLOR[r.regime] === "#e0a83e" ? "#a5711a" : REGIME_COLOR[r.regime];
    $("chipRegime").title = `JUNO v1.2-Final regime: ${r.regime}`;
    $("chipBasin").textContent = r.basin; $("chipBasin").title = `Basin reading (secondary): ${r.basin}`;
  }
  function renderYear() {
    syncHeader(); drawPhase(); drawTrace(); drawMultiples(); drawChange(); drawBonds(); drawWhatIf(); drawTransitions();
  }
  function renderAll() { drawLegend(); renderYear(); }

  function setK(k) { state.k = Math.max(0, Math.min(soc().rows.length - 1, k)); renderYear(); }
  function setYear(y) {
    const rows = soc().rows;
    let best = 0;
    rows.forEach((r, k) => { if (Math.abs(r.year - y) < Math.abs(rows[best].year - y)) best = k; });
    setK(best);
  }
  function setSociety(name) {
    const y = row().year;
    state.society = name;
    setPlaying(false);
    // keep the year if this society has it, otherwise its nearest scored year
    state.k = 0; setYear(y); drawLegend();
  }

  /* Playback: Normal speed sweeps a full series in about a minute, no step shorter than
     250 ms, as in the Society Instrument. Slow 0.5, Normal 1, Fast 2, Fastest 4. */
  function interval() { return Math.max(250, 60000 / soc().rows.length) / (state.speed || 1); }
  function step() {
    if (!state.playing) return;
    if (state.k >= soc().rows.length - 1) { setPlaying(false); return; }
    setK(state.k + 1);
    state.timer = setTimeout(step, interval());
  }
  function setPlaying(on) {
    state.playing = on;
    clearTimeout(state.timer); state.timer = null;
    const btn = $("playBtn");
    btn.classList.toggle("playing", on);
    btn.setAttribute("aria-pressed", on ? "true" : "false");
    const label = on ? "Pause playback" : "Play through this society's years";
    btn.setAttribute("aria-label", label); btn.title = label;
    $("playText").textContent = on ? "Pause" : "Play";
    btn.querySelector(".ic-play").hidden = on; btn.querySelector(".ic-pause").hidden = !on;
    if (on) {
      if (state.k >= soc().rows.length - 1) setK(0);
      state.timer = setTimeout(step, interval());
    }
  }

  function init() {
    const names = Object.keys(data.societies).sort();
    if (!names.includes(state.society)) state.society = names[0];
    $("societySelect").innerHTML = names.map((n) => `<option value="${esc(n)}"${n === state.society ? " selected" : ""}>${esc(n)}</option>`).join("");
    const opts = (sel) => Object.entries(L.MEASURES).map(([k, m]) => `<option value="${k}"${k === sel ? " selected" : ""}>${esc(m.label)}</option>`).join("");
    $("axisX").innerHTML = opts(state.x); $("axisY").innerHTML = opts(state.y);
    $("wiNode").innerHTML = data.nodes.map((n) => `<option${n === state.wiNode ? " selected" : ""}>${esc(n)}</option>`).join("");
    buildMultiples();
    state.k = soc().rows.length - 1;

    $("societySelect").addEventListener("change", (e) => setSociety(e.target.value));
    $("yearSlider").addEventListener("input", (e) => { setPlaying(false); setK(Number(e.target.value)); });
    $("yearInput").addEventListener("change", (e) => { setPlaying(false); const y = Number(e.target.value); if (Number.isFinite(y)) setYear(y); else syncHeader(); });
    $("yearPrev").addEventListener("click", () => { setPlaying(false); setK(state.k - 1); });
    $("yearNext").addEventListener("click", () => { setPlaying(false); setK(state.k + 1); });
    $("playBtn").addEventListener("click", () => setPlaying(!state.playing));
    $("playSpeed").addEventListener("change", (e) => {
      const v = Number(e.target.value); state.speed = v > 0 ? v : 1;
      if (state.playing) { clearTimeout(state.timer); state.timer = setTimeout(step, interval()); }
    });
    $("axisX").addEventListener("change", (e) => { state.x = e.target.value; drawPhase(); });
    $("axisY").addEventListener("change", (e) => { state.y = e.target.value; drawPhase(); });
    $("showCloud").addEventListener("change", (e) => { state.cloud = e.target.checked; drawPhase(); });
    $("nodeMetric").addEventListener("change", (e) => { state.nodeMetric = e.target.value; drawMultiples(); });
    $("wiNode").addEventListener("change", (e) => { state.wiNode = e.target.value; drawWhatIf(); });
    for (const key of ["C", "K", "S", "A"]) $(`wi${key}`).addEventListener("input", drawWhatIf);
    $("wiReset").addEventListener("click", () => { for (const key of ["C", "K", "S", "A"]) $(`wi${key}`).value = "0"; drawWhatIf(); });
    let resizeTimer = null;
    window.addEventListener("resize", () => { clearTimeout(resizeTimer); resizeTimer = setTimeout(renderYear, 120); });

    const m = data.meta;
    $("sourceFoot").textContent = `Panel ${m.panel} v${m.panelVersion}, built ${m.built} · ${m.societies} societies, ${m.observations.toLocaleString("en-AU")} society-years, ${m.yearMin} to ${m.yearMax} · ${m.formalism}, shared kernel ${m.kernelVersion} · missing years are never filled.`;
    renderAll();
  }

  async function start() {
    const response = await fetch(L.PANEL_URL, { cache: "default" });
    if (!response.ok) throw new Error(`${response.status} ${response.statusText}`);
    const companion = await fetch(L.COMPANION_URL, { cache: "default" })
      .then((r) => (r.ok ? r.json() : null)).catch(() => null);
    panel = J.mergePanels(await response.json(), companion);
    data = L.buildLabData(panel, J);
    $("lab").hidden = false;
    init();
    $("bootStatus").hidden = true;
  }

  start().catch((error) => {
    console.error("Dynamics Lab startup failed", error);
    const s = $("bootStatus");
    s.hidden = false; s.classList.add("error");
    s.textContent = "The Dynamics Lab could not load the shared panel. Reload to try again.";
  });
})();
