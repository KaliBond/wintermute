/* Narratives page wiring. The maths lives in ../core/juno-v12.js and the story
   and game logic in story.js; this file only fetches the shared panel and draws. */
(function () {
  "use strict";
  const N = window.NARRATIVES, JUNO = window.JUNO;
  const PANEL_URL = "../core/data/cams-panel-48.json";
  /* Companion panel: the December 2026 Claude m5n runs, same format, merged with JUNO.mergePanels. */
  const COMPANION_URL = "../core/data/cams-panel-claude-m5n.json";
  const $ = (id) => document.getElementById(id);
  const esc = (t) => String(t).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  const { NODES, SLOW, ROLE, EDGES, LOOPS, PLOTNAME, REGIME_COLOUR, ARMNOTE, f, ratio, sn, label, tallyText } = N;

  let panel = null, series = null, game = null;

  function boot(msg, isErr) {
    const b = $("boot");
    b.textContent = msg;
    b.classList.toggle("error", !!isErr);
    b.hidden = false;
  }

  /* ---------- causal map ---------- */
  const POS = { Helm: [70, 80], Lore: [190, 80], Archive: [330, 80], Stewards: [450, 80], Shield: [70, 260], Craft: [190, 260], Hands: [330, 260], Flow: [450, 260] };
  const tone3 = (v) => (v < 0.85 ? "var(--teal)" : v < 1.5 ? "var(--amber)" : "var(--red)");
  const rad = (q) => 15 + q.K * 2.1;
  /* Edge weight: mean of the two nodes' bond strength from the kernel (0 to about 0.9). */
  const edgeBond = (R, a, b) => Math.min(1, (R.n[a].b + R.n[b].b) / 2 / 0.6);
  function drawMap(R) {
    let s = '<svg viewBox="0 0 520 330" role="img" aria-label="Causal map of the eight coordination nodes"><defs><marker id="ah" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" markerUnits="userSpaceOnUse" orient="auto"><path d="M0,0L8,4L0,8z" fill="context-stroke"/></marker></defs>';
    s += '<text class="t" x="260" y="22" text-anchor="middle">SLOW LOOPS · direction and meaning</text><text class="t" x="260" y="318" text-anchor="middle">FAST LOOPS · pace and throughput</text>';
    EDGES.forEach((e) => {
      const a = POS[e[1]], b = POS[e[2]], na = R.n[e[1]], nb = R.n[e[2]];
      const bond = edgeBond(R, e[1], e[2]);
      const w = 1 + 4.5 * bond, neg = e[3] < 0;
      const dx = b[0] - a[0], dy = b[1] - a[1], L = Math.hypot(dx, dy) || 1;
      const ra = rad(na) + 3, rb = rad(nb) + 4;
      const x1 = a[0] + (dx / L) * ra, y1 = a[1] + (dy / L) * ra, x2 = b[0] - (dx / L) * rb, y2 = b[1] - (dy / L) * rb;
      const cv = dy === 0 ? (e[1] === "Helm" || e[1] === "Shield" ? -46 : 46) : 18;
      const cx = (x1 + x2) / 2 - (dy / L) * cv, cy = (y1 + y2) / 2 + (dx / L) * cv;
      s += `<path d="M${x1},${y1}Q${cx},${cy} ${x2},${y2}" fill="none" stroke="${neg ? "var(--red)" : "var(--mute)"}" stroke-width="${w.toFixed(1)}" ${bond < 0.3 ? 'stroke-dasharray="4 3"' : ""} opacity=".55" marker-end="url(#ah)"><title>${e[4]}${neg ? " (negative)" : ""}: ${e[5]}</title></path>`;
    });
    NODES.forEach((n) => {
      const q = R.n[n], [x, y] = POS[n], c = tone3(ratio(q));
      s += `<g><circle cx="${x}" cy="${y}" r="${rad(q)}" fill="${c}" fill-opacity=".18" stroke="${c}" stroke-width="2.5"><title>${n}: C ${q.C}, K ${q.K}, S ${q.S}, A ${q.A}, V ${f(q.V, 2)}, bond ${f(q.b, 2)}</title></circle><text class="tk" x="${x}" y="${y + 4}" text-anchor="middle">${n}</text><text class="tl" x="${x}" y="${y + rad(q) + 13}" text-anchor="middle">S/K ${f(ratio(q), 1)}</text></g>`;
    });
    $("map").innerHTML = s + "</svg>";
    $("mapYears").textContent = R.year;
    $("loops").innerHTML = LOOPS.map((l) => {
      const v = l.nodes.reduce((a, n) => a + ratio(R.n[n]), 0) / l.nodes.length;
      const st = v < 0.85 ? "turning freely" : v < 1.5 ? "turning with friction" : "grinding";
      return `<div class="loop"><b style="color:${tone3(v)}">${l.id}</b><div><strong>${l.name}</strong> <span>${st}, mean S/K ${f(v, 1)}</span><br><span>${l.nodes.join(" → ")} → ${l.nodes[0]}</span></div></div>`;
    }).join("");
  }

  /* ---------- chart: S/K, mean bond and the JUNO verdict strip ---------- */
  function drawChart(rows, S) {
    const W = 520, H = 250, L = 34, Rr = 10, x0 = rows[0].year, x1 = rows[rows.length - 1].year;
    const X = (y) => L + ((y - x0) / Math.max(1, x1 - x0)) * (W - L - Rr);
    const skMax = Math.min(6, Math.max(2, ...rows.map((r) => r.sk)));
    const Ys = (v) => 26 + (1 - Math.min(v, skMax) / skMax) * 104;
    const bMax = Math.max(0.6, ...rows.map((r) => r.b));
    const Yb = (v) => 176 + (1 - v / bMax) * 44;
    const path = (rs, fn) => rs.map((r, i) => (i ? "L" : "M") + X(r.year).toFixed(1) + "," + fn(r).toFixed(1)).join("");
    let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="S/K ratio, mean bond and JUNO v1.2-Final verdict over time">`;
    const a = S.A.year, b = S.B.year;
    s += `<rect x="${X(a)}" y="6" width="${Math.max(3, X(b) - X(a))}" height="216" fill="var(--teal)" opacity=".12"/>`;
    s += `<line x1="${L}" x2="${W - Rr}" y1="${Ys(1)}" y2="${Ys(1)}" stroke="var(--red)" stroke-dasharray="4 3" opacity=".7"/><text class="t" x="${L - 4}" y="${Ys(1) + 3}" text-anchor="end" style="fill:var(--red)">1</text>`;
    for (let v = 0; v <= skMax; v += skMax > 4 ? 2 : 1) if (v !== 1) s += `<text class="t" x="${L - 4}" y="${Ys(v) + 3}" text-anchor="end">${v}</text><line x1="${L}" x2="${W - Rr}" y1="${Ys(v)}" y2="${Ys(v)}" stroke="var(--line)" opacity=".6"/>`;
    const win = rows.filter((r) => r.year >= a && r.year <= b);
    s += `<path d="${path(rows, (r) => Ys(r.sk))}" fill="none" stroke="var(--mute)" stroke-width="1.2" opacity=".6"/>`;
    s += `<path d="${path(win, (r) => Ys(r.sk))}" fill="none" stroke="var(--amber)" stroke-width="2.4"/>`;
    s += `<path d="${path(rows, (r) => Yb(r.b))}" fill="none" stroke="var(--mute)" stroke-width="1.2" opacity=".6"/><path d="${path(win, (r) => Yb(r.b))}" fill="none" stroke="var(--teal)" stroke-width="2.2"/>`;
    s += `<text class="t" x="${L - 4}" y="${Yb(bMax) + 3}" text-anchor="end">${f(bMax, 1)}</text><text class="t" x="${L - 4}" y="${Yb(0) + 3}" text-anchor="end">0</text><text class="t" x="${L}" y="170">MEAN BOND B̄</text>`;
    /* verdict strip: one block per scored year, from the year to the next scored year */
    rows.forEach((r, i) => {
      const xa = X(r.year), xb = i < rows.length - 1 ? X(rows[i + 1].year) : W - Rr;
      s += `<rect x="${xa.toFixed(1)}" y="226" width="${Math.max(1, xb - xa).toFixed(1)}" height="8" fill="${REGIME_COLOUR[r.regime]}"><title>${r.year}: ${r.regime}</title></rect>`;
    });
    const mark = (r, t, col, dy) => `<circle cx="${X(r.year)}" cy="${Ys(r.sk)}" r="4.2" fill="${col}" stroke="var(--panel)" stroke-width="1.5"/><text class="tl" x="${Math.min(W - 30, Math.max(L + 10, X(r.year)))}" y="${Ys(r.sk) + dy}" text-anchor="middle">${t} ${r.year}</text>`;
    s += mark(S.peak, "peak", "var(--red)", -9);
    if (S.rup[1].year !== S.peak.year) s += mark(S.rup[1], "turn", "var(--teal)", 16);
    [x0, x1].forEach((y) => { s += `<text class="t" x="${X(y)}" y="${H - 2}" text-anchor="${y === x0 ? "start" : "end"}">${y}</text>`; });
    $("chart").innerHTML = s + "</svg>";
    const seen = new Set(rows.map((r) => r.regime));
    $("rlegend").innerHTML = Object.keys(REGIME_COLOUR).filter((k) => seen.has(k)).map((k) => `<span><i style="background:${REGIME_COLOUR[k]}"></i>${k}</span>`).join("");
  }

  /* ---------- story ---------- */
  let seed = 1, cur = null;
  function chip(id, r) {
    const c = $(id);
    c.textContent = r.regime;
    c.title = `JUNO v1.2-Final: ${r.regime}. Basin reading: ${r.basin}.`;
    c.style.setProperty("--rc", REGIME_COLOUR[r.regime]);
  }
  function render() {
    const soc = $("soc").value, rows = series[soc], ia = +$("y0").value, ib = +$("y1").value;
    $("y0v").textContent = rows[ia].year;
    $("y1v").textContent = rows[ib].year;
    chip("y0r", rows[ia]);
    chip("y1r", rows[ib]);
    const g = N.build(soc, rows, ia, ib, $("tone").value, $("plot").value, seed);
    cur = { g, soc };
    let h = `<div class="kicker">${PLOTNAME[g.plot]}</div><h2>${esc(g.title)}</h2><div class="sub">${esc(g.sub)}</div>`;
    g.P.forEach((p) => { h += `<div class="para"><div class="y">${p[0]}</div><p>${esc(p[1])}</p></div>`; });
    h += `<div class="moves"><h3>Critical moves</h3><ol>${g.M.map((m) => `<li><b>${esc(m[0])}</b> ${esc(m[1])}</li>`).join("")}</ol></div><p class="close">${esc(g.close)}</p>`;
    const r = g.refl;
    h += `<section class="refl"><h3>Systemic reflection and stakeholder notes</h3><h4>First principles</h4><ul>${r.principles.map((x) => `<li>${esc(x)}</li>`).join("")}</ul><h4>Core wisdom</h4><ul>${r.wisdom.map((x) => `<li>${esc(x)}</li>`).join("")}</ul><h4>Leverage points</h4><ul>${r.leverage.map((x) => `<li>${esc(x)}</li>`).join("")}</ul><h4>Stakeholder resonances</h4><div class="two"><div><b>Visionaries</b>${esc(r.vis)}</div><div><b>Pragmatists</b>${esc(r.prag)}</div></div></section>`;
    $("story").innerHTML = h;
    drawChart(rows, g.S);
    drawMap(g.S.B);
    const A = g.S.A, B = g.S.B;
    $("parts").innerHTML = `<table><tr><th>Node</th><th>S/K start</th><th>S/K end</th><th>Value Δ</th></tr>` + NODES.map((n) => {
      const a = ratio(A.n[n]), b = ratio(B.n[n]), dv = B.n[n].V - A.n[n].V;
      return `<tr><td class="n">${n}</td><td>${f(a, 1)}</td><td class="${b < a ? "up" : b > a ? "dn" : ""}">${f(b, 1)}</td><td class="${dv > 0 ? "up" : dv < 0 ? "dn" : ""}">${dv > 0 ? "+" : ""}${f(dv, 1)}</td></tr>`;
    }).join("") + "</table>";
    $("evid").innerHTML = g.ev.map((e) => `<tr><td>${esc(e[0])}</td><td>${esc(e[1])}</td></tr>`).join("");
  }
  function mapJSON() {
    const { g } = cur, B = g.S.B;
    const id = (n) => "n" + (NODES.indexOf(n) + 1);
    const nodes = NODES.map((n, i) => {
      const slow = SLOW.includes(n), q = B.n[n];
      return { id: "n" + (i + 1), label: n, shape: slow ? "box" : "ellipse",
        color: slow ? { background: "#CCFBF1", border: "#14B8A6" } : { background: "#DBEAFE", border: "#3B82F6" },
        borderWidth: q.S / q.K > 1.5 ? 2.5 : 1,
        x: Math.round((POS[n][0] - 260) * 1.9), y: Math.round((POS[n][1] - 170) * 2.4),
        description: `${ROLE[n].cap}: ${ROLE[n].what}. In ${B.year}: capacity ${q.K}, stress ${q.S}, coherence ${q.C}, abstraction ${q.A}. JUNO v1.2-Final reads the year as ${B.regime}. [n${i + 1}]` };
    });
    const edges = EDGES.map((e) => ({ id: e[0], from: id(e[1]), to: id(e[2]), width: Math.round(2 + 5 * edgeBond(B, e[1], e[2])), lag: SLOW.includes(e[1]) ? 4 : 1,
      color: { color: e[3] < 0 ? "#991B1B" : "#1E40AF" }, label: `${e[4]}\n${e[3] < 0 ? "-" : "+"}\nLag: ${SLOW.includes(e[1]) ? "Years" : "Months"}`, description: `${e[5]} [${e[0]}]` }));
    const loops = LOOPS.map((l) => ({ id: l.id, name: l.name, type: l.type, description: `${l.text} [${l.id}]`, nodeIds: l.nodes.map(id), edgeIds: l.edges }));
    const AR = { rebirth: ["Limits to Growth", [0, 3]], tragedy: ["Shifting the Burden", [1, 3]], quest: ["Success to the Successful", [0, 4]], monster: ["Escalation", [2, 1]], voyage: ["Fixes that Fail", [1, 4]], vigil: ["Limits to Growth", [0]] }[g.plot];
    const ls = AR[1].map((i) => LOOPS[i]);
    return JSON.stringify({ metadata: { topic: g.title, formalism: JUNO.FORMALISM, panel: `${panel.meta.id} ${panel.meta.version}` }, nodes, edges, loops,
      archetypes: [{ id: "arch1", name: AR[0], description: `This is the pattern that best fits the ${PLOTNAME[g.plot]} arc found in the ${sn(cur.soc)} scores for ${g.S.A.year} to ${B.year}.`, nodeIds: [...new Set(ls.flatMap((l) => l.nodes.map(id)))], edgeIds: [...new Set(ls.flatMap((l) => l.edges))] }] }, null, 2);
  }
  function toast(t) { const e = $("toast"); e.textContent = t; e.classList.add("on"); setTimeout(() => e.classList.remove("on"), 1800); }
  function copy(t, msg) {
    const fb = () => { const a = document.createElement("textarea"); a.value = t; document.body.appendChild(a); a.select(); try { document.execCommand("copy"); toast(msg); } catch (e) { toast("Select and copy manually"); } a.remove(); };
    if (navigator.clipboard && navigator.clipboard.writeText) navigator.clipboard.writeText(t).then(() => toast(msg), fb); else fb();
  }
  const nearest = (rows, y) => rows.reduce((bi, r, i) => (Math.abs(r.year - y) < Math.abs(rows[bi].year - y) ? i : bi), 0);
  function setWindow(soc) {
    const rows = series[soc];
    $("y0").max = $("y1").max = rows.length - 1;
    let a = Math.max(0, rows.length - 41), b = rows.length - 1;
    if (soc === "Germany") { a = nearest(rows, 1914); b = nearest(rows, 1955); }
    $("y0").value = a; $("y1").value = b;
  }

  /* ---------- blind-file game ---------- */
  const L = "ABCD";
  const G = { mode: "line", diff: "easy", arm: "game", seed: 0, deal: null };
  const pill = (arm) => `<span class="pill ${arm === "real" ? "ok" : "no"}">${arm === "real" ? "real" : "control"}</span>`;
  function keyHTML(g) {
    return (g.arm !== "game" ? `<p>${pill(g.arm)} ${ARMNOTE[g.arm]}</p>` : "") +
      `<table><tr><th>Slot</th><th>Society</th><th>Source series</th><th>True years</th><th>Verdicts in window, JUNO v1.2-Final</th></tr>${game.key(g).map((k) => `<tr><td class="n">${k.slot}</td><td>${esc(label(k.society))}</td><td>${esc(k.source)}</td><td>${k.y0} to ${k.y1}${g.diff === "mid" ? ` (shown shifted ${k.off > 0 ? "+" : ""}${k.off})` : ""}</td><td>${esc(k.verdicts)}</td></tr>`).join("")}</table>` +
      (g.mode === "box" ? `<p class="note">Decoys: ${g.decoys.map(label).join(", ")}</p>` : "");
  }
  function showRes(html) { const r = $("gRes"); r.hidden = false; r.innerHTML = html; }
  function renderGame() {
    const g = G.deal;
    $("gDealId").innerHTML = `Deal <b>${g.id}</b> · ${g.mode === "box" ? "4 boxes, 6 candidates" : "1 guest, " + g.candidates.length + " candidates"}`;
    const txt = game.blindFile(g);
    $("gFile").value = txt;
    $("gSize").textContent = `${(txt.length / 1024).toFixed(1)} KB, about ${Math.round(txt.length / 3.6 / 100) * 100} tokens`;
    $("gRes").hidden = true; $("gAns").value = "";
  }
  function newDeal(s) { G.seed = s != null ? s : Math.floor(Math.random() * 90000) + 10000; G.deal = game.deal(G.mode, G.diff, G.seed, G.arm); renderGame(); }
  function press(id, v) { $(id).querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", x.dataset.v === v)); }
  function seg(id, key) { $(id).querySelectorAll("button").forEach((b) => (b.onclick = () => { G[key] = b.dataset.v; press(id, G[key]); newDeal(G.seed); })); }
  function tab(w) {
    const g = w === "game";
    $("viewStory").hidden = g; $("viewGame").hidden = !g;
    $("tabStory").setAttribute("aria-selected", !g); $("tabGame").setAttribute("aria-selected", g);
    if (g && !G.deal) newDeal(48213);
  }

  function start() {
    series = N.buildSeries(panel, JUNO);
    game = N.createGame(series, panel, JUNO);
    const sel = $("soc");
    Object.keys(series).sort((a, b) => label(a).localeCompare(label(b))).forEach((s) => {
      const o = document.createElement("option"); const r = series[s];
      o.value = s; o.textContent = `${label(s)} (${r[0].year} to ${r[r.length - 1].year})`; sel.appendChild(o);
    });
    sel.value = "Germany"; setWindow("Germany");
    sel.onchange = () => { setWindow(sel.value); render(); };
    $("y0").oninput = () => { if (+$("y0").value >= +$("y1").value) $("y0").value = Math.max(0, +$("y1").value - 2); render(); };
    $("y1").oninput = () => { if (+$("y1").value <= +$("y0").value) $("y1").value = Math.min(+$("y1").max, +$("y0").value + 2); render(); };
    $("tone").onchange = $("plot").onchange = render;
    $("retell").onclick = () => { seed++; render(); };
    $("copyStory").onclick = () => copy(N.storyText(cur.g), "Story copied");
    $("copyMap").onclick = () => copy(mapJSON(), "Map JSON copied");
    seg("gMode", "mode"); seg("gDiff", "diff"); seg("gArm", "arm");
    $("gDeal").onclick = () => newDeal();
    $("gCopy").onclick = () => copy($("gFile").value, "Blind file copied");
    $("gDl").onclick = () => { try { const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([$("gFile").value], { type: "text/markdown" })); a.download = `cams-blind-${G.deal.id}.md`; document.body.appendChild(a); a.click(); a.remove(); } catch (e) { toast("Download blocked, use Copy"); } };
    $("gScore").onclick = () => {
      const r = game.score(G.deal, $("gAns").value);
      if (r.err) { showRes(`<p>${esc(r.err)}</p>`); return; }
      const an = G.deal.arm !== "game" ? `<p>${pill(G.deal.arm)} ${ARMNOTE[G.deal.arm]}${G.deal.arm !== "real" ? " The score below shows only whether the model named the source society, which a control does not test. Read the panel notes for the claim type this control targets." : ""}</p>` : "";
      showRes(an + `<h3>Score ${r.pts} of ${r.max}</h3><table><tr><th>Slot</th><th>Model said</th><th>Truth</th><th></th></tr>${r.rows.map((x) => `<tr><td class="n">${x[0]}</td><td>${esc(label(x[1]))}${x[4] != null ? ` (${esc(x[4])})` : ""}</td><td>${esc(label(x[2]))}</td><td><span class="pill ${x[3] ? "ok" : "no"}">${x[3] ? "correct" : x[5] || "miss"}</span></td></tr>`).join("")}</table>`);
    };
    $("gReveal").onclick = () => showRes(`<h3>The key</h3>${keyHTML(G.deal)}`);
    $("gLoadBtn").onclick = () => { $("gLoadWrap").hidden = !$("gLoadWrap").hidden; };
    $("gLoadGo").onclick = () => {
      const p = game.parseDealId($("gLoadIn").value);
      if (p.legacy) { toast("That ID is from the older Aha! Story Maker, which dealt from a different pool"); return; }
      if (!p.mode) { toast("Deal ID looks like N-LE-1-48213 or N-LE-1-48213-2"); return; }
      G.mode = p.mode; G.diff = p.diff; G.arm = p.arm;
      press("gArm", G.arm); press("gMode", G.mode); press("gDiff", G.diff);
      newDeal(p.seed); $("gLoadWrap").hidden = true;
    };
    $("tabStory").onclick = () => tab("story");
    $("tabGame").onclick = () => tab("game");
    const m = panel.meta;
    $("panelInfo").textContent = `${m.id} ${m.version}, built ${m.built}: ${m.societies} societies, ${Number(m.observations).toLocaleString("en-AU")} society-years, ${m.yearMin} to ${m.yearMax}`;
    $("coreInfo").textContent = `${JUNO.FORMALISM}, kernel ${JUNO.KERNEL_VERSION}; Narratives ${N.TOOL_VERSION}`;
    $("boot").hidden = true;
    $("app").hidden = false;
    render();
  }

  if (!N || !JUNO) { boot("The shared core did not load, so Narratives cannot start.", true); return; }
  fetch(PANEL_URL)
    .then((r) => { if (!r.ok) throw new Error(r.status + " " + r.statusText); return r.json(); })
    .then((p) => fetch(COMPANION_URL).then((r) => (r.ok ? r.json() : null)).catch(() => null)
      .then((c) => { panel = JUNO.mergePanels(p, c); start(); }))
    .catch((e) => boot(`Could not load the shared panel (${e.message}). Narratives needs ${PANEL_URL}.`, true));
})();
