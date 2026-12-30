/* Social Cognition in Real Time. One frame per recorded observation.
   The decorative motion inside a node never changes the underlying scores. */
(function () {
  "use strict";

  const T = window.CamsTrajectory;
  const {NODES, SOCIETIES} = T;
  const el = id => document.getElementById("sc-" + id);
  const cache = new Map();
  let society, series, points = [], idx = 0, selected = "Helm", maxAbs = 1;
  let timer, request = 0;
  const brains = {};
  const reduced = window.matchMedia("(prefers-reduced-motion: reduce)");
  const formats = [0, 1, 2, 3, 4].map(digits => new Intl.NumberFormat("en-AU", {
    minimumFractionDigits: digits, maximumFractionDigits: digits, useGrouping: false
  }));
  const fmt = (v, digits = 2) => {
    const result = formats[digits].format(Number(Math.abs(v).toFixed(9)));
    return v < 0 && Number(result) ? "−" + result : result;
  };
  const signed = (v, digits) => (v > 0 && Number(fmt(v, digits)) ? "+" : "") + fmt(v, digits);
  const firstIndex = () => el("from").value === "previous" ? Math.max(0, idx - 1) : Number(el("from").value);

  const ORDER = ["Helm", "Shield", "Flow", "Hands", "Craft", "Stewards", "Lore", "Archive"];
  const IDENT = {
    Helm: "#e05a4d", Shield: "#e8806f", Flow: "#e6b422", Hands: "#9aa3a6", Craft: "#3fc7a8",
    Stewards: "#e8923c", Lore: "#b07fce", Archive: "#5aa6e0",
  };
  const FUNC = { Helm: "executive attention", Shield: "threat monitoring", Flow: "circulation", Hands: "execution", Craft: "skilled production", Stewards: "resource governance", Lore: "meaning-making", Archive: "memory" };

  // deterministic RNG so each sub-brain has a stable shape
  function rng(seed) { return function () { seed |= 0; seed = (seed + 0x6D2B79F5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }
  function buildBrain(seed) {
    const r = rng(seed), N = 7, pts = [];
    for (let i = 0; i < N; i++) {
      // two-lobe blob in unit coords
      const lobe = i % 2 ? 0.42 : -0.42;
      pts.push({ x: lobe + (r() - 0.5) * 0.7, y: (r() - 0.5) * 1.3, ph: r() * 6.28 });
    }
    const edges = [];
    for (let i = 0; i < N; i++) {
      const d = pts.map((p, j) => ({ j, l: Math.hypot(p.x - pts[i].x, p.y - pts[i].y) })).filter((o) => o.j !== i).sort((a, b) => a.l - b.l);
      for (let k = 0; k < 2; k++) { const j = d[k].j; if (!edges.some((e) => (e[0] === j && e[1] === i))) edges.push([i, j, d[k].l]); }
    }
    return { pts, edges };
  }
  ORDER.forEach((n, k) => { brains[n] = buildBrain(k * 1013 + 7); });

  function setOptions(id, options) {
    el(id).options.length = 0;
    el(id).append(...options);
  }

  async function loadSociety(name, options = {}) {
    const ticket = ++request;
    setPlaying(false);
    el("fallback").hidden = true;
    el("society").value = name;
    for (const id of ["export", "play", "slider", "from", "to"]) el(id).disabled = true;
    try {
      if (!cache.has(name)) {
        const response = await fetch(SOCIETIES[name]);
        if (!response.ok) throw new Error("HTTP " + response.status);
        cache.set(name, T.readSeries(await response.text()));
      }
      if (ticket !== request) return;
      society = name;
      series = cache.get(name);
      points = series.points;
      const abs = points.flatMap(p => NODES.map(n => Math.abs(p.nodes[n].sigma))).sort((a, b) => a - b);
      maxAbs = Math.max(abs[Math.floor(abs.length * 0.8)], 1);

      let saved;
      try { saved = Number(localStorage.getItem("sc-year-" + name)); } catch (_) { /* optional */ }
      const end = points.findIndex(p => p.year === (options.to ?? saved));
      idx = end < 0 ? points.length - 1 : end;
      const start = points.findIndex(p => p.year === options.from);
      const years = points.map((p, i) => new Option(p.year, i));
      setOptions("to", years);
      setOptions("from", [new Option("Previous", "previous"), ...years.map(o => o.cloneNode(true))]);
      el("from").value = start < 0 || start > idx ? "previous" : String(start);
      el("slider").max = points.length - 1;
      el("first").textContent = points[0].year;
      el("last").textContent = points[points.length - 1].year;
      el("source").href = SOCIETIES[name];
      el("coverage").textContent = name + " · " + points.length + " complete observations · " +
        (points.length - 1) + " intervals";
      const warnings = [];
      if (series.excluded.length) warnings.push("Omitted incomplete or invalid observations (" +
        series.excluded.map(item => item.year).join(", ") + ").");
      if (series.lowYears.length) warnings.push(series.lowYears.length +
        " observations contain scores below 1. Explicit zeros are retained. Check the source scale before interpreting them.");
      el("warnings").textContent = warnings.join(" ");
      el("warnings").hidden = !warnings.length;
      if (options.node) selected = options.node;
      renderReadout();
    } catch (err) {
      if (ticket !== request) return;
      el("society").value = society || "";
      el("fallback").hidden = false;
      el("fallback").textContent = "Could not load " + name + " (" + err.message + ")." +
        (society ? " Showing " + society + "." : "");
    } finally {
      if (ticket === request && points.length) {
        for (const id of ["export", "slider", "from", "to"]) el(id).disabled = false;
        el("play").disabled = points.length < 2;
      }
    }
  }

  function sigColor(t, alpha) {
    t = Math.max(-1, Math.min(1, t)); let r, g, b;
    if (t >= 0) { const u = Math.pow(t, 0.7); r = 19 + 131 * u; g = 32 + 188 * u; b = 42 + 173 * u; }
    else { const u = Math.pow(-t, 0.7); r = 19 + 205 * u; g = 32 + 38 * u; b = 42 + 10 * u; }
    return `rgba(${r | 0},${g | 0},${b | 0},${alpha})`;
  }

  // ── render ────────────────────────────────────────────────────────────────
  function draw(now) {
    const cv = document.getElementById("sc-field");
    if (!points.length) return;
    const dpr = window.devicePixelRatio || 1, W = cv.clientWidth, H = cv.clientHeight;
    if (!W || !H) return;
    if (cv.width !== Math.round(W * dpr) || cv.height !== Math.round(H * dpr)) {
      cv.width = Math.round(W * dpr);
      cv.height = Math.round(H * dpr);
    }
    const g = cv.getContext("2d"); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, W, H);
    const cx = W / 2, cy = H / 2, R = Math.min(W, H) * 0.33;
    const point = points[idx];
    const pos = {}, tt = {};
    ORDER.forEach((n, k) => { const ang = (-90 + k * 45) * Math.PI / 180; pos[n] = { x: cx + R * Math.cos(ang), y: cy + R * Math.sin(ang) }; tt[n] = point.nodes[n].sigma / maxAbs; });

    // loop-side wash: cool slow-loop (left), warm fast-loop (right)
    const lg = g.createLinearGradient(cx - R, 0, cx + R, 0);
    lg.addColorStop(0, "rgba(90,166,224,0.045)"); lg.addColorStop(0.5, "rgba(0,0,0,0)"); lg.addColorStop(1, "rgba(224,90,77,0.045)");
    g.fillStyle = lg; g.beginPath(); g.arc(cx, cy, R + 70, 0, 7); g.fill();

    // The JUNO view uses the actual derived weights, independently of σ.
    if (el("links").value === "bonds") {
      for (const {a, b, weight} of point.bonds) {
        if (!weight) continue;
        const focus = a === selected || b === selected;
        g.strokeStyle = `rgba(136,199,212,${weight * (focus ? 0.98 : 0.44)})`;
        g.lineWidth = 0.4 + 4 * weight;
        g.beginPath(); g.moveTo(pos[a].x, pos[a].y); g.lineTo(pos[b].x, pos[b].y); g.stroke();
      }
    } else {
      for (let i = 0; i < 8; i++) for (let j = i + 1; j < 8; j++) {
        const a = ORDER[i], b = ORDER[j];
        if (tt[a] > 0.08 && tt[b] > 0.08) {
          const w = Math.min(1, tt[a], tt[b]);
          const pulse = 0.5 + 0.5 * Math.sin(now / 600 + i + j);
          g.strokeStyle = `rgba(111,179,192,${(w * 0.42 * (0.6 + 0.4 * pulse)).toFixed(3)})`;
          g.lineWidth = 0.5 + w * 2.6;
          g.beginPath(); g.moveTo(pos[a].x, pos[a].y); g.lineTo(pos[b].x, pos[b].y); g.stroke();
        }
      }
    }

    // sub-brains
    ORDER.forEach((n) => {
      const t = tt[n], mag = Math.min(1, Math.abs(t)), p = pos[n];
      const br = Math.min(1, R / 185) * (20 + mag * 22);            // sub-brain radius
      const B = brains[n];
      // halo
      const grd = g.createRadialGradient(p.x, p.y, 2, p.x, p.y, br * 2.5);
      grd.addColorStop(0, sigColor(t, 0.45 + 0.4 * mag)); grd.addColorStop(0.45, sigColor(t, 0.16)); grd.addColorStop(1, "rgba(0,0,0,0)");
      g.fillStyle = grd; g.beginPath(); g.arc(p.x, p.y, br * 2.5, 0, 7); g.fill();
      // membrane: dark base + σ-tint so the body glows by activation
      g.fillStyle = "rgba(10,16,22,0.6)"; g.beginPath(); g.ellipse(p.x, p.y, br * 1.18, br * 1.32, 0, 0, 7); g.fill();
      g.fillStyle = sigColor(t, 0.12 + 0.5 * mag); g.beginPath(); g.ellipse(p.x, p.y, br * 1.18, br * 1.32, 0, 0, 7); g.fill();
      g.strokeStyle = IDENT[n]; g.globalAlpha = 0.85; g.lineWidth = n === selected ? 3 : 1.6;
      g.beginPath(); g.ellipse(p.x, p.y, br * 1.18, br * 1.32, 0, 0, 7); g.stroke(); g.globalAlpha = 1;
      // internal edges
      const P = B.pts.map((q) => ({ x: p.x + q.x * br, y: p.y + q.y * br, ph: q.ph }));
      g.lineWidth = 1;
      B.edges.forEach(([i, j]) => {
        const a = P[i], b = P[j];
        const fire = mag * (0.5 + 0.5 * Math.sin(now / 320 + a.ph + b.ph));
        g.strokeStyle = sigColor(t, 0.18 + 0.5 * fire * mag);
        g.beginPath(); g.moveTo(a.x, a.y); g.lineTo(b.x, b.y); g.stroke();
      });
      // internal neurons
      P.forEach((q) => {
        const flick = 0.55 + 0.45 * Math.sin(now / 300 + q.ph);
        const a = mag < 0.1 ? 0.28 : 0.45 + 0.55 * mag * flick;
        const rr = 1.6 + mag * 2.4 * (0.7 + 0.3 * flick);
        g.fillStyle = sigColor(t, a); g.beginPath(); g.arc(q.x, q.y, rr, 0, 7); g.fill();
      });
      // Low magnitude can reflect either factor.
      if (mag < 0.1) {
        g.strokeStyle = "rgba(218,210,184,0.4)"; g.setLineDash([2, 3]); g.lineWidth = 1;
        g.beginPath(); g.ellipse(p.x, p.y, br * 1.4, br * 1.55, 0, 0, 7); g.stroke(); g.setLineDash([]);
      }
      // label
      const ly = p.y < cy - 4 ? Math.max(12, p.y - br * 1.45 - 8)
        : p.y > cy + 4 ? Math.min(H - 12, p.y + br * 1.45 + 10) : p.y + br * 1.45 + 10;
      g.fillStyle = "#EDE7D4"; g.font = "600 12px -apple-system, sans-serif"; g.textAlign = "center"; g.textBaseline = "middle";
      g.fillText(n, p.x, ly);
    });

    // unified-mind centre
    const sbar = point.sigma, tb = Math.max(-1, Math.min(1, sbar / maxAbs));
    const cpulse = 0.85 + 0.15 * Math.sin(now / 500);
    g.fillStyle = sigColor(tb, 0.10); g.beginPath(); g.arc(cx, cy, (24 + Math.abs(tb) * 20) * cpulse, 0, 7); g.fill();
    g.fillStyle = "#EDE7D4"; g.font = "700 11px -apple-system, sans-serif"; g.textAlign = "center"; g.textBaseline = "middle";
    g.fillText(society, cx, cy - 16, R * 1.25);
    g.font = "700 13px ui-monospace, monospace";
    g.fillText(point.year, cx, cy - 2);
    g.fillStyle = "#6FB3C0"; g.font = "600 9px ui-monospace, monospace"; g.fillText("σ̄ " + fmt(sbar, 1), cx, cy + 13);
  }

  // Traces share one scale, date axis and origin. Only measured years get dots.
  function renderTraces(start) {
    const metric = el("metric").value;
    const digits = metric === "bond" ? 3 : 1;
    const first = points[0].year, last = points[points.length - 1].year;
    const x = p => 4 + 292 * (p.year - first) / (last - first || 1);
    const peak = Math.max(...points.flatMap(p => NODES.map(n => Math.abs(p.nodes[n][metric])))) || 1;
    const low = metric === "bond" || metric === "integration" ? 0 : -peak;
    const y = v => 35 - 32 * (v - low) / (peak - low);
    const a = points[start], b = points[idx];
    const range = last === first ? first : '<b>' + first + '</b><b>' + last + '</b>';
    el("heading").innerHTML = '<span>Function</span><span>' + range +
      '</span><span>' + a.year + '</span><span>' + b.year + '</span><span>Δ</span>';
    for (const n of NODES) {
      const button = el("row-" + n);
      const value = p => p.nodes[n][metric];
      const coord = p => x(p).toFixed(2) + "," + y(value(p)).toFixed(2);
      let solid = "", gaps = "";
      points.forEach((p, i) => {
        if (i && p.year - points[i - 1].year > 1) {
          gaps += "M" + coord(points[i - 1]) + "L" + coord(p);
          solid += "M" + coord(p);
        } else solid += (i ? "L" : "M") + coord(p);
      });
      const diff = value(b) - value(a);
      const colour = IDENT[n];
      const marker = (p, fill) => '<circle cx="' + x(p) + '" cy="' + y(value(p)) +
        '" r="3" stroke="white" stroke-width="1.5" fill="' + fill + '"/>';
      button.setAttribute("aria-pressed", n === selected);
      button.setAttribute("aria-label", n + ", " + el("metric").selectedOptions[0].text + ", " +
        a.year + " " + fmt(value(a), digits) + ", " + b.year + " " + fmt(value(b), digits) +
        ", change " + signed(diff, digits));
      button.innerHTML = `<span><i style="background:${colour}"></i>${n}</span>
        <svg aria-hidden="true" viewBox="0 0 300 38" preserveAspectRatio="none">
          <rect x="${x(a)}" width="${x(b) - x(a)}" height="38" fill="#cdeef8" opacity=".1"/>
          <path d="M0 ${y(0)}H300" stroke="#536473" stroke-width=".8"/>
          <g stroke="${colour}" stroke-width="1.6" fill="none">
            <path d="${solid}" vector-effect="non-scaling-stroke"/>
            <path d="${gaps}" vector-effect="non-scaling-stroke" stroke-dasharray="2 2"/>
          </g>
          ${marker(a, "#131c24")}${marker(b, colour)}
        </svg><span>${fmt(value(a), digits)}</span><span>${fmt(value(b), digits)}</span>
        <span class="${diff < 0 ? "sc-down" : "sc-up"}">${signed(diff, digits)}</span>`;
    }
    el("scale").textContent = "Select a row for details. Shared scale " + fmt(low, digits) + " to " +
      fmt(peak, digits) + ". The two markers show your dates. Dashes span gaps longer than a year.";
  }

  function table(a, b, heading, rows) {
    return `<table><thead><tr><th scope="col">${heading}</th><th scope="col">${a.year}</th>
      <th scope="col">${b.year}</th><th scope="col">Δ</th></tr></thead><tbody>` +
      rows.map(([label, v, w, digits]) => `<tr><th scope="row">${label}</th>
        <td>${fmt(v, digits)}</td><td>${fmt(w, digits)}</td><td>${signed(w - v, digits)}</td></tr>`).join("") +
      "</tbody></table>";
  }

  function renderFocus(a, b, span) {
    const left = a.nodes[selected], right = b.nodes[selected], change = span.nodes[selected];
    el("focus").textContent = selected + " · " + FUNC[selected];
    el("regime").textContent = a.year + " · " + left.description + " (median A × C " + fmt(a.median) +
      "). " + b.year + " · " + right.description + " (median " + fmt(b.median) + ").";
    const fields = [["Activation σ", "sigma"], ["Integration A × C", "integration"],
      ["Abstraction A", "A"], ["Coherence C", "C"],
      ["Margin K − S", "margin"], ["Capacity K", "K"], ["Stress S", "S"],
      ["Node value V", "value"], ["Mean bond", "bond", 3]];
    el("factors").innerHTML = table(a, b, selected, fields.map(([label, key, digits]) =>
      [label, left[key], right[key], digits]));
    el("attribution").textContent = "Capacity contributed " + signed(change.capacity) +
      ", stress " + signed(change.stress) + " and integration " + signed(change.integration) +
      " to the change in σ.";
    const pairs = [];
    b.bonds.forEach((edge, i) => {
      if (edge.a === selected || edge.b === selected) {
        pairs.push([edge.a === selected ? edge.b : edge.a, a.bonds[i].weight, edge.weight, 3]);
      }
    });
    el("pairs").innerHTML = table(a, b, "With", pairs);
  }

  function renderReadout() {
    if (!points.length) return;
    if (firstIndex() > idx) el("from").value = "previous";
    const start = firstIndex(), a = points[start], b = points[idx];
    const span = T.trace(points, start, idx);
    try { localStorage.setItem("sc-year-" + society, b.year); } catch (_) { /* optional */ }
    el("to").value = el("slider").value = idx;
    el("slider").setAttribute("aria-valuetext", b.year);
    renderTraces(start);
    renderFocus(a, b, span);

    const stats = [["Mean σ", a.sigma, b.sigma], ["Mean V", a.value, b.value],
      ["Stress > capacity", a.deficits.length + "/8", b.deficits.length + "/8"],
      ["Mean bond", a.bond, b.bond, 3]];
    el("stats").innerHTML = stats.map(([label, v, w, digits]) => {
      const print = x => typeof x === "number" ? fmt(x, digits) : x;
      return `<div class="stat"><small>${label}</small><strong>${print(v)} to ${print(w)}</strong></div>`;
    }).join("");
    el("interval").textContent = society + " · " + a.year + " to " + b.year;
    const deltas = NODES.map(n => span.nodes[n].delta);
    const moves = [Math.max(0, ...deltas), Math.min(0, ...deltas)].filter(x => Math.abs(x) > 1e-9);
    const describeMove = delta => NODES.filter(n => Math.abs(span.nodes[n].delta - delta) < 1e-9)
      .join(", ") + " (" + signed(delta) + ")";
    const story = [];
    if (start === idx) story.push("One observation. Choose two different years to measure change.");
    else if (!moves.length) story.push("All eight functions finish at their starting activation.");
    else story.push("Mean activation changed by " + signed(span.level) + ". The largest " +
      (moves.length === 2 ? "rise and fall were " : "change was ") +
      moves.map(describeMove).join(" and ") + ".");
    if (span.entered.length) story.push("Stress now exceeds capacity in " + span.entered.join(", ") + ".");
    if (span.left.length) story.push("Deficits cleared in " + span.left.join(", ") + ".");
    el("story").textContent = story.join(" ");
    const summary = [["Mean shift in σ", signed(span.level)], ["Redistribution (RMS)", fmt(span.shape)],
      ["Endpoint distance (RMS)", fmt(span.distance)], ["Observed path length", fmt(span.length)],
      ["Change across 28 bonds (RMS)", fmt(span.bondDistance, 4)]];
    el("geometry").innerHTML = summary.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join("");
    el("caution").hidden = !span.masked.length && !span.maskedSteps;
    el("caution").textContent = "Activation rose while the deficit deepened in " + span.masked.join(", ") +
      ". Falling A × C pulled the negative signal towards zero. Check the margin before inferring recovery.";
    if (idx - start > 1) {
      const detail = span.maskedSteps + " of " + (8 * (idx - start)) +
        " individual function changes showed rising activation alongside a deepening deficit.";
      if (!span.masked.length) el("caution").textContent = detail;
      else if (span.maskedSteps) el("caution").textContent += " " + detail;
    }
    const f = span.fastest;
    el("path").textContent = f ? (idx - start === 1 ? "This interval" :
      "The fastest observed interval (" + f.from + "–" + f.to + ")") +
      " averaged " + fmt(f.rate) + " σ units of movement per year." : "";
    if (span.furthest && idx - start > 1) {
      el("path").textContent += " The greatest distance from " + a.year + " was " + fmt(span.furthest.distance) +
        " in " + span.furthest.year + ".";
    }
    el("pooling").textContent = "In " + b.year + ", averaging the eight σ values gives " + fmt(b.sigma) +
      ". Averaging A, C and K − S first gives " + fmt(b.pooled) + ". The residual is " + signed(b.residual) + ".";
    el("field").setAttribute("aria-label", society + " in " + b.year + ". Stress exceeds capacity in " +
      (b.deficits.join(", ") || "no function") + ". Mean modelled bond " + fmt(b.bond, 3) + ".");
    draw(0);
  }

  function setPlaying(on) {
    clearInterval(timer);
    timer = null;
    if (on && points.length > 1) {
      if (idx === points.length - 1) {
        idx = el("from").value === "previous" ? 0 : firstIndex();
        if (idx === points.length - 1) idx = 0;
        renderReadout();
      }
      timer = setInterval(() => {
        idx++;
        renderReadout();
        if (idx === points.length - 1) setPlaying(false);
      }, 640);
    }
    el("play").textContent = timer ? "Pause" : "Play";
  }

  function download() {
    const payload = {source: SOCIETIES[society], order: NODES, ...series,
      comparison: T.trace(points, firstIndex(), idx),
      intervals: points.slice(1).map((p, i) => T.compare(points[i], p))};
    const blob = new Blob([JSON.stringify(payload, null, 2)], {type: "application/json"});
    const link = document.createElement("a");
    link.href = URL.createObjectURL(blob);
    link.download = society.replace(/ /g, "_") + "_CAMS_trajectory.json";
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  }

  function boot() {
    setOptions("society", Object.keys(SOCIETIES).sort().map(n => new Option(n, n)));
    for (const n of NODES) {
      const row = document.createElement("button");
      row.id = "sc-row-" + n;
      row.className = "sc-row";
      row.addEventListener("click", () => {
        selected = n;
        renderReadout();
      });
      el("traces").append(row);
    }
    for (const id of ["to", "slider"]) {
      el(id).addEventListener("input", e => {
        setPlaying(false);
        idx = Number(e.target.value);
        renderReadout();
      });
    }
    el("from").addEventListener("change", () => {
      setPlaying(false);
      idx = Math.max(idx, firstIndex());
      renderReadout();
    });
    el("metric").addEventListener("change", renderReadout);
    el("links").addEventListener("change", () => draw(0));
    el("play").addEventListener("click", () => setPlaying(!timer));
    el("society").addEventListener("change", e => loadSociety(e.target.value));
    el("example").addEventListener("click", () => {
      el("metric").value = "sigma";
      loadSociety("Australia", {from: 1973, to: 1994, node: "Flow"});
    });
    el("masked").addEventListener("click", () => {
      el("metric").value = "sigma";
      loadSociety("Germany", {from: 1944, to: 1945, node: "Flow"});
    });
    el("export").addEventListener("click", download);
    loadSociety("Germany");
    window.addEventListener("resize", () => draw(0));
    function animate(now) {
      if (!reduced.matches) draw(now);
      requestAnimationFrame(animate);
    }
    requestAnimationFrame(animate);
  }
  boot();
})();
