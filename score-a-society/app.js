/* Score a Society: page script.
 *
 * Route 1 calls the same live scoring service as the CAMS Scorer (cams-scorer.js):
 * the Fly.io backend holds the Kimi key server-side and does the model calls. This
 * page sends only the site token, a soft gate that ships in public source (the
 * backend also rate-limits by IP). core/tests/score-a-society.test.mjs checks that
 * the address and token stay the same as the Scorer's.
 *
 * Every reading uses the shared kernel (window.JUNO, core/juno-v12.js) through
 * score-a-society/reader.js, on the shared panel (core/data/cams-panel-48.json).
 */
(function () {
  "use strict";

  var API_ENDPOINT = "https://cams-raw-scorer.fly.dev/api/cams/raw-run";
  var API_TOKEN = "EVW3r-pPd2Kugpl1TsvDaijJ1HzdepNZDwMiNm3WdUg";
  var PANEL_URL = "core/data/cams-panel-48.json";
  var MAX_YEARS = 10;

  var JUNO = window.JUNO, R = window.ScoreReader;
  var $ = function (id) { return document.getElementById(id); };
  var esc = function (x) {
    return String(x == null ? "" : x).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  };
  var fx = function (x, d) { return Number.isFinite(x) ? x.toFixed(d) : "–"; };

  var panel = null;
  var state = { read: [], entity: 0, yearIndex: 0, rawCsv: "", label: "" };
  var urls = { raw: null, reading: null };

  function setStatus(el, text, isErr) {
    el.textContent = text || "";
    el.classList.toggle("sas-err", !!isErr);
  }

  function setDownload(key, el, text, name) {
    if (urls[key]) URL.revokeObjectURL(urls[key]);
    urls[key] = null;
    if (!text) { el.removeAttribute("href"); el.setAttribute("aria-disabled", "true"); return; }
    urls[key] = URL.createObjectURL(new Blob([text], { type: "text/csv" }));
    el.href = urls[key];
    el.download = name;
    el.removeAttribute("aria-disabled");
  }

  function slug(s) { return String(s || "").replace(/[^A-Za-z0-9]+/g, "_").replace(/^_|_$/g, "") || "scores"; }

  /* ---------------- rendering ---------------- */

  function currentEntity() { return state.read[state.entity]; }

  function setVerdict(el, label) {
    el.textContent = label || " ";
    el.setAttribute("data-regime", label || "");
    el.title = label || "";
  }

  function renderYear() {
    var e = currentEntity();
    if (!e) return;
    var y = e.years[state.yearIndex];
    $("sas-year-out").textContent = y ? String(y.year) : " ";
    var r = y && y.reading;

    setVerdict($("sas-verdict"), r ? r.regime : "Not read");
    $("sas-basin").textContent = r ? r.basin : " ";

    var m = $("sas-metrics");
    if (r) {
      m.innerHTML = [
        ["V̄ mean node value", fx(r.Vbar, 2)],
        ["V min", fx(r.Vmin, 2) + " <small>" + esc(r.weakest) + "</small>"],
        ["s min activation", fx(r.smin, 3)],
        ["B̄ mean bond", fx(r.Bbar, 3)],
        ["λ₂ connectivity", fx(r.lambda2, 3)]
      ].map(function (p) { return "<div><dt>" + p[0] + "</dt><dd>" + p[1] + "</dd></div>"; }).join("");
    } else {
      m.innerHTML = "<div><dt>Not read</dt><dd>" + esc(y && y.invalid ? "a score is out of range" : "missing scores") + "</dd></div>";
    }

    var p = y && y.panel, cmp = $("sas-compare");
    if (p) {
      cmp.textContent = "The published panel reads " + p.society + " " + p.year + " as " + p.regime +
        " (V̄ " + fx(p.Vbar, 2) + ", B̄ " + fx(p.Bbar, 3) + ", λ₂ " + fx(p.lambda2, 3) + ")" +
        (r ? (r.regime === p.regime ? ", the same verdict as these scores." : ". These scores give a different verdict.") : ".");
    } else if (e.panelSociety) {
      cmp.textContent = "The published panel has " + e.panelSociety + " but not " + (y ? y.year : "this year") + ".";
    } else {
      cmp.textContent = "Not one of the panel's 48 societies, so there is no published reading to compare.";
    }

    var nodes = $("sas-nodes");
    if (r) {
      nodes.innerHTML = "<thead><tr><th>Node</th><th>C</th><th>K</th><th>S</th><th>A</th><th>V</th><th>s</th><th>Bond</th></tr></thead><tbody>" +
        R.RUBRIC_NODES.map(function (n) {
          var d = r.nodes.filter(function (x) { return x.node === n; })[0];
          return "<tr" + (n === r.weakest ? " class=\"sas-weak\"" : "") + "><td>" + esc(n) + "</td>" +
            [fx(d.C, 1), fx(d.K, 1), fx(d.S, 1), fx(d.A, 1), fx(d.V, 2), fx(d.s, 3), fx(d.bond, 4)]
              .map(function (v) { return "<td class=\"num\">" + v + "</td>"; }).join("") + "</tr>";
        }).join("") + "</tbody>";
    } else {
      nodes.innerHTML = "<tbody><tr><td>Not read. " + esc(y ? (y.invalid ? "A score is outside 0 to 10." : "Missing: " + y.missing.join(", ") + ".") : "") + "</td></tr></tbody>";
    }

    Array.prototype.forEach.call($("sas-years").querySelectorAll("tbody tr"), function (tr, i) {
      tr.classList.toggle("sas-sel", i === state.yearIndex);
    });
  }

  function renderEntity() {
    var e = currentEntity();
    var years = $("sas-years");
    years.innerHTML = "<thead><tr><th>Year</th><th>JUNO regime</th><th>Basin</th><th>V̄</th><th>V min</th><th>B̄</th><th>λ₂</th><th>Panel regime</th></tr></thead><tbody>" +
      e.years.map(function (y) {
        var r = y.reading, p = y.panel;
        if (!r) {
          return "<tr class=\"sas-skip\"><td class=\"num\">" + y.year + "</td><td><span class=\"verdict\" data-regime=\"\">Not read</span></td><td colspan=\"5\">" +
            esc(y.invalid ? "a score is outside 0 to 10" : y.missingCount + " of 32 scores missing, not filled") + "</td><td>" + (p ? esc(p.regime) : "") + "</td></tr>";
        }
        return "<tr><td class=\"num\">" + y.year + "</td><td><span class=\"verdict\" data-regime=\"" + esc(r.regime) + "\">" + esc(r.regime) + "</span></td>" +
          "<td><span class=\"basin\">" + esc(r.basin) + "</span></td>" +
          [fx(r.Vbar, 2), fx(r.Vmin, 2), fx(r.Bbar, 3), fx(r.lambda2, 3)].map(function (v) { return "<td class=\"num\">" + v + "</td>"; }).join("") +
          "<td>" + (p ? esc(p.regime) : "") + "</td></tr>";
      }).join("") + "</tbody>";
    Array.prototype.forEach.call(years.querySelectorAll("tbody tr"), function (tr, i) {
      tr.style.cursor = "pointer";
      tr.addEventListener("click", function () { state.yearIndex = i; $("sas-year-slider").value = i; renderYear(); });
    });

    var slider = $("sas-year-slider");
    slider.max = String(Math.max(0, e.years.length - 1));
    // Open on the latest year that could be read.
    state.yearIndex = e.years.length - 1;
    for (var i = e.years.length - 1; i >= 0; i--) if (e.years[i].reading) { state.yearIndex = i; break; }
    slider.value = String(state.yearIndex);
    slider.disabled = e.years.length < 2;
    renderYear();
  }

  function showReading(parsed, label, rawCsv, fileStem) {
    state.read = R.readAll(JUNO, panel, parsed);
    state.entity = 0;
    state.rawCsv = rawCsv || "";
    $("sas-results").hidden = false;

    var probs = $("sas-problems");
    if (parsed.problems.length) {
      probs.hidden = false;
      probs.innerHTML = "<strong>Some rows were not used.</strong><ul>" +
        parsed.problems.slice(0, 12).map(function (p) { return "<li>" + esc(p) + "</li>"; }).join("") +
        (parsed.problems.length > 12 ? "<li>and " + (parsed.problems.length - 12) + " more</li>" : "") + "</ul>";
    } else {
      probs.hidden = true; probs.innerHTML = "";
    }

    var pick = $("sas-entity-select");
    pick.innerHTML = state.read.map(function (e, i) { return "<option value=\"" + i + "\">" + esc(e.name) + "</option>"; }).join("");
    $("sas-entity-pick").hidden = state.read.length < 2;

    $("sas-results-source").textContent = label;
    setDownload("raw", $("sas-dl-raw"), state.rawCsv, slug(fileStem) + "_cams_scores.csv");
    setDownload("reading", $("sas-dl-reading"), state.read.length ? R.readingCsv(state.read, panel) : "", slug(fileStem) + "_juno_reading.csv");

    var hasYears = state.read.length && currentEntity().years.length;
    $("sas-year-row").hidden = !hasYears;
    $("sas-summary").hidden = !hasYears;
    if (hasYears) {
      $("sas-results-title").textContent = currentEntity().name;
      renderEntity();
    } else {
      $("sas-results-title").textContent = "Nothing to read";
      $("sas-nodes").innerHTML = ""; $("sas-years").innerHTML = "";
    }
    $("sas-results").scrollIntoView({ behavior: "smooth", block: "start" });
  }

  /* ---------------- route 1: online ---------------- */

  function run(ev) {
    ev.preventDefault();
    var status = $("sas-status");
    var variant = $("sas-variant").value;
    var entity = $("sas-entity").value.trim();
    var passes = +$("sas-passes").value;
    var startYear = +$("sas-start").value;
    var endRaw = $("sas-end").value.trim();
    var endYear = endRaw ? +endRaw : startYear;

    if (!entity) { setStatus(status, "Enter an entity to score.", true); return; }
    if (!startYear) { setStatus(status, "Enter a start year.", true); return; }
    if (endYear < startYear) { setStatus(status, "The end year is before the start year.", true); return; }
    if (endYear - startYear + 1 > MAX_YEARS) { setStatus(status, "Runs are capped at 10 years. Narrow the range.", true); return; }

    $("sas-run").disabled = true;
    setStatus(status, "Running " + passes + " isolated passes, one at a time. This can take a few minutes…");

    fetch(API_ENDPOINT, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        variant: variant, entity: entity, start_year: startYear, end_year: endYear,
        n_passes: passes, include_passes: false, api_token: API_TOKEN
      })
    }).then(function (r) {
      if (!r.ok) return r.text().then(function (t) { throw new Error(t || ("HTTP " + r.status)); });
      return r.json();
    }).then(function (data) {
      var csv = data.mean_csv || "";
      var parsed = R.parseScores(csv);
      var span = data.start_year + (data.end_year !== data.start_year ? "–" + data.end_year : "");
      showReading(parsed, "Online run · " + data.entity + " " + span + " · " + passes + " passes · " + data.model +
        " · read with " + JUNO.FORMALISM, csv, data.entity + "_" + span);
      setStatus(status, "Done. " + passes + " passes ensembled and read.");
    }).catch(function (err) {
      var msg = String(err && err.message || err);
      if (msg.indexOf("429") !== -1 || /rate limit/i.test(msg)) setStatus(status, "Rate limit reached. Try again in a while.", true);
      else setStatus(status, "Scoring failed: " + msg, true);
    }).then(function () {
      $("sas-run").disabled = !panel;
    });
  }

  /* ---------------- routes 2 and 3: paste or upload ---------------- */

  function readPasted() {
    var text = $("sas-paste").value;
    var status = $("sas-read-status");
    if (!text.trim()) { setStatus(status, "Paste scores or upload a file first.", true); return; }
    var parsed = R.parseScores(text);
    if (!parsed.entities.length) {
      setStatus(status, parsed.problems[0] || "No scores found.", true);
      return;
    }
    var n = parsed.entities.reduce(function (a, e) { return a + e.years.length; }, 0);
    setStatus(status, "Found " + n + " society-year" + (n === 1 ? "" : "s") + ".");
    showReading(parsed, "Your scores · read with " + JUNO.FORMALISM, R.extractCsv(text).trim() + "\n", parsed.entities[0].name);
  }

  /* ---------------- start ---------------- */

  $("sas-form").addEventListener("submit", run);
  $("sas-read").addEventListener("click", readPasted);
  $("sas-file").addEventListener("change", function (e) {
    var f = e.target.files[0];
    if (!f) return;
    var rd = new FileReader();
    rd.onload = function () { $("sas-paste").value = rd.result; };
    rd.readAsText(f);
  });
  $("sas-year-slider").addEventListener("input", function (e) { state.yearIndex = +e.target.value; renderYear(); });
  $("sas-entity-select").addEventListener("change", function (e) {
    state.entity = +e.target.value;
    $("sas-results-title").textContent = currentEntity().name;
    renderEntity();
  });

  fetch(PANEL_URL).then(function (r) {
    if (!r.ok) throw new Error("HTTP " + r.status);
    return r.json();
  }).then(function (p) {
    panel = p;
    var meta = p.meta;
    $("sas-boot").textContent = "Shared panel loaded: " + meta.societies + " societies, " + meta.yearMin + " to " + meta.yearMax + ".";
    $("sas-foot-panel").textContent = "Panel " + meta.id + " v" + meta.version + ", built " + meta.built + " · " +
      meta.societies + " societies, " + meta.observations.toLocaleString("en-AU") + " society-years, " + meta.yearMin + "–" + meta.yearMax +
      " · " + JUNO.FORMALISM + " kernel " + JUNO.KERNEL_VERSION + " (core/juno-v12.js)";
    $("sas-run").disabled = false;
    $("sas-read").disabled = false;
  }).catch(function (err) {
    var b = $("sas-boot");
    b.textContent = "The shared panel did not load (" + (err && err.message || err) + "). Reload the page to try again.";
    b.classList.add("sas-err");
  });
})();
