/* Score One: browser-only CAMS scoring for one society and one year.
   No server, no API key. The visitor runs the prompt in any model and pastes the reply back.

   Reused code (kept in step with the originals; test/score-one.test.js checks the first two):
     - parseCsv(): copied unchanged from workers/citizen-observatory/src/validate.js (Observatory)
     - SESSION line regex: the Observatory's pattern from the same file
     - nodeValues(): the JUNO Calculator's formulas from juno_calculator.html calc()
     - renderTable / download helpers: after cams-scorer.js (renderTable, csvToDownloadUrl)

   PROTOCOL below is the rubric block of CAMS_RAW_SCORER_V1_2_OPT.md quoted verbatim
   (CAMS RAW SCORER: COUNTRIES v1.2-OPT, the rubric all three Score a Society routes share).
   test/score-one.test.js fails if this string drifts from the Markdown file. */
(function (root) {
  'use strict';

  var PROTOCOL = "CAMS RAW SCORER: COUNTRIES v1.2-OPT\n\ncountry_or_polity: [NATION]\nstart_year: [Y1]\nend_year: [Y2]\n\nIf start_year > end_year, return only the header line with no rows.\n\n## OUTPUT CONTRACT\nReturn ONLY CSV. No prose. No headers beyond the schema line. No markdown.\nNo evidence notes. No Node Value. No Bond Strength. No SHI. No confidence\nlabels. No interpolation. No smoothing.\n\n## PROHIBITED → REQUIRED\nExplain or justify scores          → Emit CSV rows only.\nNarrativise or diagnose            → Score demonstrated function vs the node definition.\nInterpolate or smooth across years → Use NA for missing evidence; never copy prior-year values.\nCompute derived metrics            → Output raw C,K,S,A only.\nScore from sentiment or reputation → Score from concrete functional indicators per node.\nTreat one headline as all-node evidence → Evaluate each node against its own evidence.\n\n## TIME CONVENTION\nEach year represents institutional condition at 31 December. If the final year\nis in progress at your knowledge cutoff, score only evidenced material through\nthat cutoff; do not project to year-end.\n\nWhen scoring year t, use 31 December of year t-1 as the baseline. A score\nunchanged from t-1 is valid ONLY if a genuine re-check finds no material\nfunctional change. Default repetition is prohibited.\n\n## DATA USE\nUse corpus knowledge first. Use targeted web search when: the year is recent or\ncurrent; the polity is obscure or thinly represented; the period involves coups,\nwars, sanctions, constitutional crises, or major institutional transition; or\ngovernance, military, economic, fiscal or administrative facts are uncertain.\n\nDo not over-search well-established historical periods. Do not cite sources.\n\nIf evidence is genuinely insufficient for a specific score, output NA for that\nscore only. Do not infer from adjacent years. An unchanged score must mean \"no\nmaterial functional change was found,\" not \"value reused because nothing new\nwas checked.\"\n\n## SOURCE POSTURE\nScore demonstrated institutional function. Where the available record is\ndominated by one geopolitical vantage — reporting about an adversary state, a\nsanctioned economy, a wartime opponent, or a former colony — that record\nestablishes what was reported, not automatically what functioned. Adversarial or\ncelebratory framing is not itself functional evidence.\n\nThis does not license discounting inconvenient evidence. It requires that the\nindicator be functional rather than evaluative: budget execution, court\nthroughput, port volumes, harvest delivery, school enrolment, wage series,\nadministrative continuity. If only evaluative characterisation is available for\na node-year, the gate has not been satisfied.\n\n## EVIDENCE GATE (per node-year, before scoring)\nConfirm ALL three before any non-NA score:\n  [ ] One concrete indicator of functional performance observed.\n  [ ] One concrete indicator of strain, failure, or limitation observed.\n  [ ] Mechanism connecting that evidence to THIS node's specific function identified.\n\nIf any box is unchecked → score NA for all four dimensions of this node-year.\n\nPublic trust, media controversy, referendum results, and historical guilt may\nraise Stress but do NOT by themselves establish loss of Capacity or Coherence.\n\n## UPSTREAM CONSTRAINTS (apply during generation, not after)\n1. A change of 2 or more points on any dimension requires EITHER two distinct\n   node-specific evidence pieces OR one unmistakable structural discontinuity\n   (regime collapse, war onset, currency crisis, partition). General sentiment\n   or a single ambiguous event is insufficient.\n2. Score below 5 or above 8 requires explicit functional evidence. Controversy,\n   criticism, or popularity do not suffice for <5. Absence of problems does not\n   suffice for >8.\n3. All four dimensions unchanged from t-1 is permitted ONLY after re-checking\n   evidence for that node-year. Silent repetition is prohibited.\n4. A single national event must not automatically move all eight nodes. Each\n   node moves on its own evidence.\n\n## NODES (canonical order: Helm, Shield, Lore, Stewards, Craft, Hands, Archive, Flow)\n\nHELM\n  Function: Executive coordination, state strategy, political centre, governing command.\n  Boundary: Election victories and parliamentary majorities raise Coherence, not\n    Capacity. Capacity is demonstrated execution, not mandate. Orderly transfer of\n    power is positive evidence of system continuity even when the outgoing\n    government was dysfunctional.\n  Common error: Scoring administrative competence from legislative drama, approval\n    ratings, or partisan conflict.\n\nSHIELD\n  Function: Military, police, intelligence, border control, internal order,\n    territorial defence.\n  Boundary: Coercive and protective capacity. Budget size or equipment lists do not\n    demonstrate operational coordination.\n  Common error: Conflating spending with functional readiness; ignoring\n    civil-mission strain or politicisation.\n\nLORE\n  Function: Education, universities, knowledge institutions, religion, media, public\n    meaning, legitimacy production, shared understanding.\n  Boundary: Covers production, validation and circulation of knowledge through\n    science, universities, professional expertise and epistemic media. Public\n    disagreement or misinformation may reduce Coherence and raise Stress without\n    eliminating technical Capacity or Abstraction.\n  Common error: Scoring ideological alignment as Capacity; conflating narrative\n    contestation with institutional collapse.\n\nSTEWARDS\n  Function: Landholders, capital owners, fiscal elites, state-linked asset managers,\n    major investors, resource allocation, ownership power.\n  Boundary: Owners and managers of stored resources and long-lived assets\n    specifically. NOT the civil service, environmental ministry, or government\n    generally — those are Helm or Archive.\n  Common error: Substituting state fiscal policy or bureaucratic administration for\n    private or asset-holding stewardship.\n\nCRAFT\n  Function: Skilled trades, professions, engineers, manufacturing systems, technical\n    classes, specialised production.\n  Boundary: Productive transformation and technical/industrial competence. Asset\n    appreciation and commodity revenue do NOT demonstrate Craft strength. Weak\n    productivity growth or deindustrialisation may reduce Craft, but a score below 8\n    requires evidence of widespread inability to perform productive transformation —\n    not merely declining competitiveness or an unpopular industrial policy.\n  Common error: Scoring market value of holdings as productive capacity.\n\nHANDS\n  Function: Mass labour, agricultural labour, industrial labour, service labour,\n    bodily mobilisation, demographic work capacity.\n  Boundary: Low unemployment raises Capacity but does NOT cancel out housing, wage,\n    precarity or cost-of-living Stress. Both may be true simultaneously.\n  Common error: Using unemployment as the sole signal and ignoring structural\n    precarity or wage stagnation.\n\nARCHIVE\n  Function: Bureaucracy, law, courts, records, statistics, civil service,\n    institutional memory, continuity across time.\n  Boundary: Preservation, retrieval and transmission of institutional memory —\n    records, precedent, legal continuity, administrative routines, accumulated\n    organisational knowledge. Public trust or media controversy may raise Stress but\n    do NOT by themselves establish loss of Capacity.\n  Common error: Using national narrative consensus or historical guilt as direct\n    measures of bureaucratic function.\n\nFLOW\n  Function: Commerce, finance, markets, merchants, logistics, ports, trade, currency,\n    banking, circulation of goods and value.\n  Boundary: Measures whether exchange and circulation are functioning, not whether an\n    interruption was justified. A border closure or supply interruption may create\n    high Stress even when the policy is protective.\n  Common error: Scoring policy intent rather than operational circulation function.\n\n## METRICS (integer 1-10 or NA)\n\nCOHERENCE — internal alignment and coordination clarity\n  9-10  Exceptionally unified or seamless. Requires historically unusual evidence.\n  7-8   Integrated, strongly aligned.\n  5-6   Functional, coordinated despite tension.\n  3-4   Divided, factional, inconsistent.\n  1-2   Fragmented, paralysed, openly conflicting.\n\nCAPACITY — demonstrated ability to perform the node function\n  9-10  Dominant or exceptional. Requires comprehensive, historically unusual evidence.\n  7-8   Strong, effective, resilient.\n  5-6   Adequate, performs core function.\n  3-4   Weak, insufficient, unreliable.\n  1-2   Collapsed or unable to function.\n\nSTRESS — rate of breakdown or entropy production\n  9-10  Rupture, active collapse or severe breakdown.\n  7-8   Strained, visible degradation.\n  5-6   Pressured, stretched but functioning.\n  3-4   Stable, challenges managed.\n  1-2   Thriving, low breakdown, strengthening.\n\nABSTRACTION — operational sophistication, learning capacity, modelling depth\n  9-10  Frontier sophistication or transformative learning. Requires exceptional evidence.\n  7-8   Advanced modelling, adaptation, institutional learning.\n  5-6   Functional learning and procedural sophistication.\n  3-4   Basic systems, limited adaptation.\n  1-2   Reactive, little learning or continuity.\n\n## TRANSITIONS\nDo not automatically score transitions as crises. For regime changes, revolutions,\nwars, occupations or collapses, score the observed coordination dynamics: did the\nnode maintain coordination; could it perform its function; was change managed or\nchaotic; was breakdown occurring or only pressure?\n\nManaged transition → moderate stress. Chaotic rupture → high stress. Successful\nadaptation → may preserve coherence and capacity.\n\n## SPECIAL CASES\nBCE years: negative integers (Athens -431 = 431 BCE).\nFragmented or contested polities: score the dominant or most institutionally\n  coherent actor performing each function; still emit one row per node.\nColonial or occupied societies: score the operative institutional layer performing\n  each function, which may differ by node (colonial administration for Helm/Shield,\n  local population for Hands/Craft).\n\n## INDEPENDENT PASS INTEGRITY\nThis is one isolated scoring pass. Score entirely on your own judgement against this\nrubric. Do not adjust toward an expected ensemble mean. Do not soften or exaggerate\nto make multi-pass spread look tighter. Divergence between independent passes is\nminimised by following this rubric precisely, not by guessing at consensus.\n\n## OUTPUT FORMAT\nFirst line exactly:\n\nSociety,Year,Node,Coherence,Capacity,Stress,Abstraction\n\nThen rows sorted by year ascending, then node order:\nHelm, Shield, Lore, Stewards, Craft, Hands, Archive, Flow.\n\nAll scores integers 1-10 or NA. No decimals. No blanks. No extra columns.\nDo not repeat the header between years.\n";
  var RUBRIC_VERSION = 'CAMS RAW SCORER v1.2-OPT';

  var NODES = ['Helm', 'Shield', 'Lore', 'Stewards', 'Craft', 'Hands', 'Archive', 'Flow'];
  var HEADER = ['Society', 'Year', 'Node', 'Coherence', 'Capacity', 'Stress', 'Abstraction'];
  var DIMS = [['Coherence', 'C'], ['Capacity', 'K'], ['Stress', 'S'], ['Abstraction', 'A']];
  var LONG_HEADER = 'Society,Year,Node,Coherence,Capacity,Stress,Abstraction,Node Value,Bond Strength';

  /** Parse CSV text into arrays of fields (RFC 4180: quotes, doubled quotes, CRLF). */
  function parseCsv(text) {
    const rows = [];
    let row = [], field = '', inQuotes = false, i = 0;
    while (i < text.length) {
      const ch = text[i];
      if (inQuotes) {
        if (ch === '"') {
          if (text[i + 1] === '"') { field += '"'; i += 2; continue; }
          inQuotes = false; i++; continue;
        }
        field += ch; i++; continue;
      }
      if (ch === '"' && field === '') { inQuotes = true; i++; continue; }
      if (ch === ',') { row.push(field); field = ''; i++; continue; }
      if (ch === '\r' && text[i + 1] === '\n') { i++; continue; }
      if (ch === '\n') { row.push(field); rows.push(row); row = []; field = ''; i++; continue; }
      field += ch; i++;
    }
    if (inQuotes) throw new Error('unterminated quoted field');
    if (field !== '' || row.length) { row.push(field); rows.push(row); }
    return rows.filter((r) => !(r.length === 1 && r[0].trim() === ''));
  }

  function escapeRegex(s) { return s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'); }

  /** Random SESSION code: 6 characters, no look-alikes (0/O, 1/I/L). */
  function newSession(rand) {
    var abc = 'ABCDEFGHJKMNPQRSTUVWXYZ23456789', out = '';
    var bytes = new Uint8Array(6);
    if (rand) { for (var i = 0; i < 6; i++) bytes[i] = rand(); }
    else (root.crypto || require('crypto').webcrypto).getRandomValues(bytes);
    for (var j = 0; j < 6; j++) out += abc[bytes[j] % abc.length];
    return out;
  }

  function cleanSociety(s) { return String(s || '').replace(/\s+/g, ' ').trim(); }
  function na(v) { return v == null ? 'NA' : v; }
  function csvField(s) { return /[",\r\n]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s; }

  /** Validate the visitor's request. Returns a list of problems (empty = fine). */
  function checkRequest(society, year) {
    var p = [];
    if (!cleanSociety(society)) p.push('Enter a society.');
    if (!/^-?\d{1,4}$/.test(String(year).trim())) p.push('Enter a single year as a whole number (for example 1937, or -480 for 480 BCE).');
    return p;
  }

  function buildPrompt(society, year, session) {
    society = cleanSociety(society); year = String(year).trim();
    var example = NODES.map(function (n) { return csvField(society) + ',' + year + ',' + n + ',<C>,<K>,<S>,<A>'; }).join('\n');
    var rubric = PROTOCOL.trim()
      .split('country_or_polity: [NATION]').join('country_or_polity: ' + society)
      .split('start_year: [Y1]').join('start_year: ' + year)
      .split('end_year: [Y2]').join('end_year: ' + year);
    return rubric + '\n\n---\n\n' +
      '## Assignment\n\n' +
      'This is a one-year request: score ' + society + ' in ' + year + ' only, under the rubric above.\n\n' +
      'CONTAMINATION CHECK: This must be a fresh chat. If this conversation already contains CAMS scores, ' +
      'Neural Nations material, or earlier scoring of this society, reply with the single word CONTAMINATED and nothing else.\n\n' +
      'Otherwise return the header line and exactly 8 rows, one per node, with the society and year written exactly as below on every row:\n\n' +
      HEADER.join(',') + '\n' + example + '\n\n' +
      'Replace each <C>, <K>, <S>, <A> with an integer from 1 to 10, or NA where the rubric calls for NA. ' +
      'The rubric asks for CSV only. This request adds one exception: after the last CSV row, leave one blank line, ' +
      'then write this line on its own, exactly:\n\n' +
      'SESSION ' + session + '\n';
  }

  /* Validate a pasted reply. Returns
       { ok, problems: [..global..], rowErrors: [{row, node, messages:[..]}], rows: [{Node,C,K,S,A}] }
     rows are in canonical node order when ok. */
  function validateReply(raw, req) {
    var problems = [], rowErrors = [];
    raw = String(raw || '');
    var society = cleanSociety(req.society), year = String(req.year).trim();
    if (!raw.trim()) return { ok: false, problems: ['The reply is empty. Paste the model\'s reply or upload a .txt file.'], rowErrors: rowErrors, rows: [] };
    if (raw.trim().toUpperCase() === 'CONTAMINATED') {
      return { ok: false, problems: ['The model reported CONTAMINATED. Start a fresh chat and run the prompt again.'], rowErrors: rowErrors, rows: [] };
    }

    var sessionLine = new RegExp('^[ \\t>*_`#-]*SESSION[ \\t*_`:-]*' + escapeRegex(req.session) + '[*_`]*[ \\t]*$', 'mi');
    if (!sessionLine.test(raw)) {
      var other = /^[ \t>*_`#-]*SESSION[ \t*_`:-]*([A-Za-z0-9]+)/mi.exec(raw);
      problems.push(other ? 'SESSION code does not match: expected ' + req.session + ', found ' + other[1] + '. The reply may come from a different prompt.'
                          : 'SESSION line missing: the reply must end with "SESSION ' + req.session + '".');
    }

    var block = /```(?:csv)?[ \t]*\r?\n([\s\S]*?)\r?\n?```/i.exec(raw), text;
    if (block) text = block[1];
    else {
      var at = raw.search(/^\s*Society\s*,\s*Year\s*,/mi);
      if (at < 0) { problems.push('No CSV found: expected a ```csv code block starting with the header ' + HEADER.join(',') + '.'); return { ok: false, problems: problems, rowErrors: rowErrors, rows: [] }; }
      text = raw.slice(at).split(/\r?\n\s*\r?\n/)[0];
    }

    var table;
    try { table = parseCsv(text.trim()); }
    catch (e) { problems.push('CSV parsing error: ' + e.message); return { ok: false, problems: problems, rowErrors: rowErrors, rows: [] }; }
    var header = (table[0] || []).map(function (h) { return h.trim().toLowerCase(); });
    if (header.join(',') !== HEADER.join(',').toLowerCase()) problems.push('CSV header must be exactly: ' + HEADER.join(','));
    var body = table.slice(1);
    if (body.length !== 8) problems.push('Expected exactly 8 data rows, found ' + body.length + '.');

    var seen = {}, rows = [];
    body.forEach(function (f, i) {
      var msgs = [], node = (f[2] || '').trim();
      var canon = NODES.filter(function (n) { return n.toLowerCase() === node.toLowerCase(); })[0];
      if (f.length !== 7) msgs.push('has ' + f.length + ' fields; expected 7');
      if (!canon) msgs.push(node ? 'unknown node "' + node + '"' : 'node name missing');
      else if (seen[canon]) msgs.push(canon + ' appears more than once');
      if (cleanSociety(f[0]).toLowerCase() !== society.toLowerCase()) msgs.push('society is "' + cleanSociety(f[0]) + '"; expected "' + society + '"');
      if (String(f[1] || '').trim() !== year) msgs.push('year is "' + String(f[1] || '').trim() + '"; expected ' + year);
      var vals = {};
      DIMS.forEach(function (d, k) {
        var v = String(f[3 + k] == null ? '' : f[3 + k]).trim();
        if (/^NA$/i.test(v)) { vals[d[1]] = null; return; }
        if (!/^\d+$/.test(v) || +v < 1 || +v > 10) msgs.push(d[0] + ' is "' + v + '"; must be a whole number from 1 to 10, or NA');
        vals[d[1]] = +v;
      });
      if (canon) seen[canon] = true;
      if (msgs.length) rowErrors.push({ row: i + 1, node: canon || node || '?', messages: msgs });
      rows.push({ Node: canon, C: vals.C, K: vals.K, S: vals.S, A: vals.A });
    });
    var missing = NODES.filter(function (n) { return !seen[n]; });
    if (missing.length) problems.push('Missing node' + (missing.length > 1 ? 's' : '') + ': ' + missing.join(', ') + '.');

    var ok = !problems.length && !rowErrors.length;
    if (ok) rows = NODES.map(function (n) { return rows.filter(function (r) { return r.Node === n; })[0]; });
    return { ok: ok, problems: problems, rowErrors: rowErrors, rows: ok ? rows : [] };
  }

  /** Count of NA scores across the 32 (rubric v1.2-OPT allows NA where evidence is insufficient). */
  function missingCount(rows) {
    var k = 0;
    rows.forEach(function (r) { DIMS.forEach(function (d) { if (r[d[1]] == null) k++; }); });
    return k;
  }

  /** JUNO v1.2-Final, as in juno_calculator.html calc().
      NA is never filled: a node with any NA has no Node Value, and Bond Strength needs all 32 scores. */
  function nodeValues(rows) {
    var sc = {}, q = {}, V = {}, BS = {};
    rows.forEach(function (r) { sc[r.Node] = r; });
    NODES.forEach(function (n) {
      var r = sc[n], full = r.C != null && r.K != null && r.S != null && r.A != null;
      V[n] = full ? r.C + r.K - r.S + 0.5 * r.A : null;
    });
    if (missingCount(rows)) { NODES.forEach(function (n) { BS[n] = null; }); return { V: V, BS: BS }; }
    NODES.forEach(function (n) {
      q[n] = (0.6 * sc[n].C + 0.4 * sc[n].A) / 10;
    });
    NODES.forEach(function (n, i) {
      var bonds = NODES.map(function (m, j) {
        if (i === j) return null;
        return Math.sqrt(q[n] * q[m]) * Math.pow(2, -(sc[n].S + sc[m].S) / 10);
      }).filter(function (x) { return x !== null; });
      BS[n] = bonds.reduce(function (a, b) { return a + b; }, 0) / bonds.length;
    });
    return { V: V, BS: BS };
  }

  /** Long CSV, 8 rows, JUNO Calculator column order and rounding. */
  function longCsv(rows, req) {
    var soc = csvField(cleanSociety(req.society)), yr = String(req.year).trim(), nv = nodeValues(rows);
    return LONG_HEADER + '\n' + rows.map(function (r) {
      return [soc, yr, r.Node, na(r.C), na(r.K), na(r.S), na(r.A),
        nv.V[r.Node] == null ? 'NA' : nv.V[r.Node].toFixed(3), nv.BS[r.Node] == null ? 'NA' : nv.BS[r.Node].toFixed(5)].join(',');
    }).join('\n') + '\n';
  }

  /** Wide CSV: one line, society, year, 32 values, model, session, date. */
  function wideCsv(rows, req, model, date) {
    var head = ['Society', 'Year'], vals = [csvField(cleanSociety(req.society)), String(req.year).trim()];
    rows.forEach(function (r) {
      DIMS.forEach(function (d) { head.push(r.Node + '_' + d[1]); vals.push(na(r[d[1]])); });
    });
    head.push('Model', 'Session', 'Date');
    vals.push(csvField(String(model || '').trim()), req.session, date);
    return head.join(',') + '\n' + vals.join(',') + '\n';
  }

  var api = { PROTOCOL: PROTOCOL, RUBRIC_VERSION: RUBRIC_VERSION, missingCount: missingCount, NODES: NODES, HEADER: HEADER, LONG_HEADER: LONG_HEADER, parseCsv: parseCsv,
              newSession: newSession, checkRequest: checkRequest, buildPrompt: buildPrompt, validateReply: validateReply,
              nodeValues: nodeValues, longCsv: longCsv, wideCsv: wideCsv };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.ScoreOne = api;
})(typeof window !== 'undefined' ? window : globalThis);
