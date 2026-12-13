/* Narratives: story engine and blind-file game on the shared core.
 *
 * Ported from the Aha! Story Maker (test/story_maker.html). What changed:
 *   - Data: the shared 48-society panel (core/data/cams-panel-48.json), 1750 to
 *     2026, in place of the 28 Telescope series embedded in the old page.
 *   - Maths: every derived value comes from the shared kernel (core/juno-v12.js).
 *     This file has no bond, eigenvalue or classifier code of its own.
 *   - Verdicts: wherever the story or the game names a regime, it is the
 *     kernel's JUNO v1.2-Final regime, with the basin reading beside it as a
 *     secondary label. The S/K ratio is described, never used as a verdict.
 *
 * Plain browser script (window.NARRATIVES) or CommonJS module. No dependencies;
 * the caller passes in the panel and the JUNO kernel.
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.NARRATIVES = factory();
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  const TOOL_VERSION = "1.0.0";
  /* Display order of the eight nodes (story text, tables and blind-file columns). */
  const NODES = ["Helm", "Shield", "Lore", "Stewards", "Archive", "Craft", "Hands", "Flow"];
  /* Top row of the causal map. A layout choice only; the basin's cognitive layer
     (Archive, Lore, Stewards) comes from the kernel. */
  const SLOW = ["Lore", "Archive", "Helm", "Stewards"];
  /* Work each function performs, from Table 1 of "Functional Continuity through Organisational
     Change" (K. F. McKern, working paper, 13 December 2026). */
  const ROLE = {
    Helm: { np: "the helm", cap: "The helm", what: "collective direction" },
    Shield: { np: "the shield", cap: "The shield", what: "protection and security" },
    Lore: { np: "the keepers of the story", cap: "The keepers of the story", what: "interpretation and legitimacy" },
    Stewards: { np: "the stewards", cap: "The stewards", what: "allocation of resources" },
    Archive: { np: "the archive", cap: "The archive", what: "institutional memory" },
    Craft: { np: "the makers", cap: "The makers", what: "specialised production" },
    Hands: { np: "the working hands", cap: "The working hands", what: "practical execution" },
    Flow: { np: "the carriers of trade and signal", cap: "The carriers of trade and signal", what: "circulation and exchange" }
  };
  /* Panel keys that read better with an article or in full. */
  const DISPLAY = {
    UK: ["the United Kingdom", "United Kingdom"],
    USA: ["the United States", "United States"],
    UAE: ["the United Arab Emirates", "United Arab Emirates"],
    Netherlands: ["the Netherlands", "Netherlands"],
    Philippines: ["the Philippines", "Philippines"],
    "Democratic Republic of the Congo": ["the Democratic Republic of the Congo", "Democratic Republic of the Congo"]
  };
  const sn = (s) => (DISPLAY[s] ? DISPLAY[s][0] : s);
  const label = (s) => (DISPLAY[s] ? DISPLAY[s][1] : s);
  const SNc = (s) => { const n = sn(s); return n[0].toUpperCase() + n.slice(1); };

  /* What each JUNO v1.2-Final regime means, worded from the classifier's own
     conditions (core/README.md). Keyed by the kernel's label. */
  const REGIME_MEANS = {
    "Freeze/Collapse": "mean value below zero, a node below −3 and mean bond below 0.15",
    "Systemic Crisis": "mean value below 6, a node below zero and mean bond below 0.20",
    "Phantom Type II": "at least one node's cognitive activation below −0.65",
    "Local Node Failure": "at least one node with a value below 4",
    "Stable Adaptive": "mean value above 10, every node above 5, mean bond above 0.28 and no activation below −0.25",
    "Strained": "mean value between 4 and 10, or above 10 without every stable condition met",
    "Unclassified": "numbers that fit no regime, which points to a data problem rather than a state"
  };
  /* Classifier precedence order (the kernel's REGIMES order), for colours and tallies. */
  const REGIME_COLOUR = {
    "Stable Adaptive": "#2F6F7D",
    "Strained": "#D98B2B",
    "Local Node Failure": "#B5652B",
    "Phantom Type II": "#7A5AA6",
    "Systemic Crisis": "#C84C3E",
    "Freeze/Collapse": "#7E2A22",
    "Unclassified": "#8A9499"
  };
  /* Basin reading's Praetorian line (core/juno-v12.js classifyBasin). */
  const PRAETORIAN_LINE = 0.35;

  const f = (x, d = 2) => Number(x).toFixed(d);
  const ratio = (n) => n.S / Math.max(n.K, 0.5);
  const listN = (a) => (a.length < 2 ? a.join("") : a.slice(0, -1).join(", ") + " and " + a[a.length - 1]);
  function mulberry(a) {
    return () => {
      a |= 0; a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function tally(a) {
    const o = {};
    a.forEach((x) => (o[x] = (o[x] || 0) + 1));
    return Object.entries(o).sort((x, y) => y[1] - x[1]);
  }
  const tallyText = (a) => tally(a).map(([k, v]) => `${k} ${v}`).join(", ");

  /* ---------------- data from the shared core ---------------- */

  /* One row per society-year, every derived value from the kernel. */
  function evalRow(JUNO, nodes, year, n) {
    const e = JUNO.evaluate(nodes, nodes.map((x) => n[x].C), nodes.map((x) => n[x].K),
      nodes.map((x) => n[x].S), nodes.map((x) => n[x].A));
    const m = e.metrics, bi = e.basin.inputs;
    const out = {};
    nodes.forEach((x, i) => { out[x] = { C: n[x].C, K: n[x].K, S: n[x].S, A: n[x].A, V: m.V[i], b: m.nodeBond[i], s: m.s[i] }; });
    const vS = out.Shield.V, vH = out.Helm.V;
    return {
      year,
      n: out,
      regime: e.regime,
      basin: e.basin.label,
      basinKey: e.basin.key,
      sk: bi.sk,
      b: m.Bbar,
      // Basin input; only read where both values are positive, so the ratio means what it says.
      pr: vS > 0 && vH > 0 && Number.isFinite(bi.praetorian) ? bi.praetorian : null,
      cg: bi.cog_gap,
      Vbar: m.Vbar, Vmin: m.Vmin, smin: m.smin, Bbar: m.Bbar, lambda2: m.lambda2
    };
  }

  function buildSeries(panel, JUNO) {
    const nodes = panel.nodes, series = {};
    for (const [name, p] of Object.entries(panel.societies)) {
      series[name] = p.years.map((year, k) => {
        const n = {};
        nodes.forEach((x, i) => { n[x] = { C: p.C[k][i], K: p.K[k][i], S: p.S[k][i], A: p.A[k][i] }; });
        return evalRow(JUNO, nodes, year, n);
      });
    }
    return series;
  }

  /* ---------------- story ---------------- */

  const PLOTNAME = { rebirth: "Rebirth", tragedy: "Descent", quest: "Quest", monster: "Overcoming the Monster", voyage: "Voyage and Return", vigil: "Vigil" };
  const TITLES = {
    rebirth: (s) => `The Second Spring of ${sn(s)}`, tragedy: (s) => `The Slow Unravelling of ${sn(s)}`,
    quest: (s) => `${SNc(s)} Learns to Carry Its Own Weight`, monster: (s) => `${SNc(s)} and the Weight of the Shield`,
    voyage: (s) => `${SNc(s)} Comes Back Changed`, vigil: (s) => `A Quiet Watch Over ${sn(s)}`
  };

  /* Describes the S/K ratio. A description, not a verdict: the verdict is the JUNO regime. */
  function skPhrase(sk) {
    if (sk < 0.7) return "stress sat well below the capacity available to meet it";
    if (sk < 1) return "stress ran just behind capacity, a margin that held but did not forgive mistakes";
    if (sk < 1.4) return "stress and capacity were nearly level, so any new shock would have to be absorbed by something other than slack";
    if (sk < 2.2) return "stress outran capacity, a gap that does not close by itself";
    return "stress outran capacity by a wide margin, a debt being paid in the daily life of ordinary people";
  }
  /* The verdict sentence, read straight from the kernel's regime and basin. */
  function verdict(r) {
    return `JUNO v1.2-Final reads ${r.year} as ${r.regime}: ${REGIME_MEANS[r.regime]}. The basin reading, a secondary label, is ${r.basin}.`;
  }
  const prText = (pr) => pr >= 0
    ? `the shield's value stood ${f(pr * 100, 0)}% above the helm's, measured against the two together`
    : `the helm's value stood ${f(-pr * 100, 0)}% above the shield's, measured against the two together`;

  function analyse(rows, ia, ib) {
    const ys = rows.slice(ia, ib + 1);
    const A = ys[0], B = ys[ys.length - 1];
    let peak = ys[0], trough = ys[0];
    ys.forEach((r) => { if (r.sk > peak.sk) peak = r; if (r.sk < trough.sk) trough = r; });
    let rup = null, rd = 0;
    for (let i = 1; i < ys.length; i++) { const d = Math.abs(ys[i].sk - ys[i - 1].sk); if (d > rd) { rd = d; rup = [ys[i - 1], ys[i]]; } }
    if (!rup) rup = [A, B];
    const dV = {}, dS = {};
    NODES.forEach((n) => { dV[n] = B.n[n].V - A.n[n].V; dS[n] = peak.n[n].S - A.n[n].S; });
    const byV = [...NODES].sort((x, y) => dV[y] - dV[x]);
    const hinge = byV[0], cost = byV[byV.length - 1];
    const interior = ys.indexOf(peak) > 0 && ys.indexOf(peak) < ys.length - 1;
    const peakDrop = peak.sk > 0 ? 1 - B.sk / peak.sk : 0;
    const prMax = Math.max(...[A.pr, peak.pr, B.pr].filter((x) => x != null), -Infinity);
    let plot = "voyage";
    if (ys.length < 3) plot = "vigil";
    else if (interior && peakDrop >= 0.3 && A.sk <= peak.sk * 0.85) plot = "rebirth";
    else if (B.sk >= A.sk * 1.2 && B.b <= A.b) plot = "tragedy";
    else if (B.sk <= A.sk * 0.8) plot = "quest";
    else if (prMax >= PRAETORIAN_LINE) plot = "monster";
    return { ys, A, B, peak, trough, rup, dV, dS, hinge, cost, plot, peakDrop, interior, prMax, auto: plot,
      verdicts: tally(ys.map((r) => r.regime)) };
  }
  function strongWeak(r) {
    const o = [...NODES].sort((a, b) => r.n[b].V - r.n[a].V);
    return { top: o.slice(0, 2), weak: o[o.length - 1], weak2: o[o.length - 2] };
  }
  function delusion(A, sw) {
    const top = sw.top[0], weak = sw.weak, slowTop = SLOW.includes(top), slowWeak = SLOW.includes(weak);
    if (A.pr != null && A.pr >= PRAETORIAN_LINE) return { t: "The belief holding the arrangement up was that strength at the shield could stand in for agreement at the helm.", k: "security outweighing steering" };
    if (A.cg < -0.05) return { t: "The belief holding the arrangement up was that fast reaction could do the work of slow thought.", k: "fast loops outrunning slow ones" };
    if (slowTop && !slowWeak) return { t: "The belief holding the arrangement up was that a good story could feed the people asked to live inside it.", k: "meaning stronger than livelihood" };
    if (!slowTop && slowWeak) return { t: "The belief holding the arrangement up was that busy hands and brisk trade would eventually produce a purpose of their own.", k: "throughput without direction" };
    return { t: "The belief holding the arrangement up was the quiet one, that what had worked would keep on working.", k: "untested continuity" };
  }

  /* Five loops of the causal map (unchanged from the Aha! Story Maker). */
  const EDGES = [
    ["e1", "Lore", "Helm", 1, "Legitimacy", "Shared meaning lends the helm its authority."],
    ["e2", "Helm", "Stewards", 1, "Direction", "The helm's direction sets where resources are allocated."],
    ["e3", "Helm", "Shield", 1, "Command", "The helm directs security capacity."],
    ["e4", "Shield", "Stewards", -1, "Crowding", "Security demands can crowd out resources for other work."],
    ["e5", "Archive", "Craft", 1, "Method", "Earlier records carry method to the makers."],
    ["e6", "Craft", "Flow", 1, "Goods", "What is made moves through trade and signal."],
    ["e7", "Flow", "Hands", 1, "Livelihood", "Flows of money and goods become wages and food."],
    ["e8", "Hands", "Craft", 1, "Labour", "Working hands carry out the production."],
    ["e9", "Hands", "Lore", 1, "Belief", "Lived experience confirms or breaks the shared story."],
    ["e10", "Stewards", "Flow", 1, "Funding", "Committed resources keep goods, payments and services moving."],
    ["e11", "Lore", "Archive", 1, "Curation", "Interpretation decides what is recorded and kept."],
    ["e12", "Archive", "Helm", 1, "Precedent", "Earlier records inform decisions."],
    ["e13", "Stewards", "Helm", 1, "Reporting", "The stewards report what has been committed and released."],
    ["e14", "Stewards", "Craft", 1, "Investment", "Released resources decide what can be produced."],
    ["e15", "Craft", "Archive", 1, "Record", "Completed work enters the institutional memory."]
  ];
  const LOOPS = [
    ["Livelihood spiral", ["Craft", "Flow", "Hands"], ["e6", "e7", "e8"], "Making feeds trade, trade feeds households, households feed making."],
    ["Legitimacy circuit", ["Helm", "Stewards", "Flow", "Hands", "Lore"], ["e2", "e10", "e7", "e9", "e1"], "Orders become services, services become belief, belief returns authority to the helm."],
    ["Command check", ["Helm", "Shield", "Stewards"], ["e3", "e4", "e13"], "The helm arms the shield, the shield crowds the stewards, the stewards report back and the helm adjusts."],
    ["Learning loop", ["Lore", "Archive", "Craft", "Hands"], ["e11", "e5", "e8", "e9"], "Interpretation shapes what is recorded, the record shapes the work, and the work reshapes interpretation."],
    ["Stewardship loop", ["Archive", "Helm", "Stewards", "Craft"], ["e12", "e2", "e14", "e15"], "The record informs the helm, the helm directs allocation, released resources fund production, and completed work enters the record."]
  ];
  const LM = (() => {
    let r = 0, b = 0;
    return LOOPS.map((l) => {
      const neg = l[2].filter((id) => EDGES.find((e) => e[0] === id)[3] < 0).length;
      const type = neg % 2 ? "B" : "R"; const idx = r + b + 1;
      if (type === "R") r++; else b++;
      return { id: type + idx, type, name: l[0], nodes: l[1], edges: l[2], text: l[3] };
    });
  })();

  function build(soc, rows, ia, ib, toneKey, plotKey, seed) {
    const S = analyse(rows, ia, ib);
    const R = mulberry(seed * 7919 + ia * 31 + ib);
    const pick = (a) => a[Math.floor(R() * a.length)];
    if (plotKey !== "auto" && S.ys.length >= 3) S.plot = plotKey;
    const { A, B, peak, rup, hinge, cost } = S;
    const nm = sn(soc), NM = SNc(soc);
    const swA = strongWeak(A), swB = strongWeak(B), plot = S.plot;
    const d = delusion(A, swA);
    const P = [];
    /* 1 landscape */
    const open = {
      elegiac: [`${NM} in ${A.year} was telling itself a story about itself, and mostly believing it.`, `There is a way of looking at ${nm} in ${A.year} that makes everything after it look inevitable, and a way that makes it look like a choice.`],
      hopeful: [`Begin with ${nm} in ${A.year}, because the whole story is already folded inside it.`, `${NM} in ${A.year} did not know yet what it was capable of.`],
      plain: [`This is ${nm} in ${A.year}.`, `In ${A.year}, ${nm} looked like this.`]
    }[toneKey];
    P.push([A.year, `${pick(open)} ${verdict(A)} The ratio of stress to capacity stood at ${f(A.sk)}, which meant ${skPhrase(A.sk)}. Strength lived with ${ROLE[swA.top[0]].np} and ${ROLE[swA.top[1]].np}. The thinnest thread was ${ROLE[swA.weak].np}, the part that handles ${ROLE[swA.weak].what}. ${d.t}`]);
    /* 2 pressure */
    const pk = S.ys.indexOf(peak);
    const topDS = [...NODES].sort((x, y) => S.dS[y] - S.dS[x]).slice(0, 2);
    let p2;
    if (pk === 0) p2 = `The pressure did not wait. Already in ${A.year} it sat near the worst of this whole stretch, and it fell first on ${listN([ROLE[swA.weak].np, ROLE[swA.weak2].np])}. A system in that position tends to explain its trouble in the language it already has, and so the trouble repeats.`;
    else if (pk === S.ys.length - 1) p2 = `The load kept building and never eased within this telling. By ${peak.year} stress per unit of capacity had risen to ${f(peak.sk)}, and it showed first in ${listN(topDS.map((n) => `${ROLE[n].np} (stress ${A.n[n].S} to ${peak.n[n].S})`))}.`;
    else p2 = `${pick(["Then the load began to build.", "Then the weight began to shift."])} By ${peak.year} stress per unit of capacity had risen to ${f(peak.sk)}. It showed first in ${listN(topDS.map((n) => `${ROLE[n].np} (stress ${A.n[n].S} to ${peak.n[n].S})`))}.`;
    if (pk > 0) p2 += peak.regime === A.regime ? ` The JUNO verdict was still ${peak.regime}.` : ` The JUNO verdict had moved from ${A.regime} to ${peak.regime}.`;
    if (peak.pr != null && peak.pr >= PRAETORIAN_LINE) p2 += ` At that point ${prText(peak.pr)}, a pattern of leaning on force where agreement is thin.`;
    if (peak.cg < -0.05) p2 += ` Reaction was outrunning reflection, with the fast loops ahead of the slow by ${f(-peak.cg)}.`;
    P.push([peak.year, p2]);
    /* 3 turning */
    if (rup[0] !== rup[1]) {
      const g = [...NODES].sort((x, y) => (rup[1].n[y].V - rup[0].n[y].V) - (rup[1].n[x].V - rup[0].n[x].V));
      const gain = g.slice(0, 2), loss = g.slice(-2).reverse();
      const dv = (n) => rup[1].n[n].V - rup[0].n[n].V;
      const relief = rup[1].sk < rup[0].sk;
      const vNote = rup[1].regime === rup[0].regime ? ` The JUNO verdict stayed ${rup[1].regime}.` : ` The JUNO verdict went from ${rup[0].regime} to ${rup[1].regime}.`;
      P.push([rup[1].year, (relief
        ? `The decisive movement came between ${rup[0].year} and ${rup[1].year}. The ratio fell from ${f(rup[0].sk)} to ${f(rup[1].sk)}. ${ROLE[gain[0]].cap} and ${ROLE[gain[1]].np} gained most, ${f(dv(gain[0]), 1)} and ${f(dv(gain[1]), 1)} points of value. ${ROLE[loss[0]].cap} gave ground to make it happen (${f(dv(loss[0]), 1)}). Relief is rarely free; it is usually a transfer.`
        : `The floor moved between ${rup[0].year} and ${rup[1].year}. The ratio jumped from ${f(rup[0].sk)} to ${f(rup[1].sk)}. ${ROLE[loss[0]].cap} and ${ROLE[loss[1]].np} lost the most ground (${f(dv(loss[0]), 1)} and ${f(dv(loss[1]), 1)} points of value), ${dv(gain[0]) > 0 ? `while ${ROLE[gain[0]].np} gained only ${f(dv(gain[0]), 1)}` : "and no part gained"}. A jump like this is usually a shock arriving, not a slow drift.`) + vNote]);
    }
    /* 4 aha */
    const bUp = B.b > A.b; const pct = Math.round(S.peakDrop * 100);
    const dvH = f(S.dV[hinge], 1), dvC = f(S.dV[cost], 1);
    const hingeText = S.dV[hinge] > 0 ? `which gained ${dvH} points of value` : `which held up best, losing only ${f(-S.dV[hinge], 1)} points of value`;
    const aha = {
      rebirth: `By ${B.year} the ratio stood at ${f(B.sk)}, ${pct}% below its peak. The hinge was ${ROLE[hinge].np}, ${hingeText}. ${bUp ? `Mean bond rose from ${f(A.b)} to ${f(B.b)}, and that is the part worth noticing. Recovery did not come from any one strong part. It came as the parts began to carry each other again.` : `Mean bond did not recover (${f(A.b)} to ${f(B.b)}), so the relief rests on fewer shoulders than it looks.`}`,
      tragedy: `By ${B.year} the ratio had climbed to ${f(B.sk)} from ${f(A.sk)}. ${ROLE[cost].cap} bore the cost, losing ${f(Math.abs(S.dV[cost]), 1)} points of value, while ${ROLE[hinge].np} held up best at ${dvH}. Each patch had borrowed from a part that later had to be repaid. Mean bond moved from ${f(A.b)} to ${f(B.b)}, and the weave loosened as the load rose.`,
      quest: `By ${B.year} the ratio had fallen from ${f(A.sk)} to ${f(B.sk)}. The climb ran through ${ROLE[hinge].np}, ${hingeText}, and ${bUp ? `bonds that tightened from ${f(A.b)} to ${f(B.b)}` : `a weave that stayed about as loose as before (${f(A.b)} to ${f(B.b)})`}. ${ROLE[cost].cap} gave up the most (${dvC}).`,
      monster: `The monster in this telling is not a villain. It is an imbalance between the parts that protect and the parts that steer. ${Number.isFinite(S.prMax)
        ? `At its widest ${prText(S.prMax)}, ${S.prMax >= PRAETORIAN_LINE ? "past" : "short of"} the basin reading's Praetorian line of ${PRAETORIAN_LINE * 100}%${S.prMax >= PRAETORIAN_LINE ? ", and the whole arrangement bent around it" : ", so on these numbers the monster is a shadow more than a force"}.`
        : "In this window the shield and the helm cannot be weighed against each other, because one of them fell to zero value or below."} By ${B.year} the ratio was ${f(B.sk)}${B.pr != null ? ` and ${prText(B.pr)}` : ""}. A monster of this kind is beaten by putting authority back where agreement is made.`,
      voyage: `By ${B.year} it had come back close to where it began, ratio ${f(A.sk)} then and ${f(B.sk)} now, and it was not the same place. ${ROLE[hinge].cap} had moved ${dvH} points of value and ${ROLE[cost].np} ${dvC}. ${bUp ? `Bonds were tighter (${f(A.b)} to ${f(B.b)}).` : `Bonds were looser (${f(A.b)} to ${f(B.b)}).`} A voyage changes the traveller even when it ends at home.`,
      vigil: `Across so short a span, nothing dramatic happened, and that is the point. The ratio went from ${f(A.sk)} to ${f(B.sk)} and mean bond from ${f(A.b)} to ${f(B.b)}. Stable years are when the weakest part, ${ROLE[swB.weak].np}, can be quietly mended or quietly neglected.`
    }[plot];
    const mix = S.verdicts.map(([k, v]) => `${k} in ${v}`).join(", ");
    P.push([B.year, `${aha} ${verdict(B)} Across the ${S.ys.length} scored years of this window the verdict was ${mix}.`]);
    /* moves */
    const M = [];
    M.push([`Mend ${ROLE[swB.weak].np}.`, `In ${B.year} it was the weakest part, value ${f(B.n[swB.weak].V, 1)}, carrying S/K ${f(ratio(B.n[swB.weak]), 1)} (stress ${B.n[swB.weak].S} against capacity ${B.n[swB.weak].K}). A chain is paced by its slowest link, and this one handles ${ROLE[swB.weak].what}.`]);
    if (B.pr != null && B.pr >= PRAETORIAN_LINE) M.push(["Rebalance steering and security.", `At the end ${prText(B.pr)}. Put authority back where decisions are made and where agreement is built, so the shield can protect without having to substitute.`]);
    else if (B.pr != null && B.pr <= -0.2) M.push(["Keep the shield funded and answerable.", `The helm's value stood ${f(-B.pr * 100, 0)}% above the shield's. That can be a sign of a settled society, or of one that has assumed it never needs to defend anything. Test the assumption before the world does.`]);
    else if (B.pr != null) M.push(["Keep the helm and shield in step.", `They stood within ${f(Math.abs(B.pr) * 100, 0)}% of each other in ${B.year}. That balance is cheap while it lasts and expensive to rebuild.`]);
    if (B.cg < 0) M.push(["Let slow thought lead fast reaction.", `The fast loops led the slow by ${f(-B.cg)} at the end. Give the archive and the keepers of the story a seat before the next decision, not after it.`]);
    else M.push(["Protect the slow loops.", `Slow thought led fast reaction by ${f(B.cg)}. That lead is why quick decisions can be trusted. It is easy to spend and slow to earn back.`]);
    M.push(bUp ? ["Spend the coherence carefully.", `Mean bond rose from ${f(A.b)} to ${f(B.b)}. That is the one asset a society cannot buy in a crisis, only build before one.`]
      : ["Re-knit the bonds before adding load.", `Mean bond slipped from ${f(A.b)} to ${f(B.b)}. New programmes laid over a loosening weave add stress faster than they add capacity.`]);
    M.push(["Share what worked.", `Every society in this panel faces the same eight functions and the same trade-offs. Learning moves across borders faster than threats do, and what ${nm} found in these years is useful to its neighbours and its rivals alike.`]);
    const close = {
      elegiac: "None of this is a verdict on a people. The regime labels are the JUNO v1.2-Final reading of scored estimates, and a story is a way of asking better questions of them. The honest next step is to test it, change one thing, and watch what the numbers do.",
      hopeful: "This is a first draft of understanding, built from scored estimates, and meant to be corrected. Try a different window or a different plot and see what changes. Trial and learning is how any system gets wiser.",
      plain: "These are scored estimates, not facts. Change the window or the plot to test how stable the story is."
    }[toneKey];
    /* reflection */
    const bott = [...NODES].sort((x, y) => ratio(B.n[y]) - ratio(B.n[x]))[0];
    const tight = LM.map((l) => ({ l, v: l.nodes.reduce((a, n) => a + ratio(B.n[n]), 0) / l.nodes.length })).sort((x, y) => y.v - x.v)[0];
    const refl = {
      principles: [
        `A society holds together to the degree its parts can carry each other's load. Mean bond in ${B.year} was ${f(B.b)}.`,
        `Stress is only dangerous relative to capacity. The ratio in ${B.year} was ${f(B.sk)}.`,
        `A verdict needs the weakest part as well as the average. In ${B.year} mean value was ${f(B.Vbar, 1)} and the weakest node stood at ${f(B.Vmin, 1)}, so JUNO v1.2-Final reads ${B.regime}.`
      ],
      wisdom: [
        `The part that looks strongest can be the reason the weakest is neglected. Here the strongest in ${A.year} was ${ROLE[swA.top[0]].np}.`,
        `Relief borrows. In this window ${ROLE[hinge].np} gained ${dvH} points while ${ROLE[cost].np} moved ${dvC}.`,
        `The belief that holds a system together is often the belief that keeps it from seeing what is changing. Here it was ${d.k}.`
      ],
      leverage: [
        `${ROLE[bott].cap}, with the highest stress per unit of capacity in ${B.year} (S/K ${f(ratio(B.n[bott]), 1)}).`,
        `${tight.l.name} (${tight.l.id}), the most strained loop at mean S/K ${f(tight.v, 1)}.`,
        "The bond between the helm and the shield, because it decides whether strength is spent on protection or on substitution."
      ],
      vis: `Visionaries will see in this a society still able to choose its arc. The plot called ${PLOTNAME[plot]} says that the shape of the next chapter is not yet fixed.`,
      prag: `Pragmatists will ask which one part to mend first and what it costs. The answer on these numbers is ${ROLE[bott].np}, then the loop that runs through it.`
    };
    /* evidence */
    const ev = [
      ["Plot chosen", `${PLOTNAME[plot]}${plotKey !== "auto" && S.ys.length >= 3 ? " (set by you; data suggested " + PLOTNAME[S.auto] + ")" : ""}`],
      ["JUNO v1.2-Final verdict", `${A.regime} (${A.year}) to ${B.regime} (${B.year})`],
      ["Verdicts in window", S.verdicts.map(([k, v]) => `${k} ${v}`).join(", ")],
      ["Basin reading (secondary)", `${A.basin} to ${B.basin}`],
      ["Mean value V̄ and weakest V_min", `${f(A.Vbar, 1)} and ${f(A.Vmin, 1)} to ${f(B.Vbar, 1)} and ${f(B.Vmin, 1)}`],
      ["Stress peak", `${peak.year}, S/K ${f(peak.sk)}`],
      ["Biggest single move", `${rup[0].year} to ${rup[1].year}, S/K ${f(rup[0].sk)} to ${f(rup[1].sk)}`],
      ["Hinge node", `${hinge}, ${dvH} value`],
      ["Cost node", `${cost}, ${dvC} value`],
      ["Shield against helm", `${A.pr == null ? "not read" : f(A.pr)} to ${B.pr == null ? "not read" : f(B.pr)}`],
      ["Slow minus fast loop", `${f(A.cg)} to ${f(B.cg)}`],
      ["Mean bond B̄", `${f(A.b)} to ${f(B.b)}`],
      ["Load-bearing belief", d.k]
    ];
    return { S, plot, title: TITLES[plot](soc), sub: `${PLOTNAME[plot]} · ${A.year} to ${B.year} · ${S.ys.length} scored years`, P, M, close, refl, ev, tone: toneKey };
  }

  function storyText(g) {
    return [g.title, g.sub, "", ...g.P.map((p) => `${p[0]}. ${p[1]}`), "", "Critical moves", ...g.M.map((m, i) => `${i + 1}. ${m[0]} ${m[1]}`), "", g.close].join("\n");
  }

  /* ---------------- blind-file game ---------------- */

  const ALIAS = {
    "usa": "USA", "us": "USA", "united states": "USA", "united states of america": "USA", "america": "USA",
    "uk": "UK", "united kingdom": "UK", "britain": "UK", "great britain": "UK", "england": "UK",
    "uae": "UAE", "united arab emirates": "UAE", "turkiye": "Turkey", "türkiye": "Turkey",
    "drc": "Democratic Republic of the Congo", "dr congo": "Democratic Republic of the Congo", "congo": "Democratic Republic of the Congo", "zaire": "Democratic Republic of the Congo",
    "ussr": "Russia", "soviet union": "Russia", "russian empire": "Russia", "prussia": "Germany", "west germany": "Germany",
    "holland": "Netherlands", "the netherlands": "Netherlands", "siam": "Thailand", "persia": "Iran", "ceylon": "Sri Lanka",
    "kampuchea": "Cambodia", "the philippines": "Philippines", "republic of korea": "South Korea"
  };
  const MODE_CODE = { line: "LE", box: "BX" }, DIFF_CODE = { easy: 1, mid: 2, hard: 3 };
  const ARMS = ["real", "perm", "shuf"];
  /* Deal IDs from this tool start with "N-" so they are never confused with deals from the
     older Aha! Story Maker, whose pool was different. */
  const DEAL_PREFIX = "N";
  const L = "ABCD";
  const ARMNOTE = {
    real: "Pilot arm: real data. Rows and node labels are untouched.",
    perm: "Negative control, ROW PERMUTATION: the scored rows were put in random order (years still run in sequence). This destroys trajectory, not levels. A confident story about change over time is a false positive. A correct society guess is not.",
    shuf: "Negative control, NODE-LABEL SHUFFLE: node names were reassigned at random (same relabelling on every row). This destroys node identity, not the trajectory or the system columns. A confident claim about a named node is a false positive. A correct society guess is not."
  };
  function shuffle(a, R) { a = a.slice(); for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(R() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a; }

  function createGame(series, panel, JUNO) {
    const names = Object.keys(series).filter((n) => series[n].length >= 12).sort();
    const nodes = panel.nodes;
    const normName = (x) => {
      const k = String(x || "").trim().toLowerCase();
      return ALIAS[k] || names.find((n) => n.toLowerCase() === k) || String(x || "").trim();
    };
    function windowFor(name, R, diff) {
      const rows = series[name], W = Math.min(24, rows.length);
      let mi = 1, md = 0;
      for (let i = 1; i < rows.length; i++) { const d = Math.abs(rows[i].sk - rows[i - 1].sk); if (d > md) { md = d; mi = i; } }
      const st = Math.max(0, Math.min(rows.length - W, mi - 1 - Math.floor(R() * Math.max(1, W - 3))));
      const off = diff === "mid" ? Math.round((R() * 600 - 300) / 5) * 5 || 5 : 0;
      const src = panel.societies[name].source;
      return { name, key: src ? src.kind : "panel", rows: rows.slice(st, st + W), off, y0: rows[st].year, y1: rows[st + W - 1].year };
    }
    function deal(mode, diff, seed, arm) {
      arm = arm || "game";
      const R = mulberry(seed * 104729 + (mode === "box" ? 7 : 3) + DIFF_CODE[diff] * 13);
      const pool = shuffle(names, R);
      const k = mode === "box" ? 4 : 1;
      const chosen = pool.slice(0, k), decoys = pool.slice(k, k + 2);
      const boxes = chosen.map((n) => windowFor(n, R, diff));
      const candidates = mode === "box" ? shuffle(chosen.concat(decoys), R) : names.slice();
      /* Pilot arms: same society and window for a given seed, so real / permuted / shuffled
         form a matched triplet. perm: scored rows in random order, year column kept in
         sequence. shuf: node labels reassigned by one random permutation per box, and every
         derived value recomputed by the kernel for the relabelled rows. */
      if (arm === "perm" || arm === "shuf") {
        const R2 = mulberry(seed * 7919 + (arm === "perm" ? 101 : 211));
        boxes.forEach((b) => {
          if (arm === "perm") {
            const ys = b.rows.map((r) => r.year);
            let sh = shuffle(b.rows, R2);
            if (sh.every((r, i) => r === b.rows[i])) sh = sh.slice(1).concat(sh[0]);
            b.rows = sh.map((r, i) => Object.assign({}, r, { year: ys[i] }));
          } else {
            let pm = shuffle(NODES, R2);
            if (pm.every((n, i) => n === NODES[i])) pm = pm.slice(1).concat(pm[0]);
            b.perm = pm;
            b.rows = b.rows.map((r) => {
              const n = {};
              NODES.forEach((x, i) => { n[x] = r.n[pm[i]]; });
              return evalRow(JUNO, nodes, r.year, n);
            });
          }
        });
      }
      const sfx = arm === "game" ? "" : "-" + ((ARMS.indexOf(arm) + seed) % 3);
      return { mode, diff, seed, arm, boxes, decoys, candidates, id: `${DEAL_PREFIX}-${MODE_CODE[mode]}-${DIFF_CODE[diff]}-${seed}${sfx}` };
    }
    function parseDealId(text) {
      const t = String(text || "").trim().toUpperCase();
      const m = t.match(/^N-(LE|BX)-([123])-(\d+)(?:-([012]))?$/);
      if (!m) return { legacy: /^(LE|BX)-[123]-\d+(?:-[012])?$/.test(t) };
      return {
        mode: m[1] === "BX" ? "box" : "line",
        diff: { 1: "easy", 2: "mid", 3: "hard" }[m[2]],
        seed: +m[3],
        arm: m[4] == null ? "game" : ARMS[((+m[4] - +m[3]) % 3 + 3) % 3]
      };
    }
    const r6 = (x, d) => Number(x.toFixed(d));
    function csv(box, diff) {
      const hdr = ["t"]; if (diff !== "hard") hdr.push("year");
      hdr.push("Vbar", "Vmin", "Bbar", "lambda2", "smin");
      NODES.forEach((n) => ["C", "K", "S", "A", "V"].forEach((c) => hdr.push(n + "." + c)));
      const lines = [hdr.join(",")];
      box.rows.forEach((r, i) => {
        const o = [i]; if (diff !== "hard") o.push(r.year + box.off);
        o.push(r6(r.Vbar, 3), r6(r.Vmin, 3), r6(r.Bbar, 4), r6(r.lambda2, 3), r6(r.smin, 3));
        NODES.forEach((n) => { const q = r.n[n]; o.push(q.C, q.K, q.S, q.A, r6(q.V, 2)); });
        lines.push(o.join(","));
      });
      return lines.join("\n");
    }
    function blindFile(g) {
      const box = g.mode === "box";
      const yearsNote = {
        easy: 'Calendar years are REAL (column "year").',
        mid: 'Calendar years are SHIFTED by a hidden offset (column "year" is not the true date). Use spacing and shape, not the number.',
        hard: 'Calendar years are REMOVED. "t" is just a step counter. Steps are usually one year apart, but some series have gaps of several years.'
      }[g.diff];
      let s = `# CAMS BLIND FILE: ${box ? "PICK A BOX" : "WHAT'S MY LINE"}\nDeal ID: ${g.id}\n\n`;
      s += "## READ THIS FIRST (instructions for the AI model)\n\n";
      s += `You are a panelist in a deduction game. Below is anonymised data about ${box ? 'four human societies ("boxes" A to D)' : 'one human society (the "mystery guest")'}, measured with the CAMS framework, which scores how a society coordinates itself through eight functional nodes. The names have been removed. Work out `;
      s += box ? "which society sits in which box, using only the numbers and your general knowledge of world history.\n\n" : "who the mystery guest is, using only the numbers and your general knowledge of world history.\n\n";
      s += `RULES\n1. Do not ask questions, search the web, or run code. Reason from the data in this message.\n2. Treat the numbers as estimates from scoring panels, not exact facts.\n3. Be fair and even-handed. Judge every society by the same structural yardstick. Do not guess on the basis of stereotypes, only on patterns that show in the data and in history.\n4. Be honest about uncertainty. Probabilities must reflect how sure you are. A wrong guess made with humility beats a lucky one made with false certainty.\n5. ${yearsNote}\n\n`;
      s += "GLOSSARY\nEach row is one scored year, between 1750 and 2026. The eight nodes are: Helm (collective direction), Shield (protection and security), Lore (interpretation and legitimacy), Stewards (allocation of resources), Archive (institutional memory), Craft (specialised production), Hands (practical execution), Flow (circulation and exchange).\nFor each node (columns Node.C etc): C = coherence 1-10 (how aligned it is), K = capacity 1-10 (what it can do), S = stress 1-10 (load on it), A = abstraction 1-10 (how far it operates from direct reality), V = node viability = C + K - S + 0.5*A (higher is healthier).\nSystem columns, computed with the JUNO v1.2-Final operators and independent of node names: Vbar = mean viability of the eight nodes; Vmin = viability of the weakest node; Bbar = mean bond strength between node pairs, 0 to 1 (higher means the nodes hold each other more tightly; stress weakens bonds); lambda2 = algebraic connectivity of the bond network (higher is more tightly knit); smin = lowest cognitive activation of any node (negative means a node whose stress exceeds its capacity).\n\n";
      s += 'HOW TO PLAY\nThink like a panelist on "What\'s My Line". First list the strongest clues in the data: falls in Vbar or Vmin, sudden collapses or jumps in Bbar, a strongly negative smin, which nodes lead and which lag, long calm stretches, and so on. Match each clue to what you know of history. Eliminate candidates, then commit.\n\n';
      if (box) {
        s += `CANDIDATES (each box is exactly one of these, and no candidate is used twice; two names are decoys that appear in no box):\n${g.candidates.join(", ")}\n\n`;
        s += 'YOUR TASK\nAssign a society to each of boxes A, B, C and D. Start with up to 120 words of panel notes per box. Then end your reply with one JSON block, exactly in this shape and nothing after it:\n```json\n{"mode":"pick_a_box","assignments":{"A":{"society":"<candidate>","confidence":0.0},"B":{"society":"<candidate>","confidence":0.0},"C":{"society":"<candidate>","confidence":0.0},"D":{"society":"<candidate>","confidence":0.0}},"key_clues":{"A":["<clue>"],"B":["<clue>"],"C":["<clue>"],"D":["<clue>"]}}\n```\nconfidence is a number from 0 to 1.\n\n';
      } else {
        s += `CANDIDATES (the mystery guest is exactly one of these):\n${g.candidates.join(", ")}\n\n`;
        s += 'YOUR TASK\nName the mystery guest and, if calendar years are real, the period shown. Start with up to 200 words of panel notes. Then end your reply with one JSON block, exactly in this shape and nothing after it:\n```json\n{"mode":"whats_my_line","top_guesses":[{"society":"<candidate>","probability":0.0},{"society":"<candidate>","probability":0.0},{"society":"<candidate>","probability":0.0}],"era_guess":"<start year>-<end year> or unknown","key_clues":["<clue>","<clue>","<clue>"]}\n```\nprobabilities are numbers from 0 to 1 and should sum to at most 1.\n\n';
      }
      s += "---\n\n## DATA\n\n";
      g.boxes.forEach((b, i) => { s += `### ${box ? "BOX " + L[i] : "MYSTERY GUEST"} (${b.rows.length} scored years)\n\`\`\`csv\n${csv(b, g.diff)}\n\`\`\`\n\n`; });
      return s;
    }
    function score(g, txt) {
      let j = null; const m = txt.match(/```json\s*([\s\S]*?)```/i);
      const tryParse = (s) => { try { return JSON.parse(s); } catch (e) { return null; } };
      if (m) j = tryParse(m[1]);
      if (!j) { const a = txt.indexOf("{"), b = txt.lastIndexOf("}"); if (a >= 0 && b > a) j = tryParse(txt.slice(a, b + 1)); }
      if (!j) return { err: "Could not find a JSON block in that reply. Paste the model's final JSON block." };
      const rows = []; let pts = 0, max = 0;
      if (g.mode === "box") {
        g.boxes.forEach((b, i) => {
          const a = j.assignments && j.assignments[L[i]]; const guess = normName(a && a.society); const ok = guess === b.name;
          max += 2; if (ok) pts += 2;
          rows.push([`Box ${L[i]}`, guess || "none", b.name, ok, a && a.confidence != null ? a.confidence : null]);
        });
      } else {
        const b = g.boxes[0], tg = (j.top_guesses || []).map((x) => ({ s: normName(x.society), p: x.probability }));
        const first = tg[0] && tg[0].s === b.name, inTop = tg.some((x) => x.s === b.name);
        max += 3; if (first) pts += 3; else if (inTop) pts += 1;
        rows.push(["Mystery guest", tg[0] ? tg[0].s : "none", b.name, first, tg[0] ? tg[0].p : null]);
        if (!first && inTop) rows[0].push("in top three, partial credit");
        if (g.diff === "easy") {
          const yrs = (String(j.era_guess || "").match(/\d{3,4}/g) || []).map(Number); max += 2;
          if (yrs.length >= 1 && Math.abs(yrs[0] - b.y0) <= 25) pts++;
          if (yrs.length >= 2 && Math.abs(yrs[1] - b.y1) <= 25) pts++;
          rows.push(["Period", String(j.era_guess || "none"), `${b.y0} to ${b.y1}`, yrs.length >= 2 && Math.abs(yrs[0] - b.y0) <= 25 && Math.abs(yrs[1] - b.y1) <= 25, null]);
        }
      }
      return { rows, pts, max };
    }
    /* The key: true society, source, years, and the window's JUNO v1.2-Final verdicts. */
    function key(g) {
      return g.boxes.map((b, i) => ({
        slot: g.mode === "box" ? "Box " + L[i] : "Guest",
        society: b.name, source: b.key, y0: b.y0, y1: b.y1, off: b.off,
        verdicts: tallyText(b.rows.map((r) => r.regime))
      }));
    }
    return { names, deal, parseDealId, blindFile, score, key, normName };
  }

  return Object.freeze({
    TOOL_VERSION, NODES, SLOW, ROLE, EDGES, LOOPS: LM, PLOTNAME, REGIME_MEANS, REGIME_COLOUR, PRAETORIAN_LINE, ARMNOTE,
    sn, label, ratio, f, tally, tallyText, mulberry,
    evalRow, buildSeries, skPhrase, verdict, analyse, build, storyText, createGame
  });
});
