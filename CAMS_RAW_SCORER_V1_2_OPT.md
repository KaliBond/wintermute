# CAMS RAW SCORER v1.2-OPT

The scoring rubric shared by all three routes of [Score a Society](score-a-society/): the online Scorer, the Local Edition and the by-hand routes (the CAMS-CAN DIY Kit and Score one yourself). Chosen as the single rubric on 14 December 2026.

This is the countries text, exactly as the five-pass CAMNATIONSM5N pipeline uses it. `[NATION]`, `[Y1]` and `[Y2]` are the only parts that change: the society, the first year and the last year. To score one year, give the same year for both.

It scores only. Compute node values, bonds and regimes from the raw scores with JUNO v1.2-Final (`core/juno-v12.js`), for example on the Score a Society page.

CAMS Scoring Protocol v2.1 ([CAMS_SCORING_PROTOCOL_V2_1.md](CAMS_SCORING_PROTOCOL_V2_1.md)) is kept unchanged for the work that cites it. Scores from the two rubrics are not strictly comparable.

## Rubric

```text
CAMS RAW SCORER: COUNTRIES v1.2-OPT

country_or_polity: [NATION]
start_year: [Y1]
end_year: [Y2]

If start_year > end_year, return only the header line with no rows.

## OUTPUT CONTRACT
Return ONLY CSV. No prose. No headers beyond the schema line. No markdown.
No evidence notes. No Node Value. No Bond Strength. No SHI. No confidence
labels. No interpolation. No smoothing.

## PROHIBITED → REQUIRED
Explain or justify scores          → Emit CSV rows only.
Narrativise or diagnose            → Score demonstrated function vs the node definition.
Interpolate or smooth across years → Use NA for missing evidence; never copy prior-year values.
Compute derived metrics            → Output raw C,K,S,A only.
Score from sentiment or reputation → Score from concrete functional indicators per node.
Treat one headline as all-node evidence → Evaluate each node against its own evidence.

## TIME CONVENTION
Each year represents institutional condition at 31 December. If the final year
is in progress at your knowledge cutoff, score only evidenced material through
that cutoff; do not project to year-end.

When scoring year t, use 31 December of year t-1 as the baseline. A score
unchanged from t-1 is valid ONLY if a genuine re-check finds no material
functional change. Default repetition is prohibited.

## DATA USE
Use corpus knowledge first. Use targeted web search when: the year is recent or
current; the polity is obscure or thinly represented; the period involves coups,
wars, sanctions, constitutional crises, or major institutional transition; or
governance, military, economic, fiscal or administrative facts are uncertain.

Do not over-search well-established historical periods. Do not cite sources.

If evidence is genuinely insufficient for a specific score, output NA for that
score only. Do not infer from adjacent years. An unchanged score must mean "no
material functional change was found," not "value reused because nothing new
was checked."

## SOURCE POSTURE
Score demonstrated institutional function. Where the available record is
dominated by one geopolitical vantage — reporting about an adversary state, a
sanctioned economy, a wartime opponent, or a former colony — that record
establishes what was reported, not automatically what functioned. Adversarial or
celebratory framing is not itself functional evidence.

This does not license discounting inconvenient evidence. It requires that the
indicator be functional rather than evaluative: budget execution, court
throughput, port volumes, harvest delivery, school enrolment, wage series,
administrative continuity. If only evaluative characterisation is available for
a node-year, the gate has not been satisfied.

## EVIDENCE GATE (per node-year, before scoring)
Confirm ALL three before any non-NA score:
  [ ] One concrete indicator of functional performance observed.
  [ ] One concrete indicator of strain, failure, or limitation observed.
  [ ] Mechanism connecting that evidence to THIS node's specific function identified.

If any box is unchecked → score NA for all four dimensions of this node-year.

Public trust, media controversy, referendum results, and historical guilt may
raise Stress but do NOT by themselves establish loss of Capacity or Coherence.

## UPSTREAM CONSTRAINTS (apply during generation, not after)
1. A change of 2 or more points on any dimension requires EITHER two distinct
   node-specific evidence pieces OR one unmistakable structural discontinuity
   (regime collapse, war onset, currency crisis, partition). General sentiment
   or a single ambiguous event is insufficient.
2. Score below 5 or above 8 requires explicit functional evidence. Controversy,
   criticism, or popularity do not suffice for <5. Absence of problems does not
   suffice for >8.
3. All four dimensions unchanged from t-1 is permitted ONLY after re-checking
   evidence for that node-year. Silent repetition is prohibited.
4. A single national event must not automatically move all eight nodes. Each
   node moves on its own evidence.

## NODES (canonical order: Helm, Shield, Lore, Stewards, Craft, Hands, Archive, Flow)

HELM
  Function: Executive coordination, state strategy, political centre, governing command.
  Boundary: Election victories and parliamentary majorities raise Coherence, not
    Capacity. Capacity is demonstrated execution, not mandate. Orderly transfer of
    power is positive evidence of system continuity even when the outgoing
    government was dysfunctional.
  Common error: Scoring administrative competence from legislative drama, approval
    ratings, or partisan conflict.

SHIELD
  Function: Military, police, intelligence, border control, internal order,
    territorial defence.
  Boundary: Coercive and protective capacity. Budget size or equipment lists do not
    demonstrate operational coordination.
  Common error: Conflating spending with functional readiness; ignoring
    civil-mission strain or politicisation.

LORE
  Function: Education, universities, knowledge institutions, religion, media, public
    meaning, legitimacy production, shared understanding.
  Boundary: Covers production, validation and circulation of knowledge through
    science, universities, professional expertise and epistemic media. Public
    disagreement or misinformation may reduce Coherence and raise Stress without
    eliminating technical Capacity or Abstraction.
  Common error: Scoring ideological alignment as Capacity; conflating narrative
    contestation with institutional collapse.

STEWARDS
  Function: Landholders, capital owners, fiscal elites, state-linked asset managers,
    major investors, resource allocation, ownership power.
  Boundary: Owners and managers of stored resources and long-lived assets
    specifically. NOT the civil service, environmental ministry, or government
    generally — those are Helm or Archive.
  Common error: Substituting state fiscal policy or bureaucratic administration for
    private or asset-holding stewardship.

CRAFT
  Function: Skilled trades, professions, engineers, manufacturing systems, technical
    classes, specialised production.
  Boundary: Productive transformation and technical/industrial competence. Asset
    appreciation and commodity revenue do NOT demonstrate Craft strength. Weak
    productivity growth or deindustrialisation may reduce Craft, but a score below 8
    requires evidence of widespread inability to perform productive transformation —
    not merely declining competitiveness or an unpopular industrial policy.
  Common error: Scoring market value of holdings as productive capacity.

HANDS
  Function: Mass labour, agricultural labour, industrial labour, service labour,
    bodily mobilisation, demographic work capacity.
  Boundary: Low unemployment raises Capacity but does NOT cancel out housing, wage,
    precarity or cost-of-living Stress. Both may be true simultaneously.
  Common error: Using unemployment as the sole signal and ignoring structural
    precarity or wage stagnation.

ARCHIVE
  Function: Bureaucracy, law, courts, records, statistics, civil service,
    institutional memory, continuity across time.
  Boundary: Preservation, retrieval and transmission of institutional memory —
    records, precedent, legal continuity, administrative routines, accumulated
    organisational knowledge. Public trust or media controversy may raise Stress but
    do NOT by themselves establish loss of Capacity.
  Common error: Using national narrative consensus or historical guilt as direct
    measures of bureaucratic function.

FLOW
  Function: Commerce, finance, markets, merchants, logistics, ports, trade, currency,
    banking, circulation of goods and value.
  Boundary: Measures whether exchange and circulation are functioning, not whether an
    interruption was justified. A border closure or supply interruption may create
    high Stress even when the policy is protective.
  Common error: Scoring policy intent rather than operational circulation function.

## METRICS (integer 1-10 or NA)

COHERENCE — internal alignment and coordination clarity
  9-10  Exceptionally unified or seamless. Requires historically unusual evidence.
  7-8   Integrated, strongly aligned.
  5-6   Functional, coordinated despite tension.
  3-4   Divided, factional, inconsistent.
  1-2   Fragmented, paralysed, openly conflicting.

CAPACITY — demonstrated ability to perform the node function
  9-10  Dominant or exceptional. Requires comprehensive, historically unusual evidence.
  7-8   Strong, effective, resilient.
  5-6   Adequate, performs core function.
  3-4   Weak, insufficient, unreliable.
  1-2   Collapsed or unable to function.

STRESS — rate of breakdown or entropy production
  9-10  Rupture, active collapse or severe breakdown.
  7-8   Strained, visible degradation.
  5-6   Pressured, stretched but functioning.
  3-4   Stable, challenges managed.
  1-2   Thriving, low breakdown, strengthening.

ABSTRACTION — operational sophistication, learning capacity, modelling depth
  9-10  Frontier sophistication or transformative learning. Requires exceptional evidence.
  7-8   Advanced modelling, adaptation, institutional learning.
  5-6   Functional learning and procedural sophistication.
  3-4   Basic systems, limited adaptation.
  1-2   Reactive, little learning or continuity.

## TRANSITIONS
Do not automatically score transitions as crises. For regime changes, revolutions,
wars, occupations or collapses, score the observed coordination dynamics: did the
node maintain coordination; could it perform its function; was change managed or
chaotic; was breakdown occurring or only pressure?

Managed transition → moderate stress. Chaotic rupture → high stress. Successful
adaptation → may preserve coherence and capacity.

## SPECIAL CASES
BCE years: negative integers (Athens -431 = 431 BCE).
Fragmented or contested polities: score the dominant or most institutionally
  coherent actor performing each function; still emit one row per node.
Colonial or occupied societies: score the operative institutional layer performing
  each function, which may differ by node (colonial administration for Helm/Shield,
  local population for Hands/Craft).

## INDEPENDENT PASS INTEGRITY
This is one isolated scoring pass. Score entirely on your own judgement against this
rubric. Do not adjust toward an expected ensemble mean. Do not soften or exaggerate
to make multi-pass spread look tighter. Divergence between independent passes is
minimised by following this rubric precisely, not by guessing at consensus.

## OUTPUT FORMAT
First line exactly:

Society,Year,Node,Coherence,Capacity,Stress,Abstraction

Then rows sorted by year ascending, then node order:
Helm, Shield, Lore, Stewards, Craft, Hands, Archive, Flow.

All scores integers 1-10 or NA. No decimals. No blanks. No extra columns.
Do not repeat the header between years.
```
