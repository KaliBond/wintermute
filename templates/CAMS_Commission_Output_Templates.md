# CAMS Commission Output Templates

**Status:** Draft for service testing  
**Version:** 0.4  
**Date:** 10 December 2026

These templates accompany the GitHub issue form `.github/ISSUE_TEMPLATE/cams_report_commission.yml`. They distinguish a free prompt export from a commissioned full report. Placeholders in braces must be replaced. No placeholder may be presented as a result.

The detailed evidence rules are in [CAMS Curated Public-Source Set](https://github.com/KaliBond/wintermute/blob/main/templates/CAMS_Public_Source_Set.md). Every subject uses the [Universal CAMS Scorer Template](https://github.com/KaliBond/wintermute/blob/main/templates/CAMS_Universal_Scorer_Template.md). The prompts below encode the rules in the analysis layer. The user-facing statement and report transparency record expose the same rules before and after commissioning.

## 1. Public methodological transparency statement

Before requesting a report, a user can inspect the rules that govern it:

- **Public inputs only.** The analysis uses public URLs, bibliographic citations and named public datasets or corpora. There is no document-upload, private-file or confidential-collection option.
- **Financial context, not financial figures.** Financial reports may inform governance, resourcing, controls, dependencies and stated risks. The service does not extract, quote, calculate, compare or chart financial figures, and does not use them as proxies for CAMS scores.
- **Long-run change.** The analysis covers the selected window, including the opening baseline, major transitions and later outcomes. A relevant organisational, institutional, policy, electoral or societal cycle is examined only where evidence supports it. Partial cycles are disclosed.
- **One universal scorer.** Every subject type uses the same scorer template, eight nodes, four dimensions and output contract. Subject type changes the evidence and declared scale route, not the rubric. Five agents across three model families instantiate the template independently, with actual model identifiers and template version or commit recorded.
- **Independent scoring.** Agents do not read one another's scores, corpus comparators or signature assessments, and do not tune scores to expected events or patterns.
- **Canonical computation.** Derived metrics use the named canonical implementation and a verification record. Model arithmetic is not presented as canonical computation.
- **Global comparison.** The subject's trajectory is compared with the declared global CAMS corpus. Corpus version, coverage, matching method and limitations are reported. Global comparison is not a universal norm or a substitute for direct subject evidence.
- **Signature patterns.** Named CAMS signatures are tested as observed, absent or not testable. Matches include mismatches, uncertainty and alternative readings. They do not by themselves establish causation, verdicts or forecasts.
- **Evidence limits.** Thin evidence is NA. Scorer disagreement, source gaps, cross-scale portability limits and contrary evidence remain visible.
- **Measured speculation.** Evidence, inference and speculation are separate. Speculation includes confidence, time horizon and falsifiers.
- **Auditable outputs.** Sources, raw scores, ledgers, conventions, corrections and reproduction records accompany the report. Any deviation, failed check or uncompleted component is disclosed.

No prompt layer may silently relax these rules. If a rule cannot be applied, the affected output is marked incomplete, limited or NA as appropriate, and the reason is shown to the user.

## 2. Commission record

| Field | Confirmed value |
|---|---|
| GitHub issue | {issue URL and number} |
| Service | {Free prompt export / Paid full report} |
| Subject | {official subject name} |
| Subject type | {Company / Nation / Political party / Government department / Government instrumentality} |
| Jurisdiction or identifier | {identifier} |
| Requested period | {10 / 20 / 50 years} |
| Exact inclusive dates | {start date} to {end date} |
| Commission question | {question} |
| Applicable protocol and schema | {named protocol, version and schema} |
| Universal scorer version or commit | {identifier} |
| Scale-adaptation status | {validated route / portability study / unresolved} |
| Public corpus and version | {public corpus, release or repository commit} |
| Evidence cut-off | {date} |
| Delivery format | {agreed format} |

Do not begin scoring until the subject identity, exact window, protocol route, universal scorer version and public corpus are fixed. Any later change is a dated amendment with its reason and consequences recorded.

## 3. Free prompt export

The free deliverable contains one or both prompt formats below. It contains no completed scores, derived metrics, plots or report.

### 3.1 Export header

```text
Subject: {subject}
Subject type: {subject type}
Requested window: {exact inclusive dates}
Commission question: {question}
Applicable protocol and schema: {named protocol and version}
Universal scorer template: {version or commit}
Public corpus or source list: {public URLs, bibliographic citations, or named public corpus}
Export date: {date}
```

The applicable CAMS protocol and scoring schema must be named in the prompt pack. If they are unavailable, the prompt instructs the model to stop rather than invent one.

### 3.2 Single master prompt

```text
You are coordinating a CAMS evidence, scoring and analysis exercise, not writing a persuasive profile. The following methodological rules are mandatory. Do not silently relax them. If you cannot apply one, identify the affected output, mark it incomplete, limited or NA as appropriate, and disclose the reason.

Subject: {subject}
Subject type: {subject type}
Jurisdiction or identifier: {identifier}
Exact analysis window: {start date} to {end date}
Commission question: {question}
Applicable protocol and schema: {name them}
Universal scorer template: {version or commit and complete template text}
Public corpus or source list: {public URLs, bibliographic citations, or named public corpus}

A. Public evidence
Use only publicly accessible sources identified by URL, bibliographic citation or a named public dataset or corpus. Do not request document uploads, private files, purchased databases or confidential collections. Build a dated public-source ledger with publisher, date, locator, claim supported and limitation. Official material is an attributable account, not automatic truth. Include independent and contrary evidence where available.

B. Financial material
Financial reports may be read only for qualitative institutional context: governance, accountability, controls, dependencies, stated risks and stated organisational changes. Do not extract, quote, calculate, compare or chart financial figures. Do not produce financial ratios, valuations, market analysis, financial forecasts or investment advice. Do not use a financial quantity as a proxy for a CAMS score. Record any evidence gap created by this restriction.

C. Long-run and cycle coverage
Assess the full requested window, not only its endpoint. Curate evidence for the opening baseline, major transitions, stress or disruption where observed, responses and later outcomes. A relevant organisational, institutional, policy, electoral or societal cycle may be examined only where evidence supports it. Do not assume a regular or complete cycle, and do not choose phase boundaries to obtain a desired CAMS trajectory. Distinguish durable structural change from temporary variation and changes in source coverage. Disclose partial-cycle coverage.

D. Universal independent scoring
Use the supplied Universal CAMS Scorer Template unchanged for every subject type. Instantiate that same template five times across three model families. Do not create subject-specific scorer variants. Record the template version or commit, actual model family and exact model identifier for every run. If the required runs or model families cannot be supplied, report the shortfall rather than fabricating them.

For Archive, Craft, Flow, Hands, Helm, Lore, Shield and Stewards, produce raw Coherence, Capacity, Stress and Abstraction readings in the exact supplied schema, with a public-source-linked justification for every score. Use NA where evidence is thin. Do not convert NA to zero, interpolate silently, rename nodes, redefine dimensions or substitute another rubric. Agents must not read one another's scores, a prior compiled profile, corpus matches or signature assessments, and must not tune scores to expected events, comparators or signatures. Name the scale route and treat unvalidated transfer between nations and organisations as a portability limitation.

E. Canonical computation
Do not present model arithmetic as canonical computation. Derived quantities require the supplied canonical implementation and a verification record. Preserve immutable raw inputs, and record implementation version or commit, input hashes, seeds, sampling, alignment, aggregation and tie-breaking conventions. If verification fails, stop the interpretive compile and report the failure.

F. Global corpus and signature-pattern analysis after raw scoring
Declare the corpus name, public location, version or commit, coverage, omissions, inclusion rules and sampling conventions. “Global” is a coverage claim, not a claim of universal representativeness or normative superiority.

Compare trajectories, including baseline, transitions, responses and later outcomes, rather than endpoints alone. Declare the features or canonical operators, normalisation, alignment, missing-data rule, matching method and validation status. Report matches and material mismatches. Cross-scale resemblance is a portability question, not assumed equivalence. Corpus matching does not replace direct subject evidence or establish causation.

Test only the signature patterns named in the applicable CAMS protocol. Record each as observed, absent or not testable, with canonical quantities, dates, mismatches, uncertainty and an alternative or adaptive reading where supported. Do not invent signatures, thresholds or formulae. Do not turn a pathology signature into a moral verdict or forecast.

G. Transparency and outputs
Separate data, inference and measured speculation. Preserve scorer disagreement, NA cells, source gaps, failed checks and contrary evidence. Give each speculation a rationale, confidence statement, time horizon and falsifier. Include source, CAMS coverage, cycle coverage and comparison ledgers, a run manifest, a correction log and reproduction references. Show the user a plain-language methodological transparency statement and disclose every deviation or uncompleted component.

Return the raw scoring table in the supplied schema, with commentary in separate justification and public-source ledgers. Then return the comparative analysis and report only if the required canonical inputs and verification are available. List all missing evidence, contested cells and work not completed.
```

### 3.3 Universal scorer template

Use the [Universal CAMS Scorer Template](https://github.com/KaliBond/wintermute/blob/main/templates/CAMS_Universal_Scorer_Template.md) as the only scorer prompt for companies, nations, political parties, government departments and government instrumentalities.

For a free prompt export, embed the complete current universal template rather than substituting a summary or subject-specific variant. For a commissioned run:

- instantiate the same template five times across three model families;
- vary only the declared run parameters, evidence list and actual model identity;
- record the same template version or commit on every run;
- keep clean scoring CSV separate from justification and run records;
- do not supply corpus comparators or signature assessments to any scorer;
- apply any protocol amendment identically to all five runs and date it before scoring;
- treat universal scoring as invariant instructions, not scale-blind interpretation.

### 3.4 Compiler prompt

```text
You are the CAMS compiler and transparency checker. Do not introduce new scores, overwrite raw readings or conceal a methodological deviation.

Inputs: {five raw scoring runs}, {universal scorer template version or commit}, {public-source ledgers}, {applicable protocol}, {canonical implementation}, {declared public corpus and version}, {cycle coverage ledger}, {signature-pattern protocol}.

1. Verify that every run used the same universal scorer template version or commit, with no subject-specific edits. Verify subject identity, exact dates, schema, run identifiers and actual model identifiers. Report template drift, duplicate runs, missing model families and unfulfilled five-agent or three-family requirements.
2. Preserve immutable raw inputs. Verify that only public sources were used and that no upload, private file or confidential collection entered the analysis.
3. Audit financial sources. They may support qualitative institutional context only. Remove or mark out of scope any financial figure, ratio, valuation, market analysis, financial forecast or financial proxy for a CAMS score, and disclose the affected result.
4. Check long-run and cycle coverage. Require baseline, transition and later-outcome evidence where available. Mark partial cycles, unsupported phase boundaries and durable-versus-temporary uncertainty. Do not invent a complete cycle.
5. Run only the supplied canonical computation. Record implementation version or commit, input hashes, verification result, seeds, sampling, alignment, aggregation and tie-break conventions. If verification fails, stop the interpretive compile and report the failure locus.
6. Compile scorer agreement, disagreement, NA cells and source coverage before interpretation. Do not convert disagreement into false precision.
7. After raw scoring is fixed, compare the trajectory with the declared global corpus. Report corpus version, coverage, omissions, matching method, normalisation, alignment, missing-data rules, validation status and material mismatches. Treat cross-scale comparison as a portability question and exploratory matching as exploratory.
8. Test only named CAMS signature patterns. Record observed, absent or not testable, with canonical quantities, dates, mismatches, uncertainty and alternative or adaptive readings. Do not invent signatures, thresholds or formulae, and do not claim causation from resemblance.
9. Produce the report structure below, including a user-visible methodological transparency record. Separate evidence, inference and measured speculation. Give each speculation a rationale, confidence statement, time horizon and falsifier.
10. Include the run manifest, universal template version, source, coverage, cycle and comparison ledgers, correction log and reproduction references. Disclose every failed check, deviation, missing input and uncompleted component. Do not invent numbers, figures, citations or model identities.
```

## 4. Paid full report skeleton

# CAMS Report: {subject}

**Subject type:** {subject type}  
**Analysis window:** {exact inclusive dates}  
**Commission question:** {question}  
**Evidence cut-off:** {date}  
**Protocol and schema:** {protocol and version}  
**Universal scorer template:** {version or commit}  
**Public corpus:** {corpus and version or commit}  
**Report status:** {Draft / Final}  
**Commission reference:** {issue or private reference}

### Scope and method

{One paragraph stating the public evidence base, financial-context restriction, long-run and cycle coverage, applicable scale route, unchanged universal scorer template used by five agents across three model families, canonical computation, global corpus and signature-pattern comparison, and major coverage limits. State explicitly if any part of the commissioned specification could not be completed.}

### Methodological transparency record

| Rule | Implementation in this report | Deviation, gap or failed check |
|---|---|---|
| Public sources only; no uploads or private files | {source ledger and access rule} | {disclosure or none} |
| Financial reports used for context, never financial figures | {financial-source audit} | {excluded material and consequence} |
| Full-window and cycle coverage | {baseline, transitions, outcomes, partial-cycle status} | {coverage gap} |
| Same universal scorer template for every subject and run | {template version or commit and drift check} | {template drift or none} |
| Five agents across three model families | {run manifest reference} | {shortfall or none} |
| Independent scoring without corpus or signature tuning | {blinding and independence check} | {breach or none} |
| Canonical computation and verification | {implementation and verification reference} | {failure or none} |
| Declared global corpus and trajectory matching | {corpus, coverage and matching reference} | {coverage or method limit} |
| Named signature patterns tested | {signature ledger reference} | {not-testable items} |
| NA, disagreement and contrary evidence preserved | {coverage and disagreement reference} | {limitation} |
| Speculation separated and falsifiable | {speculation table reference} | {limitation} |
| Reproduction and correction records | {archive references} | {missing component or none} |

### Run manifest

| Run | Universal scorer version or commit | Agent | Model family | Exact model identifier | Scoring date | Protocol/schema | Public corpus or evidence freeze |
|---|---|---|---|---|---|---|---|
| R1 | {version or commit} | {agent} | {actual family} | {actual identifier} | {date} | {version} | {freeze} |
| R2 | {version or commit} | {agent} | {actual family} | {actual identifier} | {date} | {version} | {freeze} |
| R3 | {version or commit} | {agent} | {actual family} | {actual identifier} | {date} | {version} | {freeze} |
| R4 | {version or commit} | {agent} | {actual family} | {actual identifier} | {date} | {version} | {freeze} |
| R5 | {version or commit} | {agent} | {actual family} | {actual identifier} | {date} | {version} | {freeze} |

### Canonical verification record

- Implementation and version or commit: {identifier}
- Input files and hashes: {appendix reference}
- Schema and bond-drift verification: {result, including maximum absolute drift where applicable}
- Seeds, sampling, alignment, aggregation and tie-break conventions: {appendix reference}
- Verification failures or uncomputed quantities: {plain statement or none}

## 1. Organisational Personality

Use this section as heuristic compression of recurring organisational arrangements, not as literal psychology or a claim that the subject is a super-organism.

### 1.1 Concise profile

{One evidence-constrained paragraph identifying the most stable patterns, the principal internal tension and what changed over the window and relevant cycle.}

### 1.2 Enduring patterns and changes

| Pattern | Public evidence and dates | CAMS interpretation | Counter-evidence or alternative reading | Confidence |
|---|---|---|---|---|
| {pattern} | {public sources} | {inference} | {counter-evidence} | {rationale, not false precision} |

### 1.3 What the personality label does not explain

{State the label's limits, important exceptions and any scale-portability problem.}

## 2. Current Challenges

Challenges are assessed as of {end year or evidence cut-off}. Do not silently import conditions from outside the requested window.

| Challenge | Dated observable public evidence | Functions or relationships affected | Inference | Alternative reading | Confidence and evidence gap |
|---|---|---|---|---|---|
| {challenge} | {public sources and years} | {nodes or bonds, where supported} | {inference} | {alternative} | {confidence and gap} |

### 2.1 Near-term constraints

{List constraints supported by the public evidence. Do not turn these into forecasts.}

### 2.2 Adaptive capacities and countervailing evidence

{Report capacities, reforms, buffers or contrary evidence with the same prominence as damage.}

## 3. CAMS Metrics and Interpretation

### 3.1 Coverage and NA accounting

| Node | Requested observations | Scored observations | NA observations | Main evidence gap | Contested runs |
|---|---:|---:|---:|---|---|
| Archive | {n} | {n} | {n} | {gap} | {runs} |
| Craft | {n} | {n} | {n} | {gap} | {runs} |
| Flow | {n} | {n} | {n} | {gap} | {runs} |
| Hands | {n} | {n} | {n} | {gap} | {runs} |
| Helm | {n} | {n} | {n} | {gap} | {runs} |
| Lore | {n} | {n} | {n} | {gap} | {runs} |
| Shield | {n} | {n} | {n} | {gap} | {runs} |
| Stewards | {n} | {n} | {n} | {gap} | {runs} |

### 3.2 Long-run trajectory and cycle coverage

{Present the opening baseline, major transitions, responses and later outcomes. Identify the relevant cycle only where supported, mark partial-cycle coverage, and distinguish structural change from temporary variation and changes in source coverage. Include the cycle coverage ledger.}

### 3.3 Node and system results

{Insert only results reproduced by the canonical pipeline. Identify the year, sampling interval, run aggregation and uncertainty convention beside every table. Keep raw C/K/S/A readings and justification strings in the appendices.}

### 3.4 Scorer agreement and disagreement

{Summarise agreement, spread and contested cells. Do not treat identical outputs from connected systems as independent witnesses. Name any non-canonical scorer and set it aside.}

### 3.5 Interpretation

{Interpret component levels and cross-node structure within the supported scope. Distinguish state from relation, measurement from generative theory, and chronic weakness from episode damage. Report failed checks plainly.}

## 4. CAMS Signature Patterns

Pathology language diagnoses an arrangement, not a moral verdict. A signature may be adaptive in a particular case. Do not invent a signature, threshold or formula for the commission.

| Named signature | Status: observed / absent / not testable | Public evidence and dates | Canonical quantities involved | Material mismatches | Alternative or adaptive reading | Confidence and interpretation limit |
|---|---|---|---|---|---|---|
| {signature} | {status} | {public sources} | {computed quantities} | {mismatches} | {alternative} | {confidence and limit} |

## 5. Global Corpus Pattern Matching

**Public corpus and freeze:** {corpus, version or commit}  
**Coverage and omissions:** {regions, periods, subject types and gaps}  
**Matching method:** {variables or canonical operators, distance or similarity measure, normalisation, alignment and missing-data rule}  
**Validation status:** {exploratory / preregistered / held-out result}

| Comparator | Subject segment and dates | Matching features | Material mismatches | Similarity result and uncertainty | Alternative reading | What the comparison can and cannot support |
|---|---|---|---|---|---|---|
| {comparator} | {segment and dates} | {features} | {mismatches} | {computed result} | {alternative} | {scope} |

Compare trajectories rather than endpoints alone. Cross-scale resemblance is a portability question. An analogy is not evidence of causation. If no defensible match exists, report no match.

## 6. Dashboard Plots

| Figure | Plot | Data and period | Ensemble or uncertainty display | Reproduction reference |
|---|---|---|---|---|
| Figure 1 | Eight-node trajectories | {data and years} | {spread or NA display} | {script and output} |
| Figure 2 | Canonical system metrics | {data and years} | {uncertainty} | {script and output} |
| Figure 3 | Long-run cycle segments, stress episodes or regimes, if supported | {data and years} | {sensitivity and partial-cycle status} | {script and output} |
| Figure 4 | Global corpus comparison | {declared comparator set} | {matching uncertainty} | {script and output} |
| Figure 5 | Evidence coverage and NA map | {requested window} | Not applicable | {script and output} |

Do not include a plot category for which no defensible data exist. Financial figures and financial charts remain excluded. Every displayed number must be traceable to the reproducible archive.

## 7. Measured Speculation

This section is explicitly speculative and separate from the empirical findings.

| Proposition | Public evidence and inference supporting it | Confidence and rationale | Time horizon | Falsifier or disconfirming observation | Alternative explanation |
|---|---|---|---|---|---|
| {proposition} | {basis} | {calibrated qualitative statement} | {horizon} | {observable test} | {alternative} |

Do not describe a proposition as a validated forecast unless a separate forecasting protocol and out-of-sample result support that description.

## 8. Limitations and Correction Log

Address, at minimum:

- scale portability and the selected protocol route;
- public-source coverage, financial-context restrictions, sampling gaps and the effect of NA cells;
- partial-cycle coverage and uncertainty in phase boundaries;
- corpus coverage, matching limitations, exploratory status and material mismatches;
- universal-template version drift or subject-specific prompt amendments;
- scorer disagreement, model dependence and shared-source or common-mode contamination;
- resolution limits and any multiple-comparison status;
- the distinction between a retained working architecture and a proven minimum node set;
- any methodological deviation or commissioned component that could not be delivered.

| Date | Correction or amendment | Reason | Results affected |
|---|---|---|---|
| {date} | {change} | {reason} | {tables, figures or interpretations} |

## Appendices

- **A. Raw scoring archive:** immutable C/K/S/A inputs, NA values and run identifiers.
- **B. Justification ledger:** score identifier, public evidence, reasoning and uncertainty.
- **C. Public-source ledger:** source identifier, date, public URL or bibliographic locator, claim supported, access date and limitation.
- **D. Coverage ledgers:** CAMS coverage, cycle coverage and global comparison ledgers.
- **E. Reproducibility record:** consolidated script, universal scorer version or commit, environment, seeds, hashes, conventions and expected headline values.
- **F. Full metric tables and figure data:** canonical outputs with no hand-entered headline figures.

## 5. Draft service acceptance checks

- [ ] A free test submission produces only the selected prompt export.
- [ ] A paid test submission is clearly marked as an enquiry and triggers no payment collection.
- [ ] The user can inspect the methodological rules, analysis prompts and universal scorer before submitting.
- [ ] The master, universal scorer and compiler prompts contain the same public-source, financial, long-run, corpus, signature and transparency rules shown to the user.
- [ ] Every subject type uses the same universal scorer template, with no subject-specific scorer variant.
- [ ] All five runs record the same universal template version or commit, and any drift is disclosed.
- [ ] The form rejects missing subject, period, end year and commission question fields.
- [ ] A company, nation, party, department and instrumentality can each be disambiguated without changing the CAMS terms.
- [ ] Only public URLs, bibliographic citations and named public datasets or corpora are used, with no document-upload or private-file option.
- [ ] Financial sources are used for institutional context only, with no financial figures, ratios, valuations, market analysis or financial scoring proxies.
- [ ] Long-run baseline, transitions and later outcomes are covered where evidence permits, and partial cycles are disclosed.
- [ ] Independent agents cannot see corpus matches or signature assessments before submitting raw scores.
- [ ] The exact protocol and schema are confirmed before scoring.
- [ ] Five runs and three model families are evidenced by actual identifiers, or any shortfall is disclosed.
- [ ] Global corpus coverage, matching method, trajectory mismatches and cross-scale limitations are reported.
- [ ] Named signatures are recorded as observed, absent or not testable, with no invented thresholds or formulae.
- [ ] NA cells and scorer disagreement survive into the report.
- [ ] Every metric and plot can be regenerated from the archived inputs.
- [ ] Pathology interpretations include alternative or adaptive readings.
- [ ] Speculation includes confidence, time horizon and falsifiers.
- [ ] The report includes a completed methodological transparency record and discloses every deviation or uncompleted component.
- [ ] Public issues contain no confidential material, private personal information or payment details.
- [ ] A separate private payment and delivery route is tested before the draft label is removed.
