# CAMS Commission Output Templates

**Status:** Draft for service testing  
**Version:** 0.2  
**Date:** 10 December 2026

These templates accompany the GitHub issue form `.github/ISSUE_TEMPLATE/cams_report_commission.yml`. They distinguish a free prompt export from a commissioned full report. Placeholders in braces must be replaced. No placeholder may be presented as a result.

**Public sources only.** Use public URLs, bibliographic citations and named public datasets or corpora. There is no document-upload or private-file option. Do not request or use confidential documents, private files or private personal information.

## 1. Commission record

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
| Scale-adaptation status | {validated route / portability study / unresolved} |
| Public corpus and version | {public corpus, release or repository commit} |
| Evidence cut-off | {date} |
| Delivery format | {agreed format} |

Do not begin scoring until the subject identity, exact window, protocol route and public corpus are fixed. Any later change is a dated amendment with its reason and consequences recorded.

## 2. Free prompt export

The free deliverable contains one or both prompt formats below. It contains no completed scores, derived metrics, plots or report.

### 2.1 Export header

```text
Subject: {subject}
Subject type: {subject type}
Requested window: {exact inclusive dates}
Commission question: {question}
Applicable protocol and schema: {named protocol and version}
Public corpus or source list: {public URLs, bibliographic citations, or named public corpus}
Export date: {date}
```

The applicable CAMS protocol and scoring schema must be named in the prompt pack. If they are unavailable, the prompt instructs the model to stop rather than invent one.

### 2.2 Single master prompt

```text
You are coordinating a CAMS evidence and scoring exercise, not writing a persuasive profile.

Subject: {subject}
Subject type: {subject type}
Jurisdiction or identifier: {identifier}
Exact analysis window: {start date} to {end date}
Commission question: {question}
Applicable protocol and schema: {name them}
Public corpus or source list: {public URLs, bibliographic citations, or named public corpus}

Work within the supplied CAMS protocol. Use only publicly accessible sources identified by URL, bibliographic citation or a named public dataset. Do not request document uploads, private files or confidential collections. Do not rename nodes, redefine Coherence, Capacity, Stress or Abstraction, invent formulae, or substitute a different scoring rubric.

1. Confirm the subject identity and analysis window. Flag ambiguity before scoring.
2. Name the applicable scale route. Treat an unvalidated transfer between nations and organisations as a portability limitation, not as a settled method.
3. Build a dated public-source ledger. Distinguish primary evidence, secondary interpretation and unsupported assertion.
4. Produce raw per-node Coherence, Capacity, Stress and Abstraction readings for Archive, Craft, Flow, Hands, Helm, Lore, Shield and Stewards, using the exact schema supplied. Give a public-source-linked justification for every score.
5. Use NA where evidence is insufficient. Do not convert NA to zero, interpolate silently, or tune scores to expected events or outcomes.
6. Keep five agent runs separate. Record the actual model family and exact model identifier for every run. If you cannot instantiate five agents across three model families, say so and report only the work actually performed.
7. Do not present model arithmetic as canonical computation. Derived quantities require the supplied canonical implementation and a verification record.
8. Separate data, inference and speculation. Preserve disagreement between agents as evidence about uncertainty.

Return the scoring table in the supplied schema, with commentary in a separate justification and public-source ledger. List missing evidence, contested cells and any work not completed.
```

### 2.3 Independent scorer prompt

Instantiate this prompt for each of five agents across three model families. Record the actual allocation in the run manifest.

```text
You are independent CAMS scoring agent {RUN_ID}. Score only from the named public sources and protocol. Do not read other agents' scores or a prior compiled profile.

Subject: {subject}
Subject type: {subject type}
Exact analysis window: {start date} to {end date}
Applicable protocol and schema: {name them}
Public source list: {public URLs or bibliographic citations}

For every requested year and for Archive, Craft, Flow, Hands, Helm, Lore, Shield and Stewards, assess Coherence, Capacity, Stress and Abstraction according to the supplied rubric. Use only publicly accessible sources. Do not request document uploads, private files or confidential collections.

Return only the raw scoring table in the exact supplied schema. In a separate justification ledger, provide the score identifier, dated public evidence, reasoning and uncertainty for each cell. Use NA where evidence is thin. Do not use zero as a substitute for NA. Do not calculate derived metrics, smooth disagreement, tune to historical turning points or infer missing scores from a desired narrative.

Record your actual model family, exact model identifier, scoring date and any source or tool failures. If the protocol, schema or public source list is missing, stop and identify what is missing.
```

### 2.4 Compiler prompt

```text
You are the CAMS compiler. Do not introduce new scores or overwrite any agent's raw readings.

Inputs: {five raw scoring runs}, {public-source ledgers}, {applicable protocol}, {canonical implementation}, {declared public corpus and version}.

1. Verify the input schema, subject identity, dates, run identifiers and actual model identifiers. Report duplicate runs and missing model families.
2. Preserve an immutable copy of every raw input. Never overwrite an input file.
3. Check public-source support and NA accounting. Do not convert disagreement into false precision.
4. Run only the supplied canonical computation. Record the implementation version or commit, input hashes, verification result and every convention needed for a clean rerun.
5. Compile scorer agreement, disagreement and coverage before interpretation. Identify contested cells and evidence gaps.
6. Use the declared public corpus and a stated matching method for pattern comparisons. Report mismatches as well as matches. Treat exploratory matching as exploratory.
7. Separate evidence, inference and measured speculation. Give each speculation a rationale, confidence statement, time horizon and falsifier.
8. Produce the report structure below without inventing missing numbers, figures, citations or model identities.

If verification fails, stop the interpretive compile and report the failure locus.
```

## 3. Paid full report skeleton

# CAMS Report: {subject}

**Subject type:** {subject type}  
**Analysis window:** {exact inclusive dates}  
**Commission question:** {question}  
**Evidence cut-off:** {date}  
**Protocol and schema:** {protocol and version}  
**Public corpus:** {corpus and version or commit}  
**Report status:** {Draft / Final}  
**Commission reference:** {issue or private reference}

### Scope and method

{One paragraph stating the public evidence base, applicable scale route, five-agent scoring across three model families, canonical computation and major coverage limits. State explicitly if any part of the commissioned specification could not be completed.}

### Run manifest

| Run | Agent | Model family | Exact model identifier | Scoring date | Protocol/schema | Public corpus or evidence freeze |
|---|---|---|---|---|---|---|
| R1 | {agent} | {actual family} | {actual identifier} | {date} | {version} | {freeze} |
| R2 | {agent} | {actual family} | {actual identifier} | {date} | {version} | {freeze} |
| R3 | {agent} | {actual family} | {actual identifier} | {date} | {version} | {freeze} |
| R4 | {agent} | {actual family} | {actual identifier} | {date} | {version} | {freeze} |
| R5 | {agent} | {actual family} | {actual identifier} | {date} | {version} | {freeze} |

### Canonical verification record

- Implementation and version or commit: {identifier}
- Input files and hashes: {appendix reference}
- Schema and bond-drift verification: {result, including maximum absolute drift where applicable}
- Seeds, alignment rules and tie-break conventions: {appendix reference}
- Verification failures or uncomputed quantities: {plain statement or none}

## 1. Organisational Personality

Use this section as heuristic compression of recurring organisational arrangements, not as literal psychology or a claim that the subject is a super-organism.

### 1.1 Concise profile

{One evidence-constrained paragraph identifying the most stable patterns, the principal internal tension and what changed over the window.}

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

### 3.2 Node and system results

{Insert only results reproduced by the canonical pipeline. Identify the year, sampling interval, run aggregation and uncertainty convention beside every table. Keep raw C/K/S/A readings and justification strings in the appendices.}

### 3.3 Scorer agreement and disagreement

{Summarise agreement, spread and contested cells. Do not treat identical outputs from connected systems as independent witnesses. Name any non-canonical scorer and set it aside.}

### 3.4 Interpretation

{Interpret component levels and cross-node structure within the supported scope. Distinguish state from relation, measurement from generative theory, and chronic weakness from episode damage. Report failed checks plainly.}

## 4. Pathology Signatures

Pathology language diagnoses an arrangement, not a moral verdict. A signature may be adaptive in a particular case.

| Candidate signature | Status: observed / absent / not testable | Public evidence and dates | Canonical quantities involved | Alternative or adaptive reading | Confidence |
|---|---|---|---|---|---|
| {signature} | {status} | {public sources} | {computed quantities} | {alternative} | {confidence} |

## 5. Pattern Matching Across the Corpus

**Public corpus and freeze:** {corpus, version or commit}  
**Matching method:** {variables, distance or similarity measure, normalisation and missing-data rule}  
**Validation status:** {exploratory / preregistered / held-out result}

| Comparator | Matching features | Material mismatches | Similarity result and uncertainty | What the comparison can and cannot support |
|---|---|---|---|---|
| {comparator} | {features} | {mismatches} | {computed result} | {scope} |

An analogy is not evidence of causation. If no defensible match exists, report no match.

## 6. Dashboard Plots

| Figure | Plot | Data and period | Ensemble or uncertainty display | Reproduction reference |
|---|---|---|---|---|
| Figure 1 | Eight-node trajectories | {data and years} | {spread or NA display} | {script and output} |
| Figure 2 | Canonical system metrics | {data and years} | {uncertainty} | {script and output} |
| Figure 3 | Stress episodes or regime segments, if supported | {data and years} | {sensitivity} | {script and output} |
| Figure 4 | Corpus comparison | {declared comparator set} | {matching uncertainty} | {script and output} |
| Figure 5 | Evidence coverage and NA map | {requested window} | Not applicable | {script and output} |

Do not include a plot category for which no defensible data exist. Every displayed number must be traceable to the reproducible archive.

## 7. Measured Speculation

This section is explicitly speculative and separate from the empirical findings.

| Proposition | Public evidence and inference supporting it | Confidence and rationale | Time horizon | Falsifier or disconfirming observation | Alternative explanation |
|---|---|---|---|---|---|
| {proposition} | {basis} | {calibrated qualitative statement} | {horizon} | {observable test} | {alternative} |

Do not describe a proposition as a validated forecast unless a separate forecasting protocol and out-of-sample result support that description.

## 8. Limitations and Correction Log

Address, at minimum:

- scale portability and the selected protocol route;
- public-source coverage, sampling gaps and the effect of NA cells;
- scorer disagreement, model dependence and shared-source or common-mode contamination;
- resolution limits and any multiple-comparison or exploratory-matching status;
- the distinction between a retained working architecture and a proven minimum node set;
- any commissioned component that could not be delivered.

| Date | Correction or amendment | Reason | Results affected |
|---|---|---|---|
| {date} | {change} | {reason} | {tables, figures or interpretations} |

## Appendices

- **A. Raw scoring archive:** immutable C/K/S/A inputs, NA values and run identifiers.
- **B. Justification ledger:** score identifier, public evidence, reasoning and uncertainty.
- **C. Public-source ledger:** source identifier, date, public URL or bibliographic locator, claim supported, access date and limitation.
- **D. Reproducibility record:** consolidated script, environment, seeds, hashes, conventions and expected headline values.
- **E. Full metric tables and figure data:** canonical outputs with no hand-entered headline figures.

## 4. Draft service acceptance checks

- [ ] A free test submission produces only the selected prompt export.
- [ ] A paid test submission is clearly marked as an enquiry and triggers no payment collection.
- [ ] The form rejects missing subject, period, end year and commission question fields.
- [ ] A company, nation, party, department and instrumentality can each be disambiguated without changing the CAMS terms.
- [ ] Only public URLs, bibliographic citations and named public datasets or corpora are used, with no document-upload or private-file option.
- [ ] The exact protocol and schema are confirmed before scoring.
- [ ] Five runs and three model families are evidenced by actual identifiers, or any shortfall is disclosed.
- [ ] NA cells and scorer disagreement survive into the report.
- [ ] Every metric and plot can be regenerated from the archived inputs.
- [ ] Pathology interpretations include alternative or adaptive readings.
- [ ] Corpus matches include mismatches and a declared matching method.
- [ ] Speculation includes confidence, time horizon and falsifiers.
- [ ] Public issues contain no confidential material, private personal information or payment details.
- [ ] A separate private payment and delivery route is tested before the draft label is removed.
