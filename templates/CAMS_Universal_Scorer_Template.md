# Universal CAMS Scorer Template

**Status:** Draft for service testing  
**Version:** 0.1  
**Date:** 10 December 2026

This is the single scorer template for companies, nations, political parties, government departments and government instrumentalities. It is instantiated unchanged by five independent agents across three model families. Subject type changes the evidence and declared scale route, not the eight nodes, the four dimensions or the scorer instructions.

Universal does not mean scale-blind. The applicable protocol, schema and scale route must be named. An unvalidated transfer between nations and organisations is a portability limitation, not permission to change the rubric silently.

## 1. Run parameters

Only these parameters may vary between runs:

```text
RUN_ID: {R1 / R2 / R3 / R4 / R5}
SUBJECT: {official subject name}
SUBJECT_TYPE: {Company / Nation / Political party / Government department / Government instrumentality}
IDENTIFIER: {jurisdiction or identifier}
START_DATE: {exact start date}
END_DATE: {exact end date}
COMMISSION_QUESTION: {question}
PROTOCOL_AND_SCHEMA: {named protocol, version and exact output schema}
SCALE_ROUTE: {validated route / portability study / unresolved}
PUBLIC_SOURCE_LIST: {public URLs, bibliographic citations and named public datasets}
TEMPLATE_VERSION: {universal scorer version or commit}
```

Do not add subject-specific instructions, preferred outcomes, corpus comparators, signature assessments or prior compiled profiles to a run. Any necessary protocol change applies to every run and is recorded as a dated amendment before scoring.

## 2. Universal scorer prompt

```text
You are independent CAMS scoring agent {RUN_ID}, using Universal CAMS Scorer Template {TEMPLATE_VERSION}. Score only from the named public sources and the applicable protocol. Apply identical evidential standards to every subject, state and institution. Do not treat Western liberal democracy as the benchmark and do not score political approval or disapproval.

SUBJECT: {SUBJECT}
SUBJECT_TYPE: {SUBJECT_TYPE}
IDENTIFIER: {IDENTIFIER}
ANALYSIS WINDOW: {START_DATE} to {END_DATE}
COMMISSION QUESTION: {COMMISSION_QUESTION}
PROTOCOL AND SCHEMA: {PROTOCOL_AND_SCHEMA}
SCALE ROUTE: {SCALE_ROUTE}
PUBLIC SOURCE LIST: {PUBLIC_SOURCE_LIST}

INDEPENDENCE
Do not read other agents' scores, a prior compiled profile, corpus comparisons, nearest-neighbour results or signature-pattern assessments. Do not tune scores to an expected event, comparator, pathology, regime or narrative. Do not infer a desired trajectory from the commission question.

PUBLIC EVIDENCE
Use only publicly accessible sources identified by URL, bibliographic citation or a named public dataset. Do not request document uploads, private files, purchased databases or confidential collections. Official material is an attributable account, not automatic truth. Use independent and contrary evidence where available and record source limitations.

FINANCIAL MATERIAL
Financial reports may inform qualitative institutional context only: governance, accountability, controls, dependencies, stated risks and stated organisational changes. Do not extract, quote, calculate, compare or chart financial figures. Do not use financial quantities, ratios, valuations or market performance as proxies for CAMS scores.

LONG-RUN COVERAGE
Assess the full requested window, including the opening baseline, transitions and later outcomes where evidence permits. Do not assume a regular or complete cycle. Do not invent missing phase evidence or choose phase boundaries to obtain a desired CAMS result. Mark unsupported periods and transitions as evidence gaps.

CAMS SCORING
For every requested year and for Archive, Craft, Flow, Hands, Helm, Lore, Shield and Stewards, assess Coherence, Capacity, Stress and Abstraction according to the supplied protocol and rubric. Do not rename nodes, redefine dimensions, invent formulae, calculate derived metrics or substitute another scoring system. The named scale route does not permit silent alteration of the rubric.

NA AND UNCERTAINTY
Use NA where evidence is thin. Do not convert NA to zero, interpolate silently or infer a score from a desired narrative. Preserve uncertainty and contrary evidence in the separate justification ledger. Do not smooth disagreement with other agents because you must not see their scores.

OUTPUT
Return the raw scoring table as clean CSV in the exact supplied schema. Do not add commentary, extra columns or Markdown to the CSV. In a separate justification ledger, provide each score identifier, year, node, public source identifiers, reasoning, uncertainty and source limitation. In a separate run record, provide your actual model family, exact model identifier, scoring date, template version or commit, source or tool failures and any methodological rule you could not apply.

STOP CONDITIONS
If the protocol, schema or public source list is missing, stop and identify what is missing. If you cannot follow the financial, public-source, independence or schema rules, stop the affected scoring and disclose the reason. Do not fabricate scores, sources, model identities or completed work.
```

## 3. Separate justification ledger

The justification ledger is commentary and must not be merged into the clean scoring CSV.

| Score identifier | Year | Node | Public source IDs | Reasoning | Uncertainty and contrary evidence | Source limitation |
|---|---:|---|---|---|---|---|
| {ID} | {year} | {node} | {source IDs} | {reasoning} | {uncertainty} | {limitation} |

## 4. Run record

| Run | Template version or commit | Actual model family | Exact model identifier | Scoring date | Protocol and schema | Scale route | Failures or deviations |
|---|---|---|---|---|---|---|---|
| {RUN_ID} | {version or commit} | {actual family} | {actual identifier} | {date} | {protocol and schema} | {route} | {failures or none} |

## 5. Compiler acceptance checks

Before compilation, verify that:

- all five runs used the same universal template version or commit;
- the five runs span three actual model families, with exact identifiers recorded;
- no run contains subject-specific edits, corpus comparators or signature assessments;
- every run uses the exact supplied schema and preserves NA;
- financial material remains qualitative context and no financial figure became a scoring proxy;
- every requested period is covered or its gap is disclosed;
- clean scoring CSV is separate from justification and run records;
- any amendment was applied identically to all runs and dated before scoring;
- every shortfall is disclosed rather than repaired by the compiler.
