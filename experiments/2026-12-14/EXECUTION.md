# Execution and integrity checklist

Status: draft. Before running each test:
- [ ] Review and approve the protocol, including outcome, eligible population, estimator, threshold, null, missingness and decision rule.
- [ ] Record approved protocol version, UTC/AEDT timestamps, git commit and operator in an append-only ledger.
- [ ] Pin original inputs by repository path/commit and SHA-256; record external source URL, version, access date and retrieval script. No silent substitutions.
- [ ] Create the experiment-specific MANIFEST.sha256 from actual bytes (not placeholders). Record runtime, dependency versions and seeds.
- [ ] Freeze executable analysis and any mapping/eligibility rules before opening held-out outcomes or scoring responses. Where historical outcomes are already known, describe the test as retrospective and do not claim prospective blinding.
- [ ] For BIO-006 keep key, source metadata and trial construction materials out of scorer-accessible paths; publish only commitments/hashes until all responses are sealed.
- [ ] Execute without adjusting thresholds. Store raw outputs, inclusion/exclusion counts, diagnostics and failed runs.
- [ ] Record deviations as dated append-only entries; analyses after deviations are supplementary unless separately preregistered.
- [ ] Publish REPORT.md, analysis source, input manifest, raw results and decision, including null or inconclusive outcomes.
- [ ] Propose validation register updates separately; never overwrite the original registrations.

Proposed structure per pilot: PREREG.md, inputs/ (or immutable references), MANIFEST.sha256, analysis.py, results/, REPORT.md, DEVIATIONS.md. Only draft protocols exist in this PR. Do not create empty result files that imply execution.

Default computational seeds: 20261214 for E07, 20261216 for E05, 20261218 for E06 (record actual generator and version). Where a sealed randomisation is used, keep the generated assignment and its salt inaccessible to scorers until reveal.

## Known dependencies
- E07: confirmed paths for JUNO v3, alignment audit and V-Dem. Verify dataset schema, eight-node completeness, stress convention, country concordance and contiguous years.
- E05: coverage and frozen roster exist, but the observation values still need retrieval. The old 20-episode estimate is not an achieved sample; five-year baseline and actual observations may reduce it.
- E06: BIO-005 analysis/report/hash ledger exist; the complete original process corpus was not visible in the inspected repository tree. Retrieve it from the research operator or independently compile new cited items. No invented observations, and do not distribute answer keys to scorers.

No merge or execution changes the standing of the existing BIO-005 failure, T-M4 result, T-M5 design or canonical metric definitions.
