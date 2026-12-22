# CAMS packet — Table of Contents, 22 December 2026

Every entry links to material in this repository (`KaliBond/wintermute`). This packet accompanies the cover letter in `COVER_LETTER.md`.

## Front matter

1. Cover letter — `packet/2026-12-22-CAMS-packet/COVER_LETTER.md` (this packet)
2. Abstract of the framework — `CITATION.cff` (canonical abstract), `README.md`
3. How to read this packet: theory → protocols → data → code → results. Protocols precede results so a referee can score a society before seeing what the scoring found.

## Part I — Theoretical framing

4. The Symbon Hypothesis as a Lakatosian research programme — `CAMS_Foundational_Conversations_Full_Text.md`; the Symbon framing and rules of comparison in `interpretations/README.md`
   - 4.1 The hard core: societies as evolved, collective meta-organisms
   - 4.2 The protective belt: where CAMS sits
   - 4.3 What would refute the programme
5. From hypothesis to instrument: why a scoring model, and why eight nodes
   - 5.1 The eight functional nodes: Helm, Shield, Lore, Archive, Stewards, Craft, Hands, Flow — `canonical-definitions.html`
   - 5.2 The four metrics: Coherence, Capacity, Stress, Abstraction
   - 5.3 Design rationale and rejected alternatives — `appendix-eight-node-optimum.md`; `what-is-cams.html`, `why-cams.html`, `cams-general-theory.html`

## Part II — Scoring protocols

6. Evidence standards and the NA rule — `CAMS_SCORING_PROTOCOL_V2_1.md`
7. CAMS RAW SCORER v1.2-OPT: verbatim scoring prompt — `CAMS_RAW_SCORER_V1_2_OPT.md`
8. Ensemble and blind protocols
   - 8.1 Ensemble validation — `ENSEMBLE_VALIDATION/`, `ensemble-validation.html`
   - 8.2 Blind analysis protocol — `blind-protocol-v111.html`, `cams-blind-test-assessment.html`, `blind-test/`
   - 8.3 JUNO regime classifier and blind-test instruments — `juno/`, `JUNO_PROJECT_INSTRUCTIONS.md`, `JUNO_QUICK_REF.md`
   - 8.4 Proposed inter-metasystem replication criteria — `research/CAMS-GEO-001/PROTOCOL.md`
9. Node-level definitions and scoring sheets — `functional_taxonomy.html`, `CAMS_Paper2_Functional_Taxonomy.pdf`
10. Aggregation, seam checks and envelope statistics — `camnations-family/camnationsm5n_claude_2026-12/` (aggregate.py, seam_check.py per run)

## Part III — Datasets

11. Dataset catalogue — `datasets.json` (182 files, 176,321 records), `DATASETS_INDEX.md`, `cleaned_datasets/`, `data/ENVELOPE_STATUS.md`
    - 11.1 Coverage matrix: 128 societies/groups — `cams_index.json`
    - 11.2 Claude m5n five-pass national series, 1800–2026: Australia, New Zealand, Austria, Germany; Iran run 2 — `camnations-family/camnationsm5n_claude_2026-12/`
    - 11.3 UAE quarterly run 2010Q1–2026Q4 — `camnations-family/camnationsm5n_claude_2026-12/uae_2010Q1_2026Q4/`
    - 11.4 Blinded and relabelled datasets — `blinded/`, `experiments/2026-12-22/CAMS-EGH/`
12. Source register and provenance — per-run READMEs in `camnations-family/`; `cams-zeitgeist-workbench/` (126 dataset versions, 46 societies/groups, 33 envelope sources)
13. Synthetic eight-node validation suites — `morphology_test/`, `experiments/`

## Part IV — Results

14. Headline findings — `results.html`, `status_report.html`, `validation_report.md`
15. Working paper: *A Grammar of Collective Existence* (CAMS-EGH/GCE, 22 Dec 2026) — `experiments/2026-12-22/CAMS-EGH/followup/PAPER.md`, `README.md`, `AGGREGATE_RESULTS.csv`, `SHA256SUMS.txt`. Includes negative and inconclusive results retained on record.
16. Inter-metasystem stress transmission pilot (CAMS-GEO-001) — `research/CAMS-GEO-001/README.md`, `METHODS.md`
17. USA elite modularity, 1800–2026 — `usa-elite-modularity.html`
18. Cross-society comparisons and longitudinal trajectories — `cams-compare/`, `nations-lens.html`, `great-power-attractors.html`
19. Falsification attempts and the validation register — `validation-register.html`, `validation.html`, `Epiphenomenon_Trove_Falsification_Results_v5.pdf`

## Part V — Code and reproducibility

20. Codebase overview — `CLAUDE.md`, `REPRODUCIBILITY.md`, `requirements.txt`
21. Scoring and analysis engines — `cams_engine.py`, `cams_scoring_engine.py`, `cams_framework_v2_4.py`, `stress_dynamics_engine.py`, `robson_gauge_v10.py`, `juno_backcalc.py`
22. Ingestion, aggregation and site-build scripts — `scripts/`, `ingest_dec2026_societies.py`, `build_datasets_json.py`, `add_envelope_notes.py`, `build_site_index.py`
23. Tests and dataset verification — `tests/`, `test_cleaned_datasets.py`, `verify_all_datasets.py`, `check_envelopes.py`

## Back matter

24. Glossary of canonical CAMS terms — `canonical/`
25. Change log and protocol versioning — `docs/VERSION_HISTORY.md`
26. Citation and archival records — `CITATION.cff`, `.zenodo.json` (concept DOI 10.5281/zenodo.22029112)
27. Declaration of AI assistance — see `COVER_LETTER.md`
28. References — per-document reference sections; `papers/`
