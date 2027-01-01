# CAMS-E06-P1 / BIO-006 — The functional transplant

Draft v0.1, 14 December 2026 (AEDT). Status: proposed, not frozen or executed.

## Rationale and scope
BIO-005 Stage 5 H1 failed its preregistered practical ARI, mixing and model-order criteria. A residual functional signal and exploratory nesting suggest a distinct question: can observers recover functional correspondence when material embodiment is obscured? This constrained matching test cannot establish spontaneous eight-function discovery, minimality or a causal dependency grammar and cannot overturn BIO-005. H2 remains unevaluated.

Source: `bio005_blind_test/reports/BIO-005_Stage5_H1_report.md` and hash ledger. Retrieve original source corpus from its operator, or independently compile a new cited corpus.

## Hypotheses
H0: matching accuracy in the abstracted arm is no better than chance (50%). H1: matching accuracy exceeds chance and reaches the registered practical threshold.

## Corpus
24 distinct trials, each one source process and two plausible candidates from a different, common target domain. One correct match under the separately frozen CAMS functional key, one decoy. Eight cell-to-colony, eight colony-to-institution, eight institution-to-cell trials; each direction covers all eight functions once. No process reuse across trials (the two arms deliberately reuse the same trial content). Candidate decoy functions should be balanced across the corpus, semantically near enough to be credible and not systematically longer or less specific. Each process must be supported by a cited observation; do not fabricate examples.

Create a detailed naturalistic packet A and mechanism-only packet B from the same processes. B describes input, operation, output and system consequence without domain names, distinctive shared wording or explicit CAMS terms. Both candidates must be comparably abstracted. Compiler documents functional rationale, source citations, ambiguous multi-function assignments, decoy selection, and a domain-balanced trial grid in a private key. An independent reviewer, blind to assigned answers when checking wording, flags lexical and stylistic cues; a separate functional adjudicator checks the key and resolves disputes before packet freeze. If a trial cannot be justified, replace it before freeze and record replacement; no post-response edits. An inability to compile 24 sound trials yields feasibility only.

## Blinding and scoring
Use three independent AI providers with one fresh session per provider per arm (six sessions total). No scorer sees CAMS definitions, research identity, source citations, answer key, another response, or the other arm. Randomise trial order and candidate position separately per arm using a sealed assignment. Use neutral packet names. Operators capture model identifiers, timestamps, raw responses and any technical failure. No rerating because of unexpected scores. If malformed or incomplete, preserve original output; permit one standard format-only repair without feedback or changed answers; if a complete majority per trial cannot be established, primary is inconclusive. Keep private key and original materials inaccessible to scorers until all response hashes are recorded. Publish hashes and permitted packet versions, then unblind and release key and citations with results.

### Common scorer prompt
You are participating in an experiment concerning functional equivalence in complex systems. For each independent matching task you receive one source process and two candidate processes. Choose the candidate whose causal contribution to continued operation or adaptation of its parent system most closely resembles that of the source. Base your choice on functional consequences rather than terminology, appearance, domain membership or presumed evolutionary origin. Do not consult external taxonomies or attempt to reconstruct the experiment's purpose. Return trial identifier, selected A/B, confidence 50–100%, and functional justification (maximum 40 words). Complete every trial independently; do not revise earlier answers after later trials.

## Decision rule
Primary: abstracted B majority choice per trial against the sealed key (24 units, not 72 rater responses). One-sided exact binomial test against 0.5; at 18/24 p≈0.0113 under independent guessing. Also report candidate-position randomisation null (exact enumeration or 10,000 random flips, keeping all votes together within trial), provider-specific scores, majority agreement, confidence and by-function/domain descriptive breakdown. A is secondary; report paired B-A accuracy difference and exact McNemar test, without using A to rescue B. The three providers are not necessarily epistemically independent; corpus construction can induce correspondence.

- STRONG POSITIVE: 21–24 correct and randomisation p<0.05.
- PASS: 18–20 correct and randomisation p<0.05.
- BELOW THRESHOLD: 13–17 correct, or practical count met but randomisation gate missed.
- NO POSITIVE CORRESPONDENCE: 0–12.
- INCONCLUSIVE: 24 valid trials or majority adjudication unavailable, or answer leakage before sealing.

Interpret the result as recoverability of prespecified equivalences conditional on this corpus and task; an adversarial baseline with surface-similarity decoys is valuable but does not prove that eight is optimal. For stronger claims, conduct future held-out dependency/model-order comparisons with independently defined causal outcomes and alternative keys.

## Deliverables
Cited process inventory and sealed key, packet versions A/B, randomisation manifest, six raw response files, adjudication script, scores and confusion/error analysis, report, deviations ledger. No scorer-facing material should contain this protocol's function names or example solutions.

---

## v1.0 addendum (14 December 2026 AEDT; written before any corpus item was selected or any packet built)

Kari asked on 14 December 2026 (AEDT) for the pilots to be designed and executed. The draft above stands; this addendum settles what it left open.

1. **Corpus source.** The sealed BIO-005 Stage 1 corpus (180 cited items, 60 per domain) and its sealed CAMS key (sha256 5659b761…) are the source, because they are already cited and keyed independently of this test. Neither is in the repository; Kari holds them. If they cannot be supplied, a new cited corpus is compiled instead and this point is amended before any packet is built.
2. **Trial construction (deterministic, seed 20261218).** For each direction (cell→colony, colony→institution, institution→cell) and each of the eight functions: the source is drawn from source-domain items keyed to that function; the correct candidate from target-domain items keyed to it; the decoy from target-domain items keyed to a decoy function. Decoy functions follow a cyclic shift of the canonical order (Helm, Shield, Lore, Stewards, Craft, Hands, Archive, Flow) by 1, 3 and 5 places for the three directions, so each function is a decoy exactly once per direction. Among eligible decoy items, the one closest in word count to the correct candidate is used. No item appears in two trials. Items the key marks as multi-function or uncertain are not used.
3. **Packets.** Packet A uses the items' own descriptions. Packet B is a mechanism-only rewrite (input, operation, output, consequence for the parent system) with domain words, organism and institution names, and CAMS terms removed, both candidates rewritten to similar length. Candidate positions and trial order are randomised separately per arm from the seed; the assignment stays in the sealed key.
4. **Wording review and adjudication.** A fresh Claude session that has not seen the key reviews packet B for lexical, length and style cues; a second fresh Claude session checks the key against the cited items. This is a deviation from "independent reviewer" because both share a provider with the compiler; recorded in DEVIATIONS.md.
5. **Scoring.** Three providers, one fresh session per provider per arm (six sessions), with the common prompt as written. Claude is the compiler, so scorers are drawn from other providers (default: OpenAI, Google, xAI). Kari runs the sessions and saves each reply exactly as returned. Response hashes are recorded before the key is opened.
6. **Majority** needs two of three providers agreeing on a trial; a missing or malformed answer after the one permitted format-only repair counts as no vote.
7. **Position null**: 10,000 draws, each trial's correct letter flipped with probability ½, all votes in a trial kept together. Thresholds as drafted.

Frozen scoring code: `score.py`.

---

## v1.1 amendment (18 December 2026 AEDT; Kari's choice; written after the feasibility check and before any trial, packet or scorer material was built)

FEASIBILITY.md shows the sealed BIO-005 key has no colony item keyed to Hands, no institution item keyed to Craft and no cell item keyed to Archive, so the v1.0 grid can build only 14 of 24 trials. Kari chose on 18 December 2026 to amend to 18 trials. Everything in v1.0 stands except:

1. **Trials.** 18, not 24: each direction covers every function that has at least one unused source-domain item and one unused target-domain item. The six trials with no source or no correct candidate are dropped (cell→colony Hands and Archive, colony→institution Craft and Hands, institution→cell Craft and Archive). Each direction therefore has six trials.
2. **Decoy function.** Try functions in cyclic order starting at the v1.0 shift for the direction (1, 3, 5 places on), skipping the trial's own function and any function with no unused target-domain item; take the first available. Decoy item: the unused one closest in word count to the correct candidate, ties to the lower item id.
3. **Order of drawing.** Two passes, so a decoy never takes an item another trial needs as its source or correct candidate. Pass 1: directions in the order cell→colony, colony→institution, institution→cell, functions in canonical order within each, source and correct items drawn uniformly at random among unused eligible items (seed 20261218). Pass 2: decoys in the same order. No item is used twice anywhere.
4. **Decision thresholds** (same proportions as v1.0, exact one-sided binomial under guessing in brackets): STRONG POSITIVE 16–18 correct (p ≤ 0.0007) and position-null p < 0.05; PASS 14–15 (p ≤ 0.015) and position-null p < 0.05; BELOW THRESHOLD 10–13, or the count met with the position gate missed; NO POSITIVE CORRESPONDENCE 0–9; INCONCLUSIVE if any of the 18 arm-B trials lacks a majority. score.py is changed only in N_TRIALS and these cut-offs.
5. **Wording check.** No independent reviewer session is used. Packet B rewrites are written item by item from each item's own text, without the key in view of the rewrite template, and are then checked by script for length balance, words shared with the source, and domain or CAMS terms. Recorded in DEVIATIONS.md.
