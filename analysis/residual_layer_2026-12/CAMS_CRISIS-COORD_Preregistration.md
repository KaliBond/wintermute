# Crisis Coordination (CC-1) — Pre-Registration Protocol v1.0

**Date:** 2026-12-30 (Sydney), frozen before any pooled outcome computation.
**Status:** Pre-registered. Deviations must be logged in the final report with dates.
**Dependencies:** CAMS v1.0-Final canonical operators; AB-002 frozen protocol and script `run_ab002.py` (KaliBond/wintermute, `analysis/ab002_functional_reconstruction_2026-12/`, commit `3cde02029b5b`); Lab Note 2026-12-30 Residual Layer, Addenda A1–A4.

## 0. Purpose and epistemic position

AB-002 found reconstruction skill tending to be higher in crisis years without reaching significance in either panel separately (ten societies: 6/10 vs M1, p = 0.47; eighteen: 14/17 vs M1, p = 0.375, 13/17 vs M5, p = 0.093). This test pools the unique societies of both panels to settle whether **named relational information (functional identity) contributes more to reconstruction in crisis years than in calm years**. Claimed if the gates pass: crises are years in which the named architecture carries extra information. Explicitly NOT claimed: that coordination causes recovery, that crises are predictable, or that the effect survives outside the Claude m5n scoring family. A negative result is terminal and reported in full.

## 1. Hypothesis ladder (registered)

| ID | Statement | Decision rule |
|---|---|---|
| H1 (primary) | Architecture skill, 1 − MSE_M3/MSE_M5, is higher in crisis years than calm years, society as unit | One-sided sign-flip p ≤ 0.05 AND within-society label-permutation p ≤ 0.05 |
| H2 (secondary) | Integration skill, 1 − MSE_M3/MSE_M1, is higher in crisis years than calm years | Same two nulls; interpreted only with the mechanical-coupling caveat (§3) |

Ladder rule: H1 is the claim-bearing rung. H2 is reported regardless but, if it passes without H1, is read as biography failure under large moves (mechanical), not as coordination evidence.

## 2. Data

27 unique societies (the bound ten plus the eighteen December societies, Türkiye counted once), 1976–2026, from `cleaned_datasets/*_ENS_1800_2026_claude_m5n.csv` (Iran: `_r2`) at commit `3cde02029b5b`, retrieved 2026-12-30. Node value V = C + K − S + 0.5A recomputed from raw components. Crisis year: eight-function mean ΔV ≤ −1.0, the AB-002 frozen definition (`CRISIS_DROP`). Eligibility gate: a society enters with ≥ 3 crisis years and ≥ 10 calm years in 1977–2026; eligible societies are enumerated in the report before outcomes.

## 3. Registered algorithm

Models M1, M3, M5 exactly as frozen in `run_ab002.py` (`own_features`, `others_delta`, ridge with `ALPHAS`, LOSO folds, inner grouped CV, 50 M5 permutations, `MASTER_SEED = 20261229`). Training is LOSO over all 27 societies. Per society and year-class, skill = 1 − MSE_model/MSE_comparator over that society's cells in that class (8 paladins × class years). Statistic: mean over eligible societies of (skill_crisis − skill_calm).

**Null 1 — sign-flip (AB-002 convention):** exact enumeration of 2^n sign patterns over per-society differences (Monte-Carlo 100,000 draws if n > 20), one-sided.

**Null 2 — label permutation (selection control, the sharper null):** crisis labels permuted within each society across its 50 years, preserving that society's crisis count; 1,000 permutations, `default_rng(20261230)`; predictions unchanged (they do not depend on labels); one-sided p on the pooled statistic. This null directly addresses the registered mechanical concern: crisis years have large moves, so any skill measure that benefits from large informative inputs is inflated under label selection; only an effect beyond that survives Null 2.

**Mechanical-coupling caveat (registered):** H2's comparator M1 (biography) deteriorates mechanically when moves are large; an H2 pass is therefore evidence about reconstructability, not coordination, unless H1 also passes. H1's comparator M5 uses the same seven changes with permuted slots, so both sides receive the large inputs; H1 isolates the contribution of functional identity.

## 4. Tertiary (exploratory, no gate)

Per-paladin H1 contrasts and the Shield-specific contrast from AB-002 §9, reported with Holm correction across the eight functions; no per-function claim without surviving Holm.

## 5. Outcome interpretation table

| H1 | H2 | Reading |
|---|---|---|
| Pass both nulls | any | Named relational information rises in crises: coordination under shock is real in the scored record. Write into *The Missing Paladin* §9 as confirmed. |
| Fail Null 2 only | any | Label-selection artefact; report as unresolved, not as an effect. |
| Fail both | Pass | Biography failure under large moves (mechanical); no coordination claim. |
| Fail both | Fail | The crisis-coordination hint is dead across 27 societies; report plainly, close the question. |

## 6. Reproducibility

Script `crisis_coord_2026-12-30.py` builds the 27-society panel from the pinned commit, reruns the frozen models and computes both nulls end to end; expected per-society crisis counts and eligibility printed before outcomes. Blind-key statement: no keys exist for these data. Correction log: none at freeze.
