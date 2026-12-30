# BIO-005 Stage 5: H1 report

Date: 13 December 2026 (Sydney). Prepared for Kari McKern. Analysis by script only, run on the sealed keys and the 12 sealed coder files. No movie or other media was made (Amendment 03).

## 1. What was tested

H1 from the pre-registration (PREREG.md, sealed in hashes.txt): coders who do not know CAMS, sorting 180 cited processes from cells, colonies and institutions into groups of their own choosing, recover a partition that agrees with the sealed CAMS key beyond chance and above a practical floor, choose about eight groups, and form groups that cross domains.

The three pre-registered H1 criteria, fixed in advance (section 6 of the pre-registration):

- Criterion A (primary): ARI between the consensus cut at 8 groups and the CAMS key has one-sided p < 0.05 and ARI >= 0.20.
- Criterion B: mixing >= 0.60.
- Criterion C: median coder K of 7 to 9 passes, 6 or 10 is partial, anything else fails.
- PASS needs A, B and C. PARTIAL means A passes but B or C does not. FAIL means A fails.

H2 was not tested (see the dated note in section 7).

## 2. Procedure, briefly

- Corpus: 180 items (60 per domain: cell, colony, institution), each cited, frozen and sealed at Stage 1.
- Keys: CAMS (8 functions), Parsons AGIL (4) and Miller living-systems subsystems (20), each from its own session, sealed before coding. The CAMS key in use has sha256 5659b761... as published in the wintermute ledger.
- Coders: 4 providers, 3 runs each (12 runs): OpenAI (gpt-6.2-medium), Google (neon), xAI (grok-fast) and Anthropic (opus-5.5-high). Every run was a fresh private chat given an identical clean prompt (UTF-8 checked on screen), and every reply was saved by exact paste into a capture form, never retyped. Runs that were set aside (garbled prompt, retyped replies, stale browser copy) are recorded as dated notes in hashes.txt and are not in this analysis.
- Analysis: scripts in analysis/ compute everything from the raw CSVs. The pre-registered script h1.py was run unmodified for the consensus statistics (Criteria A, B, C). A supplementary script (stage5_h1_runs.py) computes the per-run, per-provider and pairwise figures that were requested, plus the exploratory nesting measures.
- Random seed 20261213 for both scripts. Permutation nulls use 10,000 shuffles of the key labels (group sizes preserved), one-sided, p = (1 + number of null values at or above the observed) / (1 + 10,000). The smallest reportable p is therefore 0.0001.
- Ledger: the Stage 4 ledger was pushed to KaliBond/wintermute bio005_blind_test/hashes.txt in commit df069f187387020fa12bcf4e182d458f981ce710 before analysis. Analysis seals are appended locally and have not been pushed.

## 3. Results

### 3.1 Pre-registered consensus statistics (h1.py)

The consensus is the co-assignment matrix over all 12 runs, average linkage on 1 minus co-assignment, cut at 8 groups.

| Quantity | Value | Pre-registered threshold |
|---|---|---|
| Consensus ARI vs CAMS key (cut at 8) | 0.174 | >= 0.20 |
| Permutation null (10,000, seed 20261213) | mean -0.0001, SD about 0.010, 95th percentile 0.019 | p < 0.05 |
| One-sided p | 0.0001 | < 0.05 |
| Mixing (size-weighted normalised domain entropy of the 8 consensus groups) | 0.122 (the CAMS key itself scores 0.836) | >= 0.60 |
| Median coder K across the 12 runs | 19 (range 10 to 103) | 7 to 9 pass, 6 or 10 partial |
| Consensus eigengap K (reported alongside) | 6 | not a criterion |
| Mean pairwise ARI between runs | 0.348 | below 0.20 is weak consensus |

Consensus ARI against all three sealed keys, with the same permutation null, at the pre-registered cut of 8 and at 6 and 10 for context:

| Consensus cut | Key | ARI | Null mean | Null SD | Null 95th | p |
|---|---|---|---|---|---|---|
| 6 | CAMS | 0.144 | -0.000 | 0.010 | 0.018 | 0.0001 |
| 6 | AGIL | 0.036 | 0.000 | 0.010 | 0.018 | 0.0025 |
| 6 | Miller | 0.050 | -0.000 | 0.007 | 0.013 | 0.0001 |
| 8 | CAMS | 0.174 | -0.000 | 0.010 | 0.018 | 0.0001 |
| 8 | AGIL | 0.055 | 0.000 | 0.009 | 0.017 | 0.0001 |
| 8 | Miller | 0.072 | -0.000 | 0.008 | 0.014 | 0.0001 |
| 10 | CAMS | 0.204 | -0.000 | 0.009 | 0.016 | 0.0001 |
| 10 | AGIL | 0.063 | 0.000 | 0.008 | 0.014 | 0.0001 |
| 10 | Miller | 0.075 | 0.000 | 0.008 | 0.014 | 0.0001 |

### 3.2 Per run

Mixing is the same formula applied to each run's own groups (singleton groups count as zero entropy). Null mean and SD are for the CAMS permutation null; the AGIL and Miller nulls have mean 0.000 and SDs of 0.002 to 0.009 (full values in results/stage5_per_run.csv). "Crit C (run)" applies the K bands to that single run, for orientation only; the criterion itself is the median across runs.

| Run | K | Crit C (run) | Mixing | ARI CAMS | Null mean | Null SD | p | ARI AGIL | p  | ARI Miller | p   |
|---|---|---|---|---|---|---|---|---|---|---|---|
| C01 openai run1 | 65 | fail | 0.02 | 0.065 | 0.000 | 0.004 | 0.0001 | 0.028 | 0.0001 | 0.067 | 0.0001 |
| C01 openai run2 | 103 | fail | 0.02 | 0.045 | -0.000 | 0.004 | 0.0001 | 0.026 | 0.0001 | 0.063 | 0.0001 |
| C01 openai run3 | 81 | fail | 0.02 | 0.054 | -0.000 | 0.004 | 0.0001 | 0.026 | 0.0001 | 0.073 | 0.0001 |
| C02 google run1 | 10 | partial | 0.67 | 0.186 | -0.000 | 0.008 | 0.0001 | 0.043 | 0.0001 | 0.153 | 0.0001 |
| C02 google run2 | 13 | fail | 0.65 | 0.168 | -0.000 | 0.008 | 0.0001 | 0.019 | 0.0121 | 0.099 | 0.0001 |
| C02 google run3 | 12 | fail | 0.00 | 0.172 | 0.000 | 0.007 | 0.0001 | 0.076 | 0.0001 | 0.089 | 0.0001 |
| C03 xai run1 | 18 | fail | 0.00 | 0.173 | 0.000 | 0.008 | 0.0001 | 0.069 | 0.0001 | 0.065 | 0.0001 |
| C03 xai run2 | 18 | fail | 0.00 | 0.157 | 0.000 | 0.007 | 0.0001 | 0.084 | 0.0001 | 0.080 | 0.0001 |
| C03 xai run3 | 16 | fail | 0.00 | 0.204 | -0.000 | 0.009 | 0.0001 | 0.084 | 0.0001 | 0.066 | 0.0001 |
| C04 anthropic run1 | 21 | fail | 0.31 | 0.143 | -0.000 | 0.007 | 0.0001 | 0.065 | 0.0001 | 0.096 | 0.0001 |
| C04 anthropic run2 | 20 | fail | 0.21 | 0.185 | 0.000 | 0.007 | 0.0001 | 0.063 | 0.0001 | 0.122 | 0.0001 |
| C04 anthropic run3 | 25 | fail | 0.18 | 0.151 | -0.000 | 0.007 | 0.0001 | 0.072 | 0.0001 | 0.102 | 0.0001 |

### 3.3 Per provider

| Provider | K per run | Median K | Crit C | Mean mixing | Mean ARI CAMS | Mean ARI AGIL | Mean ARI Miller | Runs passing A (CAMS) | Within-provider pairwise ARI | Weak consensus (<0.20) |
|---|---|---|---|---|---|---|---|---|---|---|
| anthropic | 21, 20, 25 | 21 | fail | 0.23 | 0.160 | 0.066 | 0.107 | 0 of 3 | 0.668 | no |
| google | 10, 13, 12 | 12 | fail | 0.44 | 0.175 | 0.046 | 0.114 | 0 of 3 | 0.306 | no |
| openai | 65, 103, 81 | 81 | fail | 0.02 | 0.055 | 0.027 | 0.068 | 0 of 3 | 0.703 | no |
| xai | 18, 18, 16 | 18 | fail | 0.00 | 0.178 | 0.079 | 0.070 | 1 of 3 | 0.661 | no |

### 3.4 Agreement between runs

| Set | Mean pairwise ARI | Pairs below 0.20 | Weak consensus (mean < 0.20) |
|---|---|---|---|
| All 66 run pairs | 0.348 | 15 of 66 | no |
| Within provider (12 pairs) | 0.585 | 0 of 12 | no |
| Across providers (54 pairs) | 0.295 | 15 of 54 | no |

| Provider pairing | Mean ARI | Min | Max | Pairs |
|---|---|---|---|---|
| anthropic (within) | 0.668 | 0.581 | 0.749 | 3 |
| anthropic x google | 0.329 | 0.181 | 0.522 | 9 |
| anthropic x openai | 0.327 | 0.259 | 0.387 | 9 |
| anthropic x xai | 0.444 | 0.368 | 0.523 | 9 |
| google (within) | 0.306 | 0.213 | 0.442 | 3 |
| google x openai | 0.141 | 0.092 | 0.249 | 9 |
| google x xai | 0.280 | 0.142 | 0.526 | 9 |
| openai (within) | 0.703 | 0.668 | 0.742 | 3 |
| openai x xai | 0.251 | 0.183 | 0.310 | 9 |
| xai (within) | 0.661 | 0.584 | 0.754 | 3 |

Fifteen of the 66 pairs fall below 0.20, all of them across providers. The weakest pairing is OpenAI with Google (mean 0.141).

### 3.5 Where the consensus groups fall

Six of the 8 consensus groups sit entirely inside one domain. Only groups 3 and 8 mix domains at all, and they are mostly cell with some colony. The institution domain occupies just two consensus groups (7 and 52 items).

| Consensus group | Items | Cell | Colony | Institution | Domain entropy |
|---|---|---|---|---|---|
| 1 | 15 | 0.00 | 1.00 | 0.00 | -0.00 |
| 2 | 18 | 1.00 | 0.00 | 0.00 | -0.00 |
| 3 | 26 | 0.65 | 0.31 | 0.04 | 0.70 |
| 4 | 19 | 0.00 | 1.00 | 0.00 | -0.00 |
| 5 | 7 | 0.00 | 0.00 | 1.00 | -0.00 |
| 6 | 52 | 0.00 | 0.00 | 1.00 | -0.00 |
| 7 | 17 | 0.00 | 1.00 | 0.00 | -0.00 |
| 8 | 26 | 0.96 | 0.04 | 0.00 | 0.15 |

Per-node recovery (Hungarian match of consensus groups to CAMS functions; reported, not a criterion):

| CAMS function | F1 of matched consensus group |
|---|---|
| Lore | 0.45 |
| Flow | 0.49 |
| Craft | 0.56 |
| Stewards | 0.26 |
| Archive | 0.46 |
| Helm | 0.46 |
| Shield | 0.60 |
| Hands | 0.09 |

## 4. Verdict on each pre-registered criterion

- Criterion A (primary): MISSED. The consensus ARI of 0.174 is far above chance (p = 0.0001, null 95th percentile 0.019), but it is below the pre-registered practical floor of 0.20, so both halves of the criterion have to be read: the signal is real, and it is short of the floor. Per run, 1 of 12 runs reaches 0.20 with p < 0.05 (xAI run 3, 0.204). No provider mean reaches 0.20 (highest 0.178).
- Criterion B (mixing >= 0.60): MISSED. Consensus mixing is 0.122. Two runs clear 0.60 (Google runs 1 and 2, 0.67 and 0.65); nine runs score under 0.25, and four of those (all xAI runs plus Google run 3) score zero because every group sits inside one domain.
- Criterion C (median K): FAILED. The median is 19. Only one run (Google run 1, K = 10) falls in the partial band, and none in 7 to 9. Provider medians are 12 (Google), 18 (xAI), 21 (Anthropic) and 81 (OpenAI).
- Reliability (reported): mean pairwise ARI 0.348 overall, 0.585 within providers and 0.295 across providers. Nothing is flagged as weak consensus at the level of a mean. Individual pairs below 0.20: 15 of 66.
- H1 verdict under the decision rule: FAIL, because Criterion A failed.

Against the alternatives (descriptive; H1 has no pre-registered comparison criterion). The CAMS key is the best-fitting of the three sealed keys by ARI in the consensus (0.174 vs AGIL 0.055 and Miller 0.072) and in 9 of 12 individual runs. The three exceptions are the three OpenAI runs, whose 65 to 103 groups are split much finer than any key and where Miller edges CAMS (0.063 to 0.073 vs 0.045 to 0.065). ARI is not strictly like-for-like across keys with 4, 8 and 20 classes, so we read this as direction, not a margin.

A post hoc observation, not a change to the verdict: the consensus cut at 10 groups has ARI 0.204 against CAMS. The pre-registered cut is 8, and the verdict stands.

## 5. Exploratory: nesting (NOT pre-registered)

Because K ranges from 10 to 103, ARI penalises a coder who splits a function into several finer groups, even when each fine group sits wholly inside one function. To look at that directly we computed, for each coder group set against each key:

- Homogeneity: how purely each coder group falls inside a single key class (1 = every group lies inside one class). It is not chance-corrected and rises with K, so each value is shown next to its own permutation null (same 10,000 shuffles of the key) and as a z-score over that null. Purity (share of items in the majority class of their group) is shown the same way.
- This measure was chosen after the Stage 4 K spread was seen. It carries no pass or fail threshold and does not enter the verdict.

Per provider (means over 3 runs):

| Provider | Key | Homogeneity | Null mean | Excess | Mean z | Purity | Purity null |
|---|---|---|---|---|---|---|---|
| anthropic | CAMS | 0.544 | 0.230 | 0.315 | 16.30 | 0.628 | 0.361 |
| anthropic | AGIL | 0.399 | 0.159 | 0.240 | 10.13 | 0.667 | 0.491 |
| anthropic | Miller | 0.470 | 0.334 | 0.136 | 10.34 | 0.394 | 0.255 |
| google | CAMS | 0.417 | 0.121 | 0.296 | 18.03 | 0.535 | 0.317 |
| google | AGIL | 0.211 | 0.079 | 0.131 | 7.28 | 0.557 | 0.449 |
| google | Miller | 0.349 | 0.199 | 0.150 | 11.06 | 0.330 | 0.203 |
| openai | CAMS | 0.798 | 0.606 | 0.192 | 12.02 | 0.798 | 0.589 |
| openai | AGIL | 0.746 | 0.531 | 0.214 | 8.40 | 0.830 | 0.674 |
| openai | Miller | 0.768 | 0.683 | 0.085 | 9.92 | 0.657 | 0.522 |
| xai | CAMS | 0.470 | 0.185 | 0.285 | 15.32 | 0.587 | 0.343 |
| xai | AGIL | 0.387 | 0.123 | 0.264 | 12.07 | 0.661 | 0.473 |
| xai | Miller | 0.378 | 0.282 | 0.095 | 7.14 | 0.326 | 0.234 |

Consensus at 8 groups:

| Key (consensus cut at 8) | Homogeneity | Null mean | z | Purity | Purity null | p (homogeneity) |
|---|---|---|---|---|---|---|
| CAMS | 0.344 | 0.080 | 18.48 | 0.483 | 0.300 | 0.0001 |
| AGIL | 0.176 | 0.052 | 8.26 | 0.550 | 0.431 | 0.0001 |
| Miller | 0.256 | 0.141 | 9.21 | 0.272 | 0.183 | 0.0001 |

What it shows. Every run nests in every key well above its own null (z from 3.5 to 18.8), so coder groups are not arbitrary. Against the nulls, CAMS has the larger homogeneity z than AGIL and Miller in all 12 runs and in the consensus (18.5 vs 8.3 and 9.2). In excess over null, CAMS leads Miller for all four providers and leads AGIL for three of four (OpenAI is the exception: 0.192 vs 0.214). The OpenAI figures need care: at K of 65 to 103 on 180 items, high homogeneity is partly arithmetic, which is why the null-adjusted columns are the ones to read.

## 6. Where the pre-registration was silent: choices made

1. Criterion A is judged on the consensus cut at 8 (as section 5 of the pre-registration defines it). The per-run ARIs against each key are supplementary, so the "1 of 12 runs" count is descriptive, not a second test.
2. Mixing per run uses the same formula as the consensus mixing, applied to the run's own groups. Singleton groups have entropy 0.
3. Median K is taken over all 12 runs. Provider medians are descriptive.
4. Permutation p-values use (1 + count) / (1 + N), so 0.0001 is the floor, not an exact zero.
5. The weak-consensus flag (below 0.20) is applied to the overall mean, the within-provider and across-provider means, the provider means and, for information, to individual pairs.
6. AGIL and Miller are comparison partitions only. The pre-registration uses them as H2 competitors, and sets no H1 criterion on them.
7. The item_code to item_id map and items.csv come from the sealed Stage 1 researcher package (items.csv sha256 87685612...), copied to data/ unchanged.
8. The same seed was used for both scripts, but they draw different permutations, so the consensus null in the supplementary table differs from h1.py's in the third decimal. The conclusions are identical.

## 7. Dated note (13 Dec 2026): H2 not evaluable per Amendment 04 (Stage 3 dependency set too short).

Stage 3 returned 9 dependency rows (5 impaired, 4 no_effect, all cell), below the 60 impaired effects the pre-registration and Amendment 01 require. This is a shortfall in the search, not a result for or against H2. No H2 statistic was computed. A later, separately pre-registered dependency compilation remains possible and would be reported as a new test.

## 8. What this means for BIO-005, and the next test

The cup, honestly: what is half full and what is half empty.

What held up.
- The blind coders did not produce noise. Every run agrees with the CAMS key far beyond chance, and the CAMS key fits better than the AGIL and Miller keys in the consensus and in most runs.
- Coder groups nest inside CAMS functions much more purely than chance, and more purely (against their nulls) than inside AGIL or Miller classes. That is the kind of signal a real functional scheme would leave.
- Runs from the same provider agree with each other closely (mean 0.585), and across providers agreement is moderate (0.295), so there is a shared structure to explain.
- Shield, Craft, Flow, Archive, Helm and Lore are each recovered at F1 of 0.45 or better. Hands (0.09) and Stewards (0.26) are where the partition is least recovered, which tells us where to look.

What did not hold up.
- The strong form of H1 failed under the rules set in advance. ARI of 0.174 is under the 0.20 floor, mixing is 0.12 against a floor of 0.60, and the coders chose about 19 groups, not about eight.
- The mixing result is the sharpest miss. Six of eight consensus groups lie within a single domain, which is the first failure pattern named in section 7 of the pre-registration: the coders sorted mostly by what kind of thing it is, with the functional grouping sitting inside each domain. The claim that the eight functions cross scales is not supported by this design.

What it means. BIO-005 stays where Kari placed it, a general hypothesis with a research programme attached. This test does not support promoting it, and it does not sink it. The reading the numbers favour is that the eight functions describe a coarser layer of structure that blind coders reach only partly: they find finer job-classes within each domain that nest well inside the CAMS functions, but they do not, unprompted, merge those across cells, colonies and institutions. Whether that merge is the missing ingredient or simply the point where the eight stop being recoverable is the next question.

The next test (a proposal for Kari to decide, to be pre-registered before any coding). Three changes, each aimed at one miss:
1. Fixed-K and hierarchical coding: ask coders for exactly eight groups, and separately for a two-level grouping, so that K stops being a free variable and nesting becomes a primary, pre-registered statistic (homogeneity z over a permutation null, CAMS against AGIL and Miller), instead of an exploratory one.
2. Cross-domain pressure: rewrite the items in domain-neutral mechanism language, or present them as matched cross-domain sets, so that sorting by domain is not the easy route. Keep a domain-sort control.
3. Add human coders and a second, wider dependency compilation, so that H2 can be tested properly as its own pre-registered study.

## 9. Files

- Scripts: analysis/h1.py and analysis/common.py (pre-registered code, unmodified), analysis/validate.py, analysis/stage5_h1_runs.py, analysis/stage5_tables.py.
- Outputs: results/prereg_h1/ (h1_results.json, consensus_partitions.csv, coassignment.npy, linkage.npy, ari_null.npy), results/stage5_per_run.csv, stage5_per_provider.csv, stage5_pairwise_ari.csv, stage5_consensus_vs_keys.csv, stage5_summary.json, stage5_tables.md.
- Seals: appended to hashes.txt as new dated lines. They are local only and have not been pushed.
