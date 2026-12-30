# Review: "The Organismal Reading of Society" (σ = A·C·(K − S))

**Model and implementation audit.** 12 December 2026.

> **Rerun, 30 December 2026.** The figures below are the originals of 12 December and are unchanged. The corpus has since grown to 70 societies, and half of the original society-years have been rescored. The findings about σ hold. None of the negative-alignment episodes in §5 that have been rescored survives; Ukraine and Poland have not been rescored. See [the rerun note](#rerun-note-30-december-2026).

**What was examined.** Two uploaded packages:

- `CAMS_organismal_formulation.zip`: the formulation note, `synthetic_generator.py`, the results JSON, and the two trajectory arrays.
- `Kimi_Agent_sci-paper技能.zip`: the paper PDF and its source (`main.tex`, `verify_and_figures.py`, five figures).

**How.** I reran both scripts, then wrote extra tests for what they don't check (`audit_synthetic.py`). I also computed σ on the repo's own ensemble corpus (`audit_realdata.py`). That corpus is every `cleaned_datasets/*_ENS_*.csv` file with the eight canonical nodes and positive stress, deduplicated: 32 societies, 4,290 society-years, 34,320 node-years, 460–2026. Matching `_ENV_` files give scorer SDs for 32,688 of those node-years.

---

## Bottom line

1. **The package reproduces exactly, but reproducing it doesn't validate it.** Every number in the paper comes back on a rerun. Two problems survive the rerun:
   - Both experimental claims in Sec. 4.3 come from coding errors.
   - The "central analytic point" (Eq. 7) is an identity that holds for any numbers at all.
2. **σ is not new to CAMS.** It is 100 × the ESCH activation in `cams_framework_v2_4.py:130`, whose σ_min thresholds were calibrated on 2,377 society-years (`SIGMA_CALIBRATION.md`). The paper calls it "the new object" (main.tex:78) and doesn't cite this.
3. **On real data, σ behaves mostly like the margin K − S with an extra weight.**
   - Its sign equals sign(K − S) in 100% of node-years.
   - Its node ranking is less stable from year to year than V's.
   - Its sign falls within scorer disagreement for 19% of node-years.
   - It moves the weakest-node alarm from Hands up to Helm and Lore.
4. **One thing is worth keeping.** Read the right way round, Eq. 7 points to a cross-node statistic: how well cognitive integration lines up with surplus. This statistic is nearly independent of V_mean (ρ = 0.02). It is organism-level, which σ itself is not. It is a candidate for pre-registration, not yet a finding.

---

## 1. What reproduces

| Item | Rerun | Matches paper |
|---|---|---|
| Results JSON, `parent_sigma.npy`, `child_sigma.npy` | byte-identical | yes |
| Residual identity, max deviation | 6.906 × 10⁻¹⁴ | yes |
| Regime occupancy (0.091 / 0.409 / 0.244 / 0.256) | identical | yes |
| Soft-min vs mean correlation | 0.2610 | yes (but see 2.1) |
| Gating demo, post-t = 40 delta | −11.777 | yes (but see 2.2) |
| SHA-256 of the four data and code files | match | yes |
| SHA-256 of `formulation_and_commentary.md` | `…95ea`**`bc`**`bd43…` | **no**: the paper prints `…95ea`**`cb`**`bd43…` (characters 41–42 swapped) |

---

## 2. Implementation errors that change the paper's claims

![Synthetic audit](figA_synthetic_audit.png)

### 2.1 The soft-min vs mean comparison uses two different systems

`verify_and_figures.py:133` reseeds the global generator to 7 before the soft-min run. It then correlates that run against the seed-42 mean-map run. The two runs are different child systems. The figure 5 caption says "same seed and dynamics", which is not what the code does.

- Two unrelated mean-map runs (seeds 42 and 7) correlate at **0.299**. The paper's 0.261 is in that range.
- Run on the same system, soft-min and mean correlate at **0.987** (mean absolute difference 6.18).
- The soft-min parent sits below the mean parent at every step. This is guaranteed by construction: A·C > 0, and a soft-min margin can never exceed the mean margin.

So the maps don't "diverge" (main.tex:227). Soft-min is a steady downward offset of the mean map.

### 2.2 The gating demo measures a node that was never stressed

The demo at `verify_and_figures.py:139–145` has three faults:

- `stress_child=3` selects child system 3, which is parent node index 3. The code then adds +1.0 per step to **all eight** of its sub-nodes. Every sub-node hits S = 10 by step 6. The paper describes this as stressing "one child".
- The stress starts at t = 0. The text and figure say t = 40.
- The delta is read at parent node index **2**, which is never stressed.

Rerunning the demo with no stress at all gives the same **−11.777**, to every decimal. The number is just the fixed soft-min offset from 2.1, not gating.

**Corrected test** (`audit_synthetic.py` T5). I stressed one sub-node of system 2 from t = 40, and compared each run against an unstressed twin with the same seed. Results are the mean ± SD over 40 seeds, for t = 80–120:

| Stress per step | Mean-map response | Soft-min response | Ratio |
|---|---|---|---|
| +0.05 | −11.4 ± 2.4 | −14.6 ± 3.7 | 1.28 |
| +0.10 | −21.3 ± 4.8 | −33.7 ± 8.9 | 1.59 |

Weakest-child gating does exist. At τ = 1.5 it is modest: soft-min amplifies the parent's response by roughly 30–60%, and more as stress grows. It is not "a single stressed child gates its parent".

### 2.3 Minor implementation points

- Output paths are hard-coded: `/workspace/artifacts` (generator line 34, created when the script loads) and `/tmp/cams_org/...` (verify script). Neither script runs elsewhere without editing.
- `DEPTH = 2` is never used. The generator has exactly one level of children. Nothing is tested about how the residual compounds across levels, so renormalisation-style claims are untested.
- `weighted_dominant` is defined but missing from `REALISATION`, so selecting it raises a KeyError.
- `sign_stability` takes a "mode" with `np.sign(sum)`. On a tie this gives 0, which then counts as a mismatch.
- `vital` is computed and then thrown away. The near-zero test (|σ| < 2) uses a threshold with no stated basis.

---

## 3. Model-level issues

### 3.1 Eq. 7 is an identity, not a result

The claim is mean(ACM) − ĀC̄M̄ = Cov(A,C)·M̄ + Cov(AC, M). This is the definition of covariance applied twice. I applied it to 10,000 sets of uniform random numbers in [−50, 50], with no dynamics. It holds to a relative error of 5 × 10⁻¹³.

"Verified to 6.9 × 10⁻¹⁴" therefore tests floating-point arithmetic, not the model. The paper does treat equivariance (Prop. 1) this way, as a regression test. Eq. 7 deserves the same treatment.

The paper's grouping also hides what drives the residual. The symmetric decomposition is:

mean(ACM) = ĀC̄M̄ + Ā·Cov(C,M) + C̄·Cov(A,M) + M̄·Cov(A,C) + κ₃

In the seed-42 run, C̄·Cov(A,M) accounts for 56% of the residual's variance and Ā·Cov(C,M) for 28%. Yet nothing in the generator couples A or C to the margin. The only coupling is A↔C. So those covariances are finite-sample noise from eight sub-nodes, kept in place by slow mean reversion (α = 0.08).

The algebra is correct. But in this instrument the "covariance structure" it exposes is mostly sampling noise.

### 3.2 "Approximate scale covariance" comes from the generator, not from σ

The pooled correlation of 0.9998 is inflated by two things: the drift shared by all nodes, and the spread between parent nodes.

- Within single time steps, the correlation falls as low as 0.944.
- In 60% of step-to-step changes, the residual moves by more than 10% of the change in σ.

So for the *story*, meaning the changes over time, the coarse-graining error matters.

**Heterogeneity sweep** (T7). Here A is correlated with the margin inside each child:

| ρ(A, margin) within child | Mean residual | \|residual\| / mean \|σ\| | Parent sign ≠ children's mean sign |
|---|---|---|---|
| −0.8 | +8.6 | 24% | 17.6% |
| 0.0 | +0.1 | 11% | 6.7% |
| +0.8 | −8.6 | 21% | 9.0% |

The paper's 1.5% error reflects near-homogeneous children with independent primitives. The direction of the error also matters. When integration is concentrated in children that are running a deficit (ρ < 0, i.e. brilliant-but-fragile), the mean-map parent overstates health. That is exactly the case CAMS most needs to catch.

### 3.3 The sign pattern is just the sign of K − S

A and C are clipped to ≥ 1, and in every ENS file they are ≥ 1. So sign(σ) = sign(K − S) identically. I confirmed this in 100% of synthetic node-steps and all 34,320 real node-years. The "ternary sign pattern" put forward as a slow observable carries no information from A or C.

The 0.95 stability figure has no null. Against simple baselines:

| Series | Windowed sign match |
|---|---|
| Shipped run | 0.950 |
| Same generator, no stress drift | 0.963 |
| Plain Gaussian random walk, no CAMS structure | 0.868 |
| Shipped σ, time-shuffled | 0.632 |

Persistence like this is what any slowly moving series shows.

### 3.4 σ is node-local, so σ(t) has no organism-level content

Equivariance is exact because nothing in σ couples the nodes. σ(t) is eight separate gauges. The organismal reading rests on the word "trajectory" and on a "bond structure" that σ never touches. Section 5 offers a cross-node quantity that does fill this gap.

### 3.5 Smaller conceptual points

- **Memory modes** (main.tex:156). The text says a margin-only map "discards the memory functions" because it drops A and C. But Lore and Archive are rows (nodes), and A and C are columns (primitives). Dropping a column removes no function. Separately, under the mean map, every child's internal Lore/Archive distinction *is* averaged away inside each parent node.
- **"Spectral features of σ"** (main.tex:144). σ is a vector, so it has no spectrum without a matrix.
- **Table 3's "Predicted" column** ("high", "non-zero, small", "slow observable") contains no claim any result could contradict.
- **Paladin.** σ = Ψ·F is the product of the two Paladin-nulled composites (main.tex:43). The paper flags the risk but never tests whether σ can be separated from V.

### 3.6 The formula breaks under the other scale conventions

σ assumes positive stress and positive C and A. The repo still holds files in the other conventions:

- `USA_cleaned.csv` and `Saudi_Arabia_cleaned.csv` use negative stress (Convention A). There, σ > 0 for **100%** of rows, so every node reads "vital" or "nascent".
- `WorldCom_cleaned.csv` has C down to −5. Two node-years with C < 0 and K < S come out with *positive* σ: failure scored as activation.

Any implementation needs a guard: assert S ≥ 0 and A, C > 0.

### 3.7 Provenance and scale

The same object is already in the repo:

- ESCH activation, `σ_ESCH = (A·C/100)·(K − S)`, in `cams_framework_v2_4.py`, with LNF / Phantom / Stable thresholds of −0.85 / −0.70 / −0.30.
- `psi = phi·omega` in `cams-instrument.html`, and `calcSigma` in `cams-explorer.html`, `cams-morphospace-atlas.html` and `test/telescope_2.html`.

Two scales are now in circulation. Applied to the paper's σ, the −0.85 gate would fire on almost any deficit.

The two versions also handle K = S differently: the paper gives σ = 0, while ESCH substitutes a +0.1 floor, which is positive. This matters in practice. 6% of corpus node-years sit exactly at K = S, rising to 30% for Argentina and Poland. Most "0" states in the ternary pattern are therefore ties in the scoring, not a state of the society.

---

## 4. σ on the real corpus

![Real corpus](figB_real_corpus.png)

| Check | Result |
|---|---|
| sign(σ) = sign(K − S) | 100% |
| Spearman σ vs K − S / vs V | 0.975 / 0.937 |
| R² of σ on K − S alone / V alone / K − S, V and their product | 0.68 / 0.68 / 0.94 |
| Same weakest node: σ_min vs argmin(K − S) / vs V_min | 69% / 56% |
| Year-to-year node-rank stability (Kendall τ): V / K − S / σ | **0.77 / 0.73 / 0.69** |
| Year-to-year sign persistence: σ / year-shuffle null / sign(V − society median) | 0.881 / 0.610 / 0.894 |
| Node-years whose sign is unresolved at 95% (scorer SE, n = 5) | 19.3% |
| Society-years with every node's sign resolved | 42.7% |
| Society-years where the weakest-σ node's own sign is unresolved | 18.5% |
| Median relative SE of σ (K ≠ S) | 20% (19% of node-years above 50%) |
| Correlation across nodes within a society-year of C, K, A, −S | 0.41–0.79; first component = 68% of variance |
| Four-regime occupancy (median A·C split) | vital 42%, decoupled 38%, nascent 11%, brilliant-but-fragile 8% |

What the table shows:

- **σ is not a better slow observable than V.** Its node ordering is the least stable of the three. Its sign persistence is no higher than a V-based sign.
- **The four regimes mostly collapse to two.** Within a society-year the primitives share one strong common factor. That factor could be rater halo or genuine functional coupling, and these data can't tell which. Either way, high A·C usually comes with a positive margin, so 80% of node-years sit on the diagonal (vital or decoupled). This common factor is also the likely reason composites keep dissolving into V.

### 4.1 A·C builds in a hierarchy

σ multiplies each deficit by A·C, and A·C runs systematically higher at the top of the functional order. Mean A·C of nodes in deficit is 24.1 at Lore and 21.5 at Helm, against 13.8 at Hands. So the same K − S deficit counts **1.56×** as much at Helm as at Hands.

The effect on which node gets flagged (panel a):

| Node | Named weakest by σ_min | Named weakest by V_min |
|---|---|---|
| Hands | 29% | 41% |
| Helm | 21% | 6% |
| Lore | 7% | 3% |

The formula therefore encodes a hypothesis: a deficit matters more where cognition is concentrated. That is a real modelling choice, not a derivation. It should be stated and tested against outcomes. The opposite hypothesis is at least as plausible in CAMS history: that strain in the material base (Hands, Stewards) is the leading signal. The repo's own `SIGMA_CALIBRATION.md` "Phantom precursor" cases (New Zealand 1987–92 and others) would be a natural first test set.

---

## 5. What's worth keeping: cognition–margin alignment

Eq. 7, read the right way round, says the coarse-graining defect is driven by how A and C co-vary with the margin *across the nodes*. Treat the eight nodes as the "children" of one society-level node. This is the paper's own proposed future work, done here with nodes as a proxy for a true child level. The results:

- **The defect is material.** The median |residual| is 11% of mean |σ| (90th percentile 35%). The sign flips in 4.3% of society-years.
- **It is almost always one-sided.** In 96% of society-years, σ computed from averaged primitives *understates* the mean node σ. The reason is that integration usually sits where the surplus is: the correlation across nodes of A·C with K − S has a median of **+0.74**.
- **The exceptions cluster.** Negative alignment occurs in 3.4% of society-years:
  - Ukraine, 41 years: negative through 1950–89, then flipping to about +0.8 after 1991 (panel c).
  - Laos 1958–70.
  - Iran 1958–63, 1995 and 2004.
  - Egypt 1971, Poland 1968, Germany 1933.
- **It isn't already captured by V.** The statistic is nearly orthogonal to V_mean (ρ = 0.02) and only weakly related to V_min (ρ = −0.24).

This is a genuinely cross-node, organism-level quantity. It measures whether a society's symbolic integration is concentrated in functions running a surplus or a deficit. Caveats:

- Each value is a correlation over 8 points.
- Scoring plateaus produce identical runs of years (Ukraine 1954–56 and 1983–85).
- Halo would inflate the typical positive value.
- Ukraine's Soviet-era pattern may reflect how scorers framed a constituent republic (Helm and Shield sat in Moscow) rather than functional misalignment.

It is a candidate for a registered test, not a result.

---

## 6. Recommendations for the paper

1. **Sec. 4.3:** redo the soft-min comparison on the same seed, and replace the gating demo with a twin-counterfactual test (as in T5), or drop both claims.
2. **Eq. 7:** present it as a definitional decomposition, preferably the symmetric cumulant form. Remove "confirms every claim" and the 6.9 × 10⁻¹⁴ figure as evidence.
3. **Slow observables:** state that sign(σ) ≡ sign(K − S) whenever A, C > 0. Add nulls for sign persistence and compare rank stability against V.
4. **Provenance:** cite ESCH / v2.4 and `SIGMA_CALIBRATION.md`. Fix one scale (÷100 or not) and one K = S convention.
5. **Robustness:** add the convention guard (S ≥ 0; A, C > 0).
6. **Real data:** report at least the separability and resolvability numbers in §4. The paper's own discipline requires composites to face gates.
7. **Housekeeping:** fix the hash, remove hard-coded paths, and run at depth 3 if claims about behaviour across levels are kept.
8. **The organismal object:** consider making cognition–margin alignment (§5) the organism-level object, since σ is node-local.

---

## Rerun note, 30 December 2026

`audit_realdata.py` was rerun, unchanged, on main at `98a34e5d`. On the corpus as it stood on 12 December, the script still gives the original JSON and CSV byte for byte, so every difference below comes from the data. `audit_synthetic.py` was not rerun: it needs the uploaded package's `parent_sigma.npy`, which is not in the repository.

| Check | 12 December | 30 December |
|---|---|---|
| Societies / society-years / node-years | 32 / 4,290 / 34,320 | 70 / 12,004 / 96,032 |
| sign(σ) = sign(K − S) | 100% | 100% |
| Spearman σ vs K − S / vs V | 0.975 / 0.937 | 0.978 / 0.910 |
| R² of σ on K − S alone / V alone / K − S, V and their product | 0.68 / 0.68 / 0.94 | 0.77 / 0.74 / 0.97 |
| Same weakest node: σ_min vs argmin(K − S) / vs V_min | 69% / 56% | 68% / 53% |
| Node-rank stability (Kendall τ): V / K − S / σ | 0.77 / 0.73 / 0.69 | 0.81 / 0.78 / 0.74 |
| Sign persistence: σ / year-shuffle null / V-based sign | 0.881 / 0.610 / 0.894 | 0.894 / 0.614 / 0.910 |
| Node-years whose sign is unresolved at 95% | 19.3% | 22.7% |
| Society-years with every node's sign resolved | 42.7% | 30.5% |
| Regimes: vital / decoupled / nascent / brilliant-but-fragile | 42 / 38 / 11 / 8% | 36 / 43 / 7 / 14% |
| Hands named weakest by σ / by V | 29% / 41% | 26% / 49% |
| Helm named weakest by σ / by V | 21% / 6% | 22% / 11% |
| Mean A·C in deficit: Lore / Helm / Hands | 24.1 / 21.5 / 13.8 | 21.5 / 21.4 / 14.5 |
| Alignment: median / share negative | +0.74 / 3.4% | +0.80 / 1.5% |
| Alignment vs V_mean / vs V_min (Spearman) | 0.02 / −0.24 | 0.07 / −0.14 |

**What holds.** σ still takes its sign from K − S, still ranks nodes less stably than V, and still moves the weakest-node alarm from Hands towards Helm and Lore.

**What changes: alignment is not stable under rescoring.** The loader keeps the larger file for each society-year, so newer runs have replaced the original source for 2,204 of the 4,290 society-years, in 17 societies. That gives a direct old-against-new comparison (`compare_reruns.py`):

| Rescored society-years | Alignment | V_mean |
|---|---|---|
| Spearman old vs new, pooled | 0.24 | 0.83 |
| Median within-society Spearman | 0.04 | 0.74 |

- Alignment was negative in 78 of these society-years before and is negative in 32 now. **None is negative in both.**
- The Laos 1958–70, Iran, Egypt 1971 and Germany 1933 episodes in §5 are all positive in the newer runs.
- Ukraine (41 years) and Poland 1968 are unchanged only because their source files are the same. They have not been retested here.

The old and new runs may differ in scorer model and protocol as well as in chance, and this comparison cannot separate those. Either way, the individual episodes in §5 should not be read as historical signals. Alignment remains a candidate for a registered test, not a finding, and that test should first require agreement between independent scoring runs.

---

## Files and reproduction

| File | Contents |
|---|---|
| `audit_synthetic.py` | T1–T7. Mirrors the generator and asserts byte-equality with the shipped `parent_sigma.npy`. |
| `audit_realdata.py` | R1–R10 on the ENS corpus. Writes per-society-year alignment and residual terms. |
| `make_figures.py` | Figures A and B. The tracked PNGs show the 12 December data. |
| `compare_reruns.py` | Old-against-new alignment for rescored society-years. |
| `audit_synthetic_results.json`, `audit_realdata_results.json`, `alignment_by_society_year.csv` | Outputs, 12 December. |
| `audit_realdata_results_2026-12-30.json`, `alignment_by_society_year_2026-12-30.csv` | Outputs, 30 December rerun. |

```
python3 -I audit_synthetic.py <dir containing the shipped parent_sigma.npy> audit_synthetic_results.json
python3 -I audit_realdata.py <repo root> audit_realdata_results.json alignment_by_society_year.csv
python3 -I compare_reruns.py alignment_by_society_year.csv alignment_by_society_year_2026-12-30.csv
python3 -I make_figures.py <this folder> <repo root> <this folder>
```

Environment: Python 3.13, NumPy 2.5.3, pandas 3.0.5, SciPy 1.18.1, Matplotlib 3.11.2.
