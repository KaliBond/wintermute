# CAMS7 · Methods and file guide

**Protocol 1.0 · 17 December 2026 · Neural Nations Research Programme**

## Inputs and masking

The [key and source manifest](key.csv) identifies the selected ensemble means. Use the second Swedish run for the main analysis and the earlier run, `sweden_1880_2026_block1_ensemble.csv`, only for sensitivity. The Chinese ensemble ends in 2025. Each political lineage contributes two packets, 1890–1949 (A) and 1966–2025 (B). The numerical suffixes were shuffled separately within A and B. Add the zero-based step to the first year in the key to restore calendar dates.

Each time step has Helm, Shield, Lore, Stewards, Craft, Hands, Archive and Flow. Recompute node value V = C + K + 0.5A − S from the displayed ensemble means of coherence, capacity, abstraction and stress. Higher stress lowers V. This avoids small differences from rounded published node values. M = K − S is the capacity margin. In the panel V, M and S are exact multiples of 0.05 and the matching script uses integers in twentieths.

Thailand lacks Stewards and Craft for 1915 and Stewards for 1916. Withhold both snapshots from all early packets, leaving 6,608 packet–step–function observations. Preserve the original step numbers. Do not interpolate. Use observed endpoints even if an interior step is absent. No envelopes, source narratives, country names or bond scores entered the matching calculation.

## Matching and decision rule

1. Within a packet form eight losses, each equal to V at step t−3 minus V at t. Require a positive mean loss. Order by decreasing mean loss, breaking ties by earlier end step. Take the first five windows greedily, skipping an end step within three steps of any previously selected end. This prevents shared observations. The availability of five windows was checked before the exercise.
2. Subtract the mean from each loss and divide by the Euclidean norm of the resulting vector. A uniform loss contributes zeros. Average the five vectors without rescaling the result. A positive component represents greater loss relative to contemporaneous peers. A negative component represents relative protection.
3. For every early–late pair take the dot product of their average vectors. This equals the mean over the 25 cross-era pairs of normalised window vectors. The length of each average reflects directional consistency across episodes.
4. For each bijection between early and late packets take the mean of its seven similarities. The blind prediction is the maximum, breaking numerical ties within 10⁻¹² by lexicographic order. The prediction in the submitted report was B3, B1, B5, B4, B2, B7, B6 in A1–A7 order. The historical order is B6, B1, B2, B4, B7, B5, B3.
5. Count assignments scoring at least the historical mean minus 10⁻¹² and divide by 5,040. Include the historical assignment. The sole positive decision criterion was at most 252 such assignments. The mean over permutations equals the grand mean of the matrix. The optimum itself is never used as the observed test statistic.

## Diagnostic and exploratory analyses

- **Omit largest** averages ranks 2–5 from the original decline selection.
- **Quiet** selects the five smallest absolute mean changes with the same spacing and tie break, irrespective of sign.
- **Levels** centres and normalises the vector of eight full-era mean V values. **Size** compares five ranked decline magnitudes using negative root mean square difference. Its scores have different units from the other similarities.
- **Margin**, **stress** and **nonstress** reuse the decline windows. Rebuild the directions from M loss, S increase and loss in V + S respectively.
- **Omissions** remove one society from both eras and enumerate all 720 remaining assignments. The **Sweden v1** check repeats selection in both Swedish packets, retaining the mask and key.
- **Directional counts** compare signed loss to the mean in each window. Ties count on neither side. These were explored after viewing the blind findings.
- **Recovery** uses step t+3 within the same packet. Residual loss is V at t−3 minus V at follow-up. The fraction regained is one minus mean residual loss divided by initial mean loss. Overshoots are allowed. Mean recovery requires a nonpositive mean residual loss, with a numerical tolerance of 10⁻¹⁰. A positive residual in any function indicates a remaining shortfall. The reported RMS is the root mean square of the centred residual vector.

## Reproducing the results

Run `python verify.py` from this folder. The verifier checks LF-normalised file hashes for the four reconstructed blind tables. It rebuilds the primary, quiet and omit-largest matrices from unnormalised window losses. It enumerates assignments for all 16 tests from the recorded matrices, checks the committed pairing, true ranks, directional counts and recovery totals, and exits with an error on a discrepancy.

| File | Contents |
|---|---|
| [commit.csv](commit.csv) | Reproduced predictions, unconstrained choices, gaps and number of optima |
| [key.csv](key.csv) | Packet identities, starting years and source filenames |
| [windows.csv](windows.csv) | 70 decline and 70 quiet windows with signed losses and unit vectors |
| [profiles.csv](profiles.csv) | Function profiles by packet and comparison |
| [matrices.csv](matrices.csv) | Eight full similarity matrices |
| [sweden_v1_matrix.csv](sweden_v1_matrix.csv) | Alternate Swedish run on the same packet codes |
| [matches.csv](matches.csv) | Historical links and committed assignments. The signed gap here is true similarity minus best alternative. The report displays the opposite sign as a shortfall. |
| [tests.csv](tests.csv) | Exact permutation counts, means and hit counts |
| [recovery.csv](recovery.csv) | Follow-up years, recovered fractions and residuals by function |
| [lock.txt](lock.txt) | SHA-256 of the reconstructed blind run, including two upstream inputs |
| [verify.py](verify.py) | Independent checks on the deposited results |

This deposit starts at the selected windows. It does not redistribute the underlying annual panels. To audit selection, component inputs, alternative Swedish scores and follow-up extraction from scratch, use the original archives. Extract the blind archive, run `python match.py`, preserve its locked directory, then extract the reveal archive alongside it and run `python score.py`. The original archives have these SHA-256 digests.

| Archive | SHA-256 |
|---|---|
| CAMS7_1_Manus_Blind.zip | `2c4acc0b4d7d381b65bef94c2ceb07b6e4a907c1e351af568fd16620f9e58913` |
| CAMS7_2_Reveal.zip | `19ebde314f8e640655949379929cbcb96806a838794a180756352b6ebcdc4cb6` |
