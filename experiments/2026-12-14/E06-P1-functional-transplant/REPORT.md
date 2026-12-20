# E06-P1 Functional transplant (BIO-006 pilot) — report

**Decision: BELOW THRESHOLD.** With mechanism-only descriptions (arm B, the primary test), the majority of three AI sessions picked the CAMS-keyed match in **10 of 18** trials. The pass mark was 14 of 18. 10 of 18 is what chance gives about 40% of the time (exact binomial p 0.41; position-flip null p 0.40).

Run under PREREG v1.1 (18 trials, 6 per direction, seed 20261218). Replies were pasted by Kari from sessions she ran; all six were hashed and committed (fd1e50f) before the key was opened.

## Results

| | Arm B (names stripped, primary) | Arm A (natural texts, secondary) |
|---|---|---|
| Majority correct | 10 / 18 | 12 / 18 |
| One-sided binomial p | 0.41 | 0.12 |
| Position-flip null p | 0.40 | 0.12 |
| Trials where all three agreed | 15 / 18 | 13 / 18 |
| Individual sessions correct | 11, 10, 10 | 11, 13, 9 |

Paired arm B vs arm A: 1 trial right only in B, 3 right only in A (McNemar exact p 0.63). Stripping the domain names made no measurable difference.

By direction (arm B): cell→colony 3/6, colony→institution 3/6, institution→cell 4/6.
By function (arm B): Flow 3/3, Helm 2/3, Stewards 2/3, Craft 1/2, Lore 1/3, Shield 1/3, Archive 0/1, Hands 0/1. Counts per function are too small to read anything into.

Two late set 2 replies marked Gemini arrived after unblinding (check only): 10/18 and 8/18 alone. Every choice of three from the four replies that include the first late one gives 10/18; across all five set 2 replies the majority ranges from 9 to 10 of 18.

## What the misses show

The sessions agreed with each other far more than with the key: all three agreed on 15 of 18 arm B trials, and the late Gemini reply matched the others on 14 or 15 of 18. The same trials were missed with and without names (T01, T03, T04 and T18 were missed unanimously in both arms). So the errors are not noise and not caused by the names.

In the misses the models picked the candidate whose *mechanism* resembled the source (removing a brake, removing material, marking or tagging) over the one the CAMS key puts in the same *functional role*. Examples:
- T03: officials' credits that bring promotion forward (source, Stewards). Models chose an inhibitor tagged for breakdown that "releases the brake on the next stage" (keyed Helm) over an overload sensor that slows production (keyed Stewards).
- T18: workers carrying the dead out of the nest (source, Shield). Models chose burning old records (keyed Archive, "removing from circulation") over recruiting a new mounted force (keyed Shield).
- T16: tagging faulty units for disposal (source, Shield). Models chose stronger trail markers (keyed Lore, "marking") over small workers riding loads to deter parasites (keyed Shield).

Word overlap does not explain this: source-to-candidate overlap was near zero for both options in almost every trial.

Two readings fit, and this pilot cannot separate them:
1. The models read "same function" as "same mechanism shape", not "same role in the system". Then the test measured the models' notion of function, not CAMS.
2. Some CAMS role assignments in the BIO-005 key are contestable at item level, and the models' shared reading is a fair alternative.

## Caveats
- Models behind each reply are not fully confirmed. Kari named "gemini 2 and grok" for set 1 and "grok and gpt" for set 2; the late set 2 reply is marked Gemini. If two sessions in an arm were the same model, the majority is less independent than designed. The robustness check above suggests this does not change the score.
- Packet B texts were rewritten by the compiler (Claude) before the run. A rewriter's choices can tilt matches either way.
- 18 trials is a small pilot: a true rate of 70% would be missed about half the time at this size.
- Only items available in the BIO-005 key could be used; four function–direction cells were dropped (see FEASIBILITY.md).

## Suggested next step
Before a larger run, have a person who has not seen the key rate the unanimous misses (T01, T03, T04, T09, T16, T18) for which candidate shares the *systemic role*, with role defined in plain words in the prompt. If people side with the key, the model prompt needs a clearer definition of function; if they side with the models, those key entries need review.

## Files
results/results.json; responses_raw/ (verbatim replies, s1–s3 per arm); responses_raw/late/; responses/ (parsed); sealed/ (key, packet texts, prompts, committed at unblinding); LEDGER.md; DEVIATIONS.md.
