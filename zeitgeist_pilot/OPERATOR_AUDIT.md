# Operator audit (not blind; keep from narrators and coders)

Reproduce with `python3 -I check.py PACKET_DIR`.

1. **The cases are not independent.** The 30 case-years contain 17 distinct score profiles.
   - P01 y1 is identical to P02 y3, y4 and y5.
   - P03 y1-4 are identical to P04 y2-5.
   - The packets may be overlapping or adjacent windows of one series. This is an inference from the scores, not a known fact.
2. **Fairness cannot be tested.** It was rated 1 in all 30 case-years, so it has no variance, although it is one of the three primary families.
3. **Narrow use of the scale.** Material and competence were never 0; solidarity and identity were never 2.
4. **Identical inputs did not always get identical ratings.** P01 y2 differs from y3-5 on two families, and P04 y2 differs from y3-5 and P03 y1-4 on one. Narrators used the preceding change, or assumed that a story fades, as well as the level.
5. **The label "Shield" may drive threat ratings,** as the P02 narrator noted.

Suggested before a confirmatory run: draw non-overlapping cases, treat the series as the unit of analysis, add a base-rate comparator and a label-shuffled control, and run several narrators per case.
