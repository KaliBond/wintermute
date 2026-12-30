# GAPS_T4.md: T4 addendum gap register (2026-12-17)

Addendum to the frozen `GAPS.md` (Corpus v1.0, 2026-12-02), which stays as it is. G1-G13 there still apply; G6 and G10 are carried forward below where T4 depends on them.
Retrieval environment for T4: box shell (curl) for P1 pages; web reader for press; X API (connector) for posts. All attempts on 2026-12-17 between 07:20 and 07:50 UTC (18:20-18:50 AEDT).

## Primary data not published by the party

- **T4-G1 Raw vote counts.** Only percentages are published: Yes 77.44%, No 22.56% (YP-18), rounded to 77%/23% (YP-17). No Yes/No totals, ballots cast, spoilt ballots or postal-ballot numbers.
- **T4-G2 Eligible-member denominator.** Turnout is given only as "32% of those eligible to vote" (YP-17). The number of members fully paid-up at 17:00 on 30 Nov (the eligibility rule, YP-19) is not published. The "50,000 members" figure appears only in press (YP-24, YP-25, YP-26 S) and is not a party-published current figure in this corpus. Any absolute turnout (for example Morning Star's "about 16,000", YP-25) is [DERIVED] and unverified.
- **T4-G3 Returning Officer's declaration.** No RO report or declaration document beyond the percentages; no record of eligibility appeals or their outcomes.

## Documents linked but not captured

- **T4-G4 Appendix A and Appendix B** (Google Docs linked from YP-17; carried from G6). Needed to verify WSWS's claim that Appendix A still renames the party (YP-31) and to read the Officers' Group accountability framework that now governs until Autumn 2027.
- **T4-G5 30 Nov version of the referendum rules.** Only the "updated 02/12/26" text is captured (YP-19). Whether rule 7.3 (simple majority) was added on 2 Dec or was already intended cannot be settled from the corpus. The rules Google Doc (1Cii9W6xxRAHMifwecPVfic0ONOC-U2AC, carried from G5) was not fetched.
- **T4-G6 Welsh ISG constitutional challenge (1 Dec).** Original text not located; any Returning Officer determination, CEC response or outcome not published. Reported only by YP-30 (P2), YP-31 (C) and YP-32 (C).
- **T4-G7 Cymru consultation details.** Two images attached to the @Maria4CEC4Cymru post (YP-23) not transcribed; "full details shortly" not yet captured. Identity of @Maria4CEC4Cymru as the Wales CEC member not verified.
- **T4-G8 Corbyn's 15 Dec statement.** Quoted in Morning Star (YP-26). An X search of @jeremycorbyn posts, 2-17 Dec, returned no matching post; original channel not identified.
- **T4-G9 "What's in a name?" email** (Corbyn and Forbes, by 3 Dec). Members' email, not public; quoted verbatim in YP-32 and summarised in YP-31.
- **T4-G10 "A Message to Members" (1 Dec)** by Williams, Clarke and Mullings. Original not captured; described in YP-31 and YP-32 and summarised in YP-30.

## Unverified or conflicting facts

- **T4-G11 CEC composition after resignations.** Williams's stand-down date (13 Dec) is reported by YP-30; Mullings's and Clarke's dates are not given. Morning Star's "11 of the 24 elected executive members now remain" (YP-25) is unverified; no official CEC roster update captured. The current Officers' Group membership is known only from Sultana's statement, which names it as Corbyn, Forbes, Aspinall, Regan and Bellingham (YP-22).
- **T4-G12 Alleged official retweets of Yes messages** (YP-30). Retweets were excluded from the X capture and deleted content cannot be retrieved through the API; unverifiable here.
- **T4-G13 Members' meetings of 6 and 8 Dec.** No recordings or minutes captured; accounts from YP-30 and YP-32 only.
- **T4-G15 Motions portal and campaign consultation.** YP-17 says members "kickstarted" the process "with the launch of an online policy motions portal"; whether the portal was live by 17 Dec was not checked.

## Press and commentary not captured

- **T4-G14 Not fetched or not found.**
  - politics.co.uk, Sultana resignation (2026-12): fetch timed out.
  - The Telegraph, 2026-12-11, Sultana resignation: not attempted (likely paywalled); content duplicated by YP-27 to YP-29.
  - Guardian (Walker, 2026-12-01) and New Statesman (Kenyon, 2026-12-01) on the rename: pre-window; carried from G10.
  - Red Mole, Workers Liberty and Borderland: web searches on 2026-12-17 found no post-result items. This is a search result, not proof that none exist.
  - Squawkbox (CEC members' letter cited in YP-30) and the Crispin Flintoff show: not fetched.
  - Considered and excluded: Foulkes, "Can Your Party Cymru Remain Collectively Intelligent Within a Reconfigured UK Party?" (published 2026-12-01, before the window). It was retrieved and can be added as a bridge item if Kari wants it.

## Inherited issues that need Kari's ruling (not changed here)

- **T4-G16 Source-count discrepancy.** The published report's Appendix C says "19 numbered source items plus two context items". The frozen MANIFEST.csv lists YP-01 to YP-16 plus CTX-01 and CTX-02 (16 + 2). T4 numbering continues from YP-16. Suggest a dated correction note on the report rather than any edit to the frozen corpus.
- **T4-G17 T0-T3 raw runs and packet.** The R1-R3 raw Block 0 files and per-cell justifications for T0-T3 are not in KaliBond/wintermute (origin/main at 0df4738, 2026-12-17 10:43 AEDT) or on the box; only ensemble means and system metrics are published. The original UK scorer packet was not archived (reports/cams-cymru-2026/CAMS_PARTY_UK_packet_reference.md). The T4 packet is therefore built from the reference reconstruction, the KSCORESv1 skill text and the published method; it is not a copy of the T0-T3 prompt.
- **T4-G18 Wording on the published UK report page.** The live page uses a term on Kari's excluded-words list (Figure 3 caption and the T0 scorer-disagreement note). Flagged for a dated correction note; not edited.
- **T4-G19 Verbatim source text.** YP-17 contains an excluded word as part of a compound in the party's own policy heading ("A more equal society"). Left verbatim as evidence; the house wording rule applies to our descriptions of CAMS, not to quoted sources.

## Feasibility

T4 is scoreable for the observed state at 17 Dec from P1 results and process documents (YP-17 to YP-21, YP-23), the primary resignation statement (YP-22) and corroborating press. The main limits are T4-G1/G2 (no counts or denominator), T4-G4 (appendices) and T4-G6 (challenge outcome). The window is only three days after the result, so most reset measures are scheduled, not observed; scorers are told to score intentions as intentions.
