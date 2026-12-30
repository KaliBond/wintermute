# CAMS-PARTY T4 blind scoring packet: Your Party UK, post-referendum (KSCORESv1)

Packet version: T4-v1, frozen 2026-12-17. Protocol: KSCORESv1 (2026-10-21) as used for the Your Party UK T0-T3 runs.
YOUR RUN ID: {RUN_ID}
Use this run ID exactly, in the #STAMP line. Do not change it, even if you have seen another run ID before.

## 1. Your task

You are an independent blind scorer. Score one organisation at one time point:

- Society: YourParty_UK (the party and its membership, scored as an organisation, not as a state).
- Time point: T4, post-referendum. The observed state as at 17 December 2026, judged on the evidence in Part 6. The evidence window is 3 to 17 December 2026, with a few items dated 1-2 December marked [BRIDGE] in the T4 timeline.
- Return raw observations only: Coherence (C), Capacity (K), Stress (S) and Abstraction (A) for each of the eight functions.

## 2. Blinding rules (read before scoring)

1. Score only from this packet. Do not browse, search or use tools. Do not use any memory you may have of CAMS scores, Neural Nations reports or studies of Your Party or Your Party Cymru.
2. You have not been given any earlier scores for this organisation, any other scorer's output or any reference values. Do not try to infer or reconstruct them, and do not tune your scores to a trend, a turning point or a narrative.
3. The Part 6 background timeline (Corpus v1.0, to 2 December 2026) is context only. Score the state at 17 December 2026, not earlier windows.
4. Do not compute anything. No V, node value, bond strength, Psi, Phi, Theta, deltas, means, envelopes, flags, agreement statistics or comparisons with other time points. All aggregation is done centrally after all runs are in.
5. Treat scheduled items (May 2027 policy conference, January 2027 CEC by-elections, Autumn 2027 leader election, name consultation, Cymru consultation) as intentions, not observed outputs. Score demonstrable function, not announcements.
6. Items marked [ALLEGATION], [CONFLICT], [UNVERIFIED] or [DERIVED] are contested or unconfirmed. You may weigh them, but say so in the justification. Source tiers: P1 official, P2 witness/opposition, S secondary, C commentary/analysis.

## 3. The eight functions (score the function, not the organisation)

One body can serve several functions; each part goes to the function it performs. For a party these are read as follows (same reading as T0-T3):

- **Helm: direction and decision.** Officers' Group, Parliamentary Leader, CEC as executive; strategic decisions and whether they are executed; leadership selection and succession. Capacity is decisions executed, not mandate claimed. Coherence is unity of the governing centre. Common error: scoring announcements or vote shares as capacity.
- **Shield: boundary enforcement and discipline.** Membership gate, eligibility, suspensions, disciplinary and compliance action, control of who may take part. Score Candidate A (internal boundary policing). If you think Candidate B (Electoral Commission compliance shell and Returning Officer as an exterior Shield) reads differently, record that in the justification; do not switch candidates.
- **Lore: shared identity and meaning.** Political statement, name, narrative, messaging, the meaning members attach to the party. Contestation lowers C and raises S without necessarily lowering K or A.
- **Stewards: resource administration.** Finances, treasurer function, membership data and assets, allocation of funds and staff. Common error: substituting general administration (Archive or Helm) for resource holding and allocation.
- **Craft: programme and policy production.** Producing actual policy and programme outputs. Score observed (de facto) policy production. Contest on record: whether the proposed motions portal is Craft (knowledge production) or Flow (aggregation channel); score the primary reading (Craft = produced policy) and note the contest. Proposed headings are not produced policy.
- **Hands: collective work and mobilisation.** Branches, local organising, campaigning, candidates, members' labour, member retention and exit. Score observed activity, not designed capacity.
- **Archive: records, transparency, memory.** Constitution and rules as functioning procedure, published minutes, vote records, result data, audit trail, institutional memory. Integrity of the record counts: unpublished counts and undocumented changes are Archive evidence.
- **Flow: communication and circulation.** Channels between leadership and members and among members: ballots, email, social media, meetings, portals, consultation routes; whether information circulates both ways.

Contested-node rulings are reserved to the study owner. Score the primary reading, flag the contest, and leave the ruling to her.

## 4. Dimensions: anchored scales (KSCORESv1)

Score against the words. Integers 1-10 only. Use 2, 4, 6, 8 and 10 only when justified between anchors. Treat 9-10 as exceptional. C, K, S and A are separate readings.

**Coherence (C): internal alignment and clarity of coordination within the function.**
1 Fragmented, open conflict and rival claimants. 3 Divided and factional; acts inconsistently. 5 Functional; coordinated despite tension. 7 Integrated and strongly aligned. 9 Exceptionally unified (needs unusual evidence).

**Capacity (K): demonstrated ability to perform the function.**
1 Collapsed or unable to function. 3 Weak, insufficient, unreliable. 5 Adequate; performs its core function. 7 Strong, effective, resilient. 9 Dominant or exceptional (needs comprehensive evidence).

**Stress (S): rate of breakdown or entropy production in the function (high = bad).**
1-2 Thriving; little breakdown and getting stronger. 3 Stable; challenges managed. 5 Pressured; stretched but functioning. 7 Strained, with visible degradation. 9 Rupture or active collapse.

**Abstraction (A): operational sophistication, learning capacity, depth of modelling.**
1-2 Reactive, little learning or continuity. 3 Basic systems, limited adaptation. 5 Functional learning and procedural sophistication. 7 Advanced modelling, adaptation and institutional learning. 9 Frontier sophistication for its era.

If the evidence is too thin to score a cell, write NA (never invent precision) and explain why in the justification. Do not carry values forward from the background timeline.

## 5. Output contract (return exactly three blocks, in this order, and nothing else)

**Block 1: score CSV.** UTF-8 CSV only, no Markdown fence, no prose, no derived numbers.
Line 1 (stamp): `#STAMP,{RUN_ID},{exact model_id or unknown},{model_family},KSCORESv1,{YYYY-MM-DD of this run}`
Line 2, exactly: `Society,Year,Node,Coherence,Capacity,Stress,Abstraction`
Then exactly eight rows, in this order: Helm, Shield, Lore, Stewards, Craft, Hands, Archive, Flow. Society is `YourParty_UK` and Year is `T4` on every row. Each score is an integer 1-10 or the literal NA. No other columns.

Example of the shape only (these are not values to use):
```
#STAMP,{RUN_ID},unknown,ExampleFamily,KSCORESv1,2026-12-18
Society,Year,Node,Coherence,Capacity,Stress,Abstraction
YourParty_UK,T4,Helm,x,x,x,x
```
(The example is fenced here for display. Your Block 1 must not be fenced.)

Stamp honestly: use your real model family and exact model ID if you know it; otherwise write unknown. Never guess or borrow another model's name.

**Block 2: justifications CSV.** Header exactly `TimePoint,Node,Dimension,Justification,Flag`, then 32 rows (8 functions x C, K, S, A, same order). Dimension is C, K, S or A. Justification: one or two sentences citing source IDs (for example YP-17, YP-22). Do not repeat the score. Flag: blank, or one of `contested-node`, `NA-thin-evidence`, `allegation-weighed`, `conflict-weighed`, `intention-not-output`. Quote any field containing commas.

**Block 3: run note.** Plain text, at most 200 words, starting `RUN NOTE {RUN_ID}`. State: (a) that you scored blind from this packet only, with no browsing and no earlier scores or other runs, or describe any departure; (b) how you handled the contested functions (Shield, Craft, Hands); (c) any NA cells and why; (d) the evidence gaps that most limited you. No numbers derived from your scores.

Before you reply, check silently: valid stamp with run ID {RUN_ID}, exact header, eight rows in order, integers 1-10 or NA only, no derived numbers anywhere, 32 justification rows.

## 6. Evidence

Part 6 has four sections: (6.1) node mapping notes from the study design, (6.2) background timeline Corpus v1.0 to 2 Dec 2026, (6.3) the T4 timeline addendum, and (6.4) the T4 source files YP-17 to YP-32, verbatim. Em dashes in the reproduced text are rendered as ' - '. The T4 gap register is summarised at the end of 6.3.

### 6.1 Node mapping (study design, Corpus v1.0)

node,layer,designed_organ_t0,designed_grounding,observed_organ_t3,observed_grounding,contested,justification
Helm,executive,"Collective leadership vested in officers of the CEC (conference Option B; 51.6-48.4 collective-leadership vote)","YP-12 2025-11-28; YP-11 2026-12-02","Officers' Group plus Parliamentary Leader as effective steering; CEC met once in 129 days; reset package 'developed by the Officers and Parliamentary Leader Jeremy Corbyn'","YP-07 2026-11-30; YP-09 2026-12-01",no,"Steering migrated from the 24-member CEC to the 8-person Officers' Group plus Parliamentary Leader; Helm concentration is the central design-vs-observed divergence of year one."
Shield,executive,"Standing Orders membership rules plus CEC disciplinary power plus conference-approved membership gate (dual membership Option A)","YP-12 2025-11-28; YP-05 (landing, Nov 2025)","Boundary policing: 2026-04-12 dual-membership ban (SWP/AWL/SSP); 2026-07 suspension of three critical CEC members; no-confidence in three officers passed but below the removal supermajority","YP-11 2026-12-02; YP-14 2026-07-06 and 2026-08-09",yes,"CAMS Shield carries protective/coercive capacity; a membership party has no coercive apparatus. Candidate A: score the disciplinary/boundary function (evidence left). Candidate B: treat the Electoral Commission compliance shell and Returning Officer as an exterior Shield. The two candidates diverge at scoring time; ruling required from K before Stage 3."
Lore,cognitive,"Political Statement plus the four founding documents as shared narrative","YP-01 2025-10-17; YP-04 (landing, Nov 2025)","Six referendum policy headings and the rename to The Alternative now carry the narrative load; Communications and Strategy committee proposed under the reset","YP-07 2026-11-30; YP-10 2026-12-01",no,"Meaning-production is occupied by the founding statement plus leadership messaging; monitor Helm/Lore overlap once the single-leader model arrives."
Stewards,cognitive-interface,"Treasurer plus officer administration plus independent third-party election administration plus sortitioned Members' Oversight Committee of five","YP-10 citing Org Strategy 3, 5.ii, 6.i; YP-02 2025-11-27","Treasurer post fell vacant then was taken by the Parliamentary Leader (EC register lists Corbyn as Leader and Treasurer); resigning CEC members 'kept in the dark about party finances'; membership data held centrally in a few hands","YP-09 2026-12-01; YP-11 2026-12-02",no,"The interface node (level-persistent, fast-transmitting) is the observed bottleneck between executive and material layers; finance and membership-data concentration sits here."
Craft,material,"Policy-making process leading to a national policy conference; online policy-motions portal; two first-year sortitioned working groups finalising core documents (Constitution 3.b.x)","YP-07 2026-11-30; YP-10 citing Constitution 3.b.x","No operational policy machinery observed; the six predefined categories 'exercise agenda-setting power'; policies have previously 'arrived fully drafted'","YP-10 2026-12-01; YP-09 2026-12-01",yes,"Contest: is the proposed portal a Craft node (knowledge production) or an aggregation channel (Flow, in Foulkes's terms)? 'Crowdsourcing is not synonymous with collective intelligence' (YP-10). De facto Craft may sit in leadership drafting; whether the 3.b.x working groups ever operated is unverified (GAPS G1-G4). Ruling required from K before Stage 3."
Hands,material,"Autonomous branches as hubs for community organising and campaigning, with budget autonomy and access to local membership data (Constitution 3.d.ix-xi, 3.g.i)","YP-10 citing Constitution 3.d.ix-xi, 3.g.i; YP-07 2026-11-30","'No branches for a year'; 20 candidates, 6,260 votes, none elected in the May 2026 locals; Scottish executive and Edinburgh branch collapsed in April-May 2026","YP-09 2026-12-01; YP-11 2026-12-02",yes,"Mapping itself is not contested (branch and campaign labour), but flagging because the designed organ is nearly hollow at T3: designed capacity exists on paper with almost no observed activity. Score as capacity near-floor with high stress unless K directs otherwise."
Archive,cognitive,"Constitution plus Standing Orders plus published CEC minutes and reports (the CEC-docs index)","YP-08 2026-12-02; YP-03, YP-05 (landings, Nov 2025)","Minutes ceased after the officers' election; CEC dark 129 days; votes unrecorded; referendum rules dated 2026-11-30 omit threshold, quorum, tie and challenge provisions","YP-09 2026-12-01; YP-10 2026-12-01",no,"Documents remain legible (read-protocol intact) but the write-protocol has been failing since July 2026; this is the archive-write bypass identified in the CAMS-Foulkes contact analysis."
Flow,material,"Crowd-editing tool, feedback loops, OMOV online ballots, members' portal","YP-02 2025-11-27; YP-13 2025-11-28","The referendum is 'the only channel between the leadership and the members'; branches cannot contact their own members; accessibility barriers systematically exclude particular groups from the ballot","YP-09 2026-12-01; YP-10 2026-12-01",no,"Circulation collapsed from many designed channels to a single leadership-written binary channel; Flow narrowing precedes node failure in CAMS terms."


### 6.2 Background timeline, Corpus v1.0 (frozen 2026-12-02; context only)

# Your Party  -  Consolidated Event Timeline (Corpus v1.0)

Compiled 2026-12-02 (UTC) from the frozen corpus. Every entry carries its source ID(s).
Tiers: P1 official, P2 witness/opposition, S secondary, C commentary. Where sources
conflict, both readings are shown. This timeline is the auditable substrate for the
Stage 3 scoring of time-points T0-T3.

## 2025

- **2025-07-03**  -  Sultana resigns from Labour, announces new party with Corbyn; Corbyn reportedly not expecting it, "frustrated" (YP-11).
- **2025-07-24**  -  Corbyn & Sultana launch "Your Party" website and mailing list; Sultana calls the name interim (YP-11). 80,000 sign-ups in five hours; 600,000 within a week (YP-11).
- **2025-08-22**  -  800,000+ sign-ups (23,000+ Wales; 40,000+ Scotland) (YP-11). Name suggestion form opens 2025-08-26 (YP-11).
- **2025-09-18**  -  Sultana team sends membership invitation email; 22,000+ sign up, ~£500,000 raised. Other five Independent Alliance MPs call it "unauthorised"; ICO complaint; legal advice (YP-11). Sultana alleges "sexist boys' club", says Karie Murphy given "sole financial control" (YP-11).
- **2025-09-24**  -  Corbyn launches official membership portal; earlier members "carried over automatically" (YP-11).
- **2025-09/10**  -  MoU Operations Ltd dispute; £1.3m held by MoU; first £200,000 transferred 2025-11-13; Sultana sole director from 2025-10-28 (YP-11).
- **2025-10-17**  -  Founding documents landing page live (YP-01).
- **2025-10-29**  -  Draft founding documents published; crowd-editing opens (YP-11).
- **2025-11-03**  -  Membership 50,000  -  below the 100,000-200,000 insiders expected (YP-11).
- **2025-11-14**  -  Adnan Hussain withdraws support ("persistent infighting"; alleges prejudice). **2025-11-21**  -  Iqbal Mohamed leaves (YP-11).
- **2025-11-25**  -  Evolved documents published; amendment portal opens (YP-02).
- **2025-11-27/28**  -  Pre-conference commentary documents option structure: leadership Option A (elected leader Feb 2026, serve to late 2027) vs Option B (collective leadership in CEC officers pending review); amendment threshold 50%+1 in year one, two-thirds thereafter; dual-membership options; STV; recall procedures (YP-12, YP-13).
- **2025-11-29/30**  -  Founding conference, ACC Liverpool; ~2,500 sortition-selected delegates of a 13,000 target (YP-11, YP-13). Sultana boycotts day one over exclusion of dual-membership delegates (SWP) (YP-11). Votes: collective leadership 51.6%-48.4 (YP-11 citing conference); name "Your Party" made permanent, beating Our Party / Popular Alliance / For The Many (YP-11); dual membership allowed (YP-11)  -  Red Mole later records this as 69% (YP-09).
- **2025-12-01**  -  Membership 55,000 (YP-11).
- **2025-12-06/07**  -  Electoral Commission complaint re name "Your Party" (Labour Against Antisemitism) (YP-11).

## 2026

- **2026-02-05→23**  -  CEC elections, STV. The Many (Corbyn) 14/24; Grassroots Left (Sultana) 7; independents 3. Described as a "proxy war" (YP-11).
- **2026-02-07/08**  -  Your Party Scotland founding conference (Dundee): pro-independence; organisational independence; candidates on regional list (YP-11).
- **2026-03-08**  -  CEC elects Officers' Group, all The Many: Forbes (Chair), Smith (Vice-chair), Corbyn (Parliamentary Leader), Aspinall (Secretary), Takrouri (Treasurer), Regan (Political Officer), Bellingham (Membership Officer), Begum (Spokesperson) (YP-11).
- **2026-03-15**  -  Feinstein confirms he has not joined (factionalism) (YP-11).
- **2026-04-12**  -  CEC bans dual membership with SWP, AWL, SSP  -  reversing the conference vote per Red Mole's "administrative stalling" reading (YP-11, YP-09).
- **2026-04-13**  -  Scottish interim executive (12+1) resigns en masse over central inaction/blocking (YP-11).
- **2026-05-12**  -  Edinburgh & Lothian branch, 29 members resign (YP-11).
- **2026-05 (locals)**  -  20 YP candidates in 17 wards, 6,260 votes, none elected; ~250 endorsed independents/community candidates overall (YP-11, YP-09).
- **2026-06-02**  -  Grassroots Left exodus; Socialist Federation formed (YP-11).
- **2026-06-10**  -  Corbyn begins sitting as a Your Party MP (YP-11).
- **2026-07-06**  -  14 CEC members meet; officers' decision to suspend three critical CEC members prompts no-confidence moves (YP-14).
- **2026-07-12**  -  CEC passes votes of no confidence in three officers: Forbes (Chair), Aspinall (Secretary), Bellingham (Membership Officer). Officers remain; removal reportedly needed a supermajority not reached (YP-14, YP-09).
- **2026-07-18/19**  -  Your Party Cymru founding conference, Aberystwyth (YP-11).
- **2026-07→08**  -  ≥7 of 24 CEC members resign, three of them officers (YP-09).
- **2026-08-09**  -  Workers Liberty: "from inactivity to crisis" (YP-14).
- **2026-08-14**  -  Ahmed, Wilson, Wimborne-Idrissi resign, citing being "kept in the dark about party finances"; feared an autumn conference to scrap collective leadership (YP-09).
- **2026-09**  -  Red Mole retrospective: the internal argument "turned into a contest of personalities and then a fight over rules" (YP-09).
- **2026-11-27**  -  Sultana, Mullings, Williams, Clarke publish statement: repeated unanswered requests for CEC meeting; 129 days since last meeting; final poll offered two times, weekday morning, set around Parliamentary Leader's availability; no papers or agenda by Friday (YP-09).
- **2026-11-30 (10:00)**  -  CEC meets, first time in >4 months. Borderland (via YP-09): 8 members present; constitution requires 50% of 24 for quorum  -  meeting's quoracy disputed; official page does not state attendance or votes.
- **2026-11-30**  -  "A New Chapter" package announced (YP-07): (1) policy portal → national policy conference Spring 2027; (2) members' consultation on campaigning priorities; (3) rename to **The Alternative**; (4) path to elected leader and executive, replacing collective leadership. Developed "by the Officers and Parliamentary Leader Jeremy Corbyn", agreed by CEC. Vote opens same day; eligibility list fixed 17:00 same day; referendum rules (updated 30 Nov) name C. Schlosberg as Returning Officer; no stated threshold/quorum/tie/invalid-ballot rules (YP-10); postal ballot request deadline 2026-12-04 16:00 (YP-07).
- **2026-12-01**  -  Red Mole "Vote No" (YP-09); Guardian and New Statesman report the rebrand poll (cited in YP-11, unfetched  -  GAPS G14).
- **2026-12-14 (23:59)**  -  Referendum closes.
- **Scheduled**  -  CEC by-elections January 2027 (after the vote); vacant Officers' Group seats filled after; leader elected with next full CEC elections, Autumn 2027; policy conference May 2027 (YP-07, YP-09).

## Scoring time-points (as registered in the plan)

- **T0  -  founding design**: 2025-11-30, from the four adopted documents (full texts GAPS G1-G4; clause-level reconstruction currently possible from YP-10, YP-12, YP-15).
- **T1  -  post-conference/CEC**: 2026-03 (Officers' Group elected)  -  record from YP-11.
- **T2  -  crisis**: 2026-07/08 (no-confidence votes; resignations; CEC stops meeting).
- **T3  -  pre-referendum**: 2026-11-30/12-02 (YP-07, YP-09).
- **T4  -  post-referendum**: after 2026-12-14 (registered follow-on, not yet scoreable).


### 6.3 T4 timeline addendum

# Your Party: T4 Timeline Addendum (Corpus v1.0 + T4 addendum)

Compiled 2026-12-17 (retrieval run 07:20-07:50 UTC; 18:20-18:50 AEDT) by the study orchestrator.
This file is an addendum. It does not alter or supersede the frozen T0-T3 `TIMELINE.md` (Corpus v1.0, compiled 2026-12-02).
Source IDs continue from the frozen manifest (last numbered item YP-16): T4 items are YP-17 to YP-32.

Tiers: P1 official, P2 witness/opposition, S secondary, C commentary/analysis (same scheme as T0-T3).
Markers used in this addendum (T0-T3 marked allegations inline, for example "alleges" or "(A)"; T4 makes them explicit):
- [ALLEGATION] a claim made by one party actor and not independently verified.
- [CONFLICT] sources disagree or a document contradicts another; both readings shown.
- [UNVERIFIED] a figure or fact reported by one source with no primary confirmation in the corpus.
- [DERIVED] arithmetic done by a source or by this compiler, not a party-published figure.
- [BRIDGE] dated 1-2 Dec 2026, after the T3 capture (2 Dec) began but first entering the corpus through T4-window sources. Recorded here, never folded back into T3.

Times are UK local (GMT = UTC in December) unless marked UTC.

## Bridge items (dated before the T4 window)

- **2026-11-30** [BRIDGE] Solicitors Howe & Co, acting for the Officer Group (named by Sultana as Corbyn, Forbes, Aspinall, Regan, Bellingham), write to Zarah Sultana objecting to the Companies House closure of MOU Operations Ltd; Sultana says this was the first day of her maternity leave and that closure had been agreed (YP-22 P2; YP-27, YP-29 S; YP-31 C). [ALLEGATION] on motive ("vindictive and harassing"); the party "rejects" her account and cites "regulatory and reporting obligations" (YP-27, YP-28 S). The existence of the letter is not disputed in the party responses captured.
- **2026-12-01** [BRIDGE] Three Grassroots Left CEC members (Candi Williams, Megan Clarke, Mel Mullings) publish "A Message to Members": unable to attend the 30 Nov CEC because of timing and short notice; no papers in advance; object to bundling four proposals into one yes/no vote and to the name (YP-32 C; YP-31 C; YP-30 P2). Original statement not captured (GAPS_T4 T4-G10).
- **2026-12-01 (evening, per YP-32)** [BRIDGE] Your Party Cymru Interim Steering Group lodges a formal constitutional challenge with the Returning Officer asking for the referendum to be suspended under referendum rule 8.2; concerns listed: no evidenced review of leadership models, amendment procedure, voting threshold, bundling, authority to include the name change (YP-30 P2; YP-31 C; YP-32 C). Original challenge and any Returning Officer determination not located (T4-G6).
- **2026-12-02** [BRIDGE] Referendum rules page marked "updated 02/12/26" (page metadata 20:28 UTC). Current text includes rule 7.3 "simple majority (50% plus 1)" and rule 8.2 (procedural matters not covered are determined by the Returning Officer) (YP-19 P1). [CONFLICT] the T3 corpus recorded the 30 Nov rules as stating no threshold (YP-10, via TIMELINE.md); the 30 Nov version was not captured, so whether 7.3 was added on 2 Dec is unverified (T4-G5; YP-32 makes the same caveat).

## T4 evidence window: 2026-12-03 to 2026-12-17

- **by 2026-12-03** Corbyn and Chair Jenn Forbes email members ("What's in a name?") with an undertaking: "this vote is not the final decision on the name... The name will not be changed without a further decision by the membership at the end of that process"; any name subject to Electoral Commission approval; members still urged to vote on the package as a whole (YP-32 C, verbatim; YP-31 C). Original email not captured (T4-G9).
- **2026-12-03 19:53 UTC** Official X: "We have listened on the name: no change without a further consultation and decision by members" (YP-21 P1). The official proposal page now carries the undertaking, attributed to "feedback from members" (YP-17 P1).
- **2026-12-03 onward** [CONFLICT] The ballot page still states "The party name will be changed to The Alternative.*", with the asterisked caveat that the vote "will not be considered the final decision on the party name" (YP-18 P1). WSWS claims Appendix A still converted references to Your Party into The Alternative (YP-31 C) [UNVERIFIED: Appendix A not captured, T4-G4]. Members who voted before the undertaking voted on a different framing (YP-30 P2; YP-32 C).
- **2026-12-06** Two members' meetings; Foulkes reports participants had different understandings of what the vote authorised (YP-32 C). Official X: "The name: no change without a further decision by members" (YP-21 P1).
- **2026-12-08** Members' Zoom meeting; Left Field says it gave a platform to Yes speakers and allowed one critical contribution [ALLEGATION] (YP-30 P2). Official X promotes an 8pm event with Corbyn and members (YP-21 P1).
- **during the vote (date not given)** Official X account "observed to 'retweet'" Yes messages later removed [ALLEGATION] (YP-30 P2). Not verifiable from the API capture (T4-G12).
- **2026-12-09** Morning Star: name change "paused pending further consultations"; parliamentary group described as "two-strong" (YP-24 S).
- **2026-12-10** Official X posts a Chair Jenn Forbes video explaining why the CEC put the package to members (YP-21 P1).
- **2026-12-11 17:33 UTC** Zarah Sultana posts "My statement on leaving Your Party" (YP-22 P2). Date corroborated by BBC and Independent (YP-28, YP-29 S), Left Field (YP-30 P2) and WSWS (YP-31 C); Guardian report dated 12 Dec (YP-27 S). Party: "we wish Zarah and her family well"; rejects her account (YP-27, YP-28, YP-29 S). Corbyn did not comment publicly (YP-28 S; YP-27 S citing sources).
- **2026-12-12** Your Party Cymru ISG statement: Wales consultation covers national structure and leadership model, not "local" structures only; each question to be decided in a separate all-member vote; Cymru founding documents changeable only by Cymru conference or a binding all-Wales vote (YP-23 P1-Cymru). A 3-month Cymru consultation is announced via a repost (YP-23).
- **2026-12-13** Candi Williams (South West, Grassroots Left) announces she has stood down from the CEC (YP-30 P2; YP-25 S). [CONFLICT/UNVERIFIED] Morning Star names Williams and Mullings as two further executive resignations "since" Sultana's (YP-25 S); Left Field says Clarke, Mullings and Williams, the last three Grassroots Left CEC members, have all resigned "over the package" (YP-30 P2). Dates for Mullings and Clarke not given (T4-G11).
- **2026-12-14 23:59** Voting closes (YP-17, YP-19 P1). Official X runs last-day turnout posts (YP-21 P1).
- **2026-12-15** Result announced: Yes 77.44%, No 22.56% (YP-18 P1); "By 77% to 23%" on "a turnout of 32% of those eligible to vote" (YP-17 P1); official X 10:38 UTC (YP-21 P1). No raw vote counts and no eligible-member total published (YP-17, YP-18 P1; "No figures have been released", YP-26 S).
  - [DERIVED] Yes share of eligible members is about 0.7744 x 0.32 = 24.8% (this compiler; consistent with Left Field's "fewer than one member in four", YP-30 P2). Morning Star's "about 16,000" voters is the paper's own arithmetic on a claimed membership of 50,000 (YP-25 S), not a party figure; Morning Star itself notes the eligible number "may have been smaller" (YP-26 S).
  - Turnout comparison: the Feb 2026 CEC election had 25,347 votes, "61.8% of verified members" (YP-20 P1). Bases differ ("verified members" in Feb; members fully paid-up at 17:00 on 30 Nov for the referendum, YP-19), so the fall from 61.8% to 32% is a comparison of rates on different denominators.
- **2026-12-15** Morning Star: Corbyn is "now its sole MP" following Sultana's resignation (YP-25 S; consistent with "two-strong" on 9 Dec, YP-24 S). "Only 11 of the 24 elected executive members now remain in post" [UNVERIFIED] (YP-25 S).
- **2026-12-15/16** Corbyn statement "Today, a new chapter begins. Let's write it, together." quoted by Morning Star (YP-26 S); original not located (T4-G8). Party spokesperson: "a chance for a fresh start" with "an elected leader as a national figurehead, and a more collaborative, less factional executive" (YP-26 S). Official X 19:53 UTC: members "want a national figurehead" (YP-21 P1).
- **2026-12-16** Alex Fox, outgoing Herefordshire and Worcestershire branch chair, leaves the party ("77% of a 32% turnout isn't a mandate") (YP-30 P2). WSWS: "Corbyn's Your Party project comes to humiliating end" (YP-31 C, hostile commentary).

## Announced post-referendum timetable (P1, YP-17; not yet observed)

- Online policy motions portal under six headings, leading to a national policy conference in May 2027 (launch status at 17 Dec not verified, T4-G15).
- National members' consultation on campaigning priorities.
- Name: members' consultation with suggestions, then a further membership decision; Electoral Commission approval required. "This applies to the name only."
- CEC by-elections in January 2027 to fill seats vacated by resignations; the CEC then fills vacant Officers' Group seats.
- CEC continues as elected executive "but not as the collective leadership"; constitution amended per Appendix A.
- Leader elected at the same time as the next full CEC elections, "slated for Autumn 2027"; until then Corbyn continues as Parliamentary Leader and the Officers' Group oversees day-to-day operations under Appendix B.
- Cymru: separate 3-month consultation on national structure and leadership model, each question to a separate all-member vote (YP-23).

## Scoring time-point (registered)

- **T4, post-referendum**: observed state as at 2026-12-17 (evidence cutoff 2026-12-17 07:50 UTC), window 2026-12-03 to 2026-12-17, plus the flagged bridge items. A separate point, never folded back into T3. Scheduled items above are intentions, not observed outputs.


### 6.3a T4 gap summary (what the record does not show)
- No raw vote counts, ballots cast or eligible-member total were published; turnout is a percentage only (32% of those eligible).
- Appendix A (constitutional amendments) and Appendix B (Officers' Group accountability framework) were not captured.
- The 30 Nov version of the referendum rules was not captured, so whether rule 7.3 (simple majority) was added on 2 Dec is unknown.
- The text of the Welsh ISG challenge and any Returning Officer decision on it were not found.
- The 1 Dec "A Message to Members" statement and the "What's in a name?" email are known only through commentary (YP-31, YP-32).
- CEC composition after the December resignations is not confirmed by the party; the "11 of 24" figure (YP-25) is unverified.
- Whether the policy motions portal and campaign consultation were live by 17 Dec was not checked.
- Red Mole, Workers Liberty and Borderland post-result items: none found by search on 17 Dec.


### 6.4 T4 source files (YP-17 to YP-32)


=== FILE: sources/17_yp_a_new_chapter_post_result_2026-12-17.txt ===
SOURCE-ID: YP-17
TITLE: A New Chapter: official page as amended after the result (FULL TEXT)
URL: https://www.yourparty.uk/newchapter/
AUTHOR: Your Party (CEC)
PUBLISHED: page metadata dateModified 2026-12-15T16:18:32Z (datePublished metadata 2026-11-28T18:07:13Z); results announced 2026-12-15
RETRIEVED: 2026-12-17 (UTC; retrieval run 2026-12-17T07:2x-07:4xZ, box retrieval)
TIER: P1-official
EXTRACTION: curl + HTML text extraction, full page TYPOGRAPHY: Typography: em dashes (U+2014) in source text rendered as ' - ' per house style; raw capture retained unaltered under raw_captures/ with its own hash.
NOTES: CORE T4: 77% to 23%; turnout 32% of those eligible; name undertaking (Corbyn and Forbes); Jan 2027 CEC by-elections; leader with next full CEC elections Autumn 2027; policy conference May 2027; motions portal. Supersedes nothing: YP-07 (T3 capture of same URL) remains frozen.
WINDOW: T4 addendum (evidence window 2026-12-03 to 2026-12-17; bridge items dated 2026-12-01/02 flagged in TIMELINE_T4_addendum.md)
----------------------------------------------------------------------

A New Chapter | Your Party 

 Member login 

 About 

 FAQs 

 Democracy 

 A New Chapter 

 CEC 

 CEC Elections 

 CEC Reports 

 Documents 

 Nations 

 Cymru 

 Scotland 

 Get involved 

 Campaigns 

 Branches 

 Events 

 Donate 

 Join 

 Menu 

 Close 

 About 

 FAQs 

 Democracy 

 A New Chapter 

 CEC 

 CEC Elections 

 CEC Reports 

 Documents 

 Nations 

 Cymru 

 Scotland 

 Get involved 

 Campaigns 

 Branches 

 Events 

 Donate 

 Join 

 A New Chapter

 One year ago, we created a new party to be a powerful campaigning force in communities across the country, put socialist ideas back on the map, and change the political conversation. 

 We’ve done a lot of work in our first year to lay the foundations, but there’s so much more to do. We came together to change things, not just to establish another party. That means listening to the issues affecting people’s lives, developing policies to address them, and building campaigns that drive the change. And it means moving beyond the difficult birth pangs of the party into a new phase of its life.

 So, as we began our second year, members were invited to vote on a package of measures to reset the party for a new chapter. On December 15, the results were announced. By 77% to 23%, members overwhelmingly agreed the package. This means:

 The launch of a policy-making process leading to a national policy conference in the Spring.

 A members’ consultation on campaigning priorities.

 ⁠A changed structure for maximum impact, setting us on the path to an elected leader and executive, rather than collective leadership.

 ⁠A consultation with members on a new party name for a fresh start.

 The party’s Central Executive Committee agreed to put this package to the members after it was developed by the Officers and Parliamentary Leader Jeremy Corbyn. A vote of all members is the highest constitutional authority in the party.

 What it means

 POLICY CONFERENCE 
The centrepiece of this package is a policy conference to take place in May 2027. Developing democratically-agreed policies will help us communicate what we stand for as a party and show we have solutions to the problems our communities face.

 By voting for the reset proposal, members have kickstarted the policy-making process with the launch of an online policy motions portal to gather members’ policy ideas.

 Members will be asked to submit motions under six core policy areas to bring about a better life for all , which will provide the framework for the Spring 2027 policy conference:

 Peace not war : speak up for a world of peace, prioritise public services over military spending, support Palestinian liberation and fight for accountability under international law.

 A more equal society : inspire hope by boosting the power of workers, taxing the rich, creating world-class public healthcare and education, and remove barriers for the disabled and those with the least.

 Take back the power : extend democracy over the economy, including public ownership of key sectors and services to drive investment and raise living standards for the many.

 Planet before profit : take on the polluters destroying our climate and protect our environment and nature.

 Homes for all : treat housing as a human right, demand rent controls, mass council house building and an end to homelessness.

 Stronger communities : build inclusive communities, confront the far right, fight racism and all forms of prejudice, and oppose local government cuts.

 The conference will adopt specific policies in each of these areas. As a new party, we are starting with a blank sheet of paper. The first proposals we announce will naturally be seen as our flagship policies. The choice of those policies will be in members’ hands.

 CAMPAIGNING PRIORITIES 
Campaigning and organising must be at the centre of everything we do. As we reset the party, we want to hear what members want us to focus on through a national members’ consultation on campaigning priorities.

 Our branches are designed as hubs for community organising and campaigning. Our national campaign demanding rent controls is in full swing and we are campaigning on the Gaza genocide, Palantir, and more.

 Now members can tell us what to campaign on next. Data centres, nationalising water companies, indefinite leave to remain - you tell us by contributing your priorities to a consultation that will be part of the reset at the conclusion of this vote.

 A NEW NAME
 The name Your Party reflected the spirit of members coming together to found the party. We’re now moving onto the next phase of the party’s development. A new name can communicate that change and encourage the public to take a fresh look at us.

 *The CEC proposed changing the party name to The Alternative. Following feedback from members, Jeremy Corbyn and Jenn Forbes (Parliamentary Leader and Chair) gave an undertaking that this vote will not be the final decision on the party name, and consultation with members will take place, with members invited to submit suggestions. The name will not be changed without a further decision by the membership at the end of that process. This applies to the name only.

 Any chosen name must also be subject to regulatory approval by the Electoral Commission.

 A FRESH START 
The need for a new kind of political party that puts organising in the community at the heart of everything it does is as great as ever.

 That’s why the priority at every level, from the branches to the CEC, should be campaigning and organising in communities, workplaces and social movements - turning us outwards and building power on the ground.

 That requires a party that is organised effectively, with clear leadership, democratic accountability, and structures that encourage campaigning rather than an internal focus.

 Under the constitution, the CEC is the collective leadership of the party. Few would disagree that, so far, collective leadership has not worked as we had hoped. 

The party’s constitution requires members decide whether we should carry on with this model. An all-member vote on whether to continue with the collective leadership model is written into the constitution and must take place in our second year.

 By voting yes to this proposal, members have set us on a path to a different leadership model which, in the view of the CEC and Officers’ Group, is better suited to maximising our impact.

 Under these proposals, the Central Executive Committee will continue as the elected executive of the party, with clearly defined responsibilities - but not as the collective leadership. The constitution will be amended to reflect this change (see Appendix A ). A leader will be democratically elected at the same time as the next full CEC elections, slated for Autumn 2027. Until then, Jeremy Corbyn will continue to serve as Parliamentary Leader, and the Officers’ Group will oversee day-to-day operations within an agreed framework of accountability (see Appendix B ). 

 Now that members have decided the issue of collective leadership, by-elections will be held in January 2027 to fill CEC seats that have become vacant due to resignations. With all its members in place, the CEC will then fill vacant Officers’ Group seats.

 The CEC is made up of wonderful campaigners in their own right. The internal focus that has characterised the committee so far has not been due to failings of any individual or group; rather, the question is whether collective leadership itself imposes such a focus.

 These proposals amount to a big change to set our party up for a new chapter. 
 With a 77% vote, on a turnout of 32% of those eligible to vote, members overwhelmingly backed the package to reset the party. 

 Click here to see the results 

 The vote closed on 11:59pm Monday 14 December. 
 The rules for this vote can be read here .

 Click here to view the easy read version.

 Click here for Appendix A and here for Appendix B.

 Having trouble?

 Email [email protected] for assistance any questions you may have

 POSTAL VOTE

 Request a postal vote if you are unable to vote online by Thursday 4 December

 RULES

 Read the rules for this vote and find out how to contact the Returning Officer

 Footer

 Promoted by Your Party, The Atrium 89-93 Fonthill Road, 
London, N4 3 JH

 Privacy policy 

 Cookie policy

=== FILE: sources/18_yp_vote_661_public_result_page_2026-12-17.txt ===
SOURCE-ID: YP-18
TITLE: A New Chapter - Vote by Your Party members: public result page (FULL TEXT)
URL: https://in.yourparty.uk/en/vote/661/public
AUTHOR: Your Party (members' portal)
PUBLISHED: result displayed after close 2026-12-14 23:59 UK; undated page
RETRIEVED: 2026-12-17 (UTC; retrieval run 2026-12-17T07:2x-07:4xZ, box retrieval)
TIER: P1-official
EXTRACTION: curl + HTML text extraction, full page
NOTES: Yes 77.44%, No 22.56%. No raw counts, no turnout figure, no eligible-member total on this page. Ballot text still states 'The party name will be changed to The Alternative.*' with the asterisked caveat.
WINDOW: T4 addendum (evidence window 2026-12-03 to 2026-12-17; bridge items dated 2026-12-01/02 flagged in TIMELINE_T4_addendum.md)
----------------------------------------------------------------------

A New Chapter - Vote by Your Party members 

 Member login

 Menu

 About 

 Conference 

 Events 

 Donate 

 Join 

 A New Chapter - Vote by Your Party members

 Your Party members have collectively decided on this issue. Become a member in order to be eligible to vote next time!

 Join us! 
 Sign in 

 A New Chapter 

 Yes

 77.44% 

 No

 22.56% 

 As we begin our second year, members are invited to vote on a package of measures to reset the party for a new chapter. If approved by members, this will mean:

 The launch of a policy-making process leading to a national policy conference in the Spring.

 A members’ consultation on campaigning priorities. 

 A new name for a fresh start. The party name will be changed to The Alternative .*

 A changed structure for maximum impact, setting us on the path to an elected leader and executive , rather than collective leadership.

 By voting yes, members agree to the proposed reset as set out in full here . By voting no, the party will continue as it is.

 *Following feedback from members, this vote will not be considered the final decision on the party name, on which members will be consulted further. 

 Voting is closed

 Register 
 Sign in 

 Subscribe to the newsletter

 89-93 Fonthill Rd, Finsbury Park, London N4 3JH

 Privacy policy 

 Cookie policy

=== FILE: sources/19_yp_newchapter_rules_updated_2026-12-02.txt ===
SOURCE-ID: YP-19
TITLE: All-member vote on proposed reset: Rules (updated 02/12/26) (FULL TEXT)
URL: https://www.yourparty.uk/newchapter-rules/
AUTHOR: Your Party
PUBLISHED: page states 'updated 02/12/26'; metadata dateModified 2026-12-02T20:28:51Z
RETRIEVED: 2026-12-17 (UTC; retrieval run 2026-12-17T07:2x-07:4xZ, box retrieval)
TIER: P1-official
EXTRACTION: curl + HTML text extraction, full page
NOTES: Rule 7.3 simple majority (50% plus 1); rule 8.2 procedural matters determined by the Returning Officer; RO Ms C Schlosberg. T3 corpus recorded the 30 Nov rules as stating no threshold (via YP-10); the pre-update version was not captured (GAPS_T4 T4-G5).
WINDOW: T4 addendum (evidence window 2026-12-03 to 2026-12-17; bridge items dated 2026-12-01/02 flagged in TIMELINE_T4_addendum.md)
----------------------------------------------------------------------

Rules | Your Party 

 Member login 

 About 

 FAQs 

 Democracy 

 A New Chapter 

 CEC 

 CEC Elections 

 CEC Reports 

 Documents 

 Nations 

 Cymru 

 Scotland 

 Get involved 

 Campaigns 

 Branches 

 Events 

 Donate 

 Join 

 Menu 

 Close 

 About 

 FAQs 

 Democracy 

 A New Chapter 

 CEC 

 CEC Elections 

 CEC Reports 

 Documents 

 Nations 

 Cymru 

 Scotland 

 Get involved 

 Campaigns 

 Branches 

 Events 

 Donate 

 Join 

 All-member vote on proposed reset – Rules

 updated 02/12/26

 1. Purpose 

 1.1. An all-member vote will provide eligible members with the opportunity to participate in a democratic vote on the proposed reset of the party.

 2. Timetable 

 The referendum will take place according to the following timetable:

 Date Event 
 Monday 30 November 2026 Referendum formally announced and voting opens 
 Monday 14 December 2026, 11:59pm Voting closes 
 Tuesday 15 December 2026 Referendum results announced 

 3. Eligibility to vote 

 3.1. All Your Party members who are fully paid-up members as of 5pm, Monday 30 November 2026 shall be eligible to participate in the referendum.

 3.2. Eligibility will be determined by reference to the membership records as they stand on 30 November 2026.

 3.3. Members who join or complete payment of their membership after 30 November 2026 will not be eligible to vote in this referendum.

 4. Appeals against eligibility decisions 

 4.1. Any individual who believes that they should be eligible to participate in the referendum but has been excluded from the eligible membership list may submit an appeal to the Returning Officer.

 4.2. Appeals must be submitted in writing by email to: [email protected] 

 4.3. Appeals should include the individual’s full name, membership details and a clear explanation of why they believe they meet the eligibility requirements.

 4.4. The Returning Officer shall consider appeals and determine whether the individual meets the eligibility criteria set out in these rules.

 4.5. The Returning Officer’s decision on eligibility appeals shall be final.

 5. Voting period 

 5.1. Voting shall open on Monday 30 November 2026. Voting shall take place in the Your Party members’ portal or by postal ballot on request.

 5.2. Voting shall close at 11.59pm on Monday 14 December 2026.

 5.3. Votes must be submitted within the designated voting period. 

 6. Returning Officer 

 6.1. The Returning Officer for this referendum will be Ms. C Schlosberg

 6.2 . The Returning Officer shall oversee the administration and conduct of the referendum.

 6.3. The Returning Officer shall be responsible for determining eligibility appeals and ensuring that the referendum is conducted in accordance with these rules.

 6.4. The Returning Officer shall oversee the counting and verification of votes and the declaration of the result.

 7. Declaration of results 

 7.1. The result of the referendum shall be announced on Tuesday 15 December 2026.

 7.2. The Returning Officer shall be responsible for confirming and declaring the referendum result.

 7.3 The outcome for this vote will be decided by a simple majority (50% plus 1)

 8. General 

 8.1. The referendum shall be conducted in accordance with these rules.

 8.2. Any procedural matters arising that are not expressly covered by these rules shall be determined by the Returning Officer, acting impartially and in the interests of ensuring a fair and democratic referendum.

 Footer

 Promoted by Your Party, The Atrium 89-93 Fonthill Road, 
London, N4 3 JH

 Privacy policy 

 Cookie policy

=== FILE: sources/20_yp_cec_results_full_page.txt ===
SOURCE-ID: YP-20
TITLE: CEC Results (Feb 2026 election): full results page (FULL TEXT)
URL: https://www.yourparty.uk/cec-results-full/
AUTHOR: Your Party
PUBLISHED: undated page (CEC election Feb 2026; includes later recalculation notes)
RETRIEVED: 2026-12-17 (UTC; retrieval run 2026-12-17T07:2x-07:4xZ, box retrieval)
TIER: P1-official
EXTRACTION: curl + HTML text extraction, full page
NOTES: Turnout baseline for comparison: 25,347 = 61.8% of verified members. Lists the 24 elected CEC members against which resignations can be tracked.
WINDOW: T4 addendum (evidence window 2026-12-03 to 2026-12-17; bridge items dated 2026-12-01/02 flagged in TIMELINE_T4_addendum.md)
----------------------------------------------------------------------

CEC Results | Your Party 

 Member login 

 About 

 FAQs 

 Democracy 

 A New Chapter 

 CEC 

 CEC Elections 

 CEC Reports 

 Documents 

 Nations 

 Cymru 

 Scotland 

 Get involved 

 Campaigns 

 Branches 

 Events 

 Donate 

 Join 

 Menu 

 Close 

 About 

 FAQs 

 Democracy 

 A New Chapter 

 CEC 

 CEC Elections 

 CEC Reports 

 Documents 

 Nations 

 Cymru 

 Scotland 

 Get involved 

 Campaigns 

 Branches 

 Events 

 Donate 

 Join 

 Results of the cec Election

 Below is the full results of the Your Party Central Executive Committee. 

 Turnout in the election was 25,347 
This is 61.8% of verified members.

Votes shown are weighted votes at the point each candidate was elected or eliminated.

 PUBLIC OFFICE HOLDERS 

 Elected 

 CORBYN, Jeremy       – 14784.0 

 SULTANA, Zarah       – 8242.2

 SMITH, Laura       – 4599.6 

 LEWIS, Grace       – 4173.6

 Not elected

 ADAM, Shockat      – 3971.6 

 LAVALETTE, Michael      – 2598.8 

 REA, Tony      – 647.1 

 FERNIE, Keith      – 413.4 

 NORTH WEST 

 Elected 

 GORST, Sam       – 913.3 

 ASPINALL, Dawn       – 898.0

 Not elected

 ALKHANSHALI, Haifa       – 622.1 

 BRADDOCK, Chloe       – 578.4

 AZAM, Mohammed      – 526.4

 MIAH, Piara       – 336.1 

 COOPER, Ron      – 279.7 

 AFZUL, Dr Amir      – 232.8 

 AIREY, Steve      – 194.0 

 CURTIS, Jenny       – 180.0

 BRENNAN, Sue       – 111.6

 NORTH EAST 

 Elected 

 DAVIS, Catherine       – 318.0 

 HAWKINS, Hannah       – 243.3 

 Not elected

 SPENCER, Ian      – 216.3 

 WALKER, Andy      – 187.6 

 HILL, Stuart      – 132.1 

 SUMMERSON, Alexandra       – 104.2 

 SHOKO, Myra       – 81.0 

 YORKSHIRE & THE HUMBER 

 Elected 

 MOSLEY, Monique       – 596.6 

 WILSON, Sophie       – 524.0 

 Not elected

 SALTMARSH, Chris      – 348.6 

 ALI, ARSHAD      – 305.7 

 DEANE, Martin      – 226.1 

 UDDIN, Ismail      – 199.5 

 ISLAM, Rashida       – 148.0 

 BOAL, Johanna       – 79.0 

 EAST OF ENGLAND  

 Elected 

 AHMED, Solma       – 497.9 

 RUST, Jo       – 454.0 

 Not elected

 TOBIN, June       – 427.1 

 LA TORRE, RICCARDO      – 313.1 

 MULQUIN, Michael      – 261.4 

 SETON, Scott      – 154.9 

 AKBAR, Waheed      – 146.5 

 ANWAR, Zarina       – 118.5

 BARTLETT, Jodie       – 101.6 

 WEST MIDLANDS 

 Sue Moffat withdrew after the results were counted due to family illness. The Returning Officer directed, in line with the election rules and standing orders, that the result be recalculated. Fadel Takrouri was elected alongside Megan Clarke. You can find the full STV recalculation here . 

 Elected 

 TAKROURI, Fadel      – 654.0

 CLARKE, Megan       – 638.5

 Not elected

 JONES, Graham       – 274.8

 FOX, Alex      – 222.4

 EAST MIDLANDS 

 Elected

 REGAN, Louise       – 561.0 

 KHAN, Riaz      – 446.1 

 Not elected

 KHAN, Anwarul      – 307.6 

 ROY, Anjona       – 259.0 

 SOUTH EAST 

 Elected 

 WIMBORNE-IDRISSI, Naomi       – 669.0 

 BELLINGHAM, Cassandra       – 658.0 

 Not elected 

 AUSTEN, Jessica       – 408.6 

 SHANLY, Max      – 354.2 

 SCHAN, Hilary       – 317.4 

 RYAN, Michelle       – 241.5 

 FLINTOFF, CRISPIN      – 214.3 

 BARKER, Hannah       – 199.0 

 LEWIS, Stephanie       – 158.0 

 ARMSTRONG, Ellen       – 98.0 

 MCLAREN, Pete      – 96.0 

 OSAKO, Jonathan      – 82.0 

 SOUTH WEST 

 Elected 

 WILLIAMS, Candi       – 560.0 

 FORBES, Jennifer       – 552.0 

 Not elected

 DEANS, Terry      – 339.6 

 PARKES, Carralyn       – 197.8 

 GAGE, Mark      – 166.8 

 BOWERS, Helen       – 163.4 

 HALL, Joe      – 149.1 

 BUSH, Stephen      – 118.7 

 OVEY, Siobhán       – 98.0 

 LONDON 

 Elected 

 MULLINGS, Melecia       – 1630.5 

 BEGUM, Noor Jahan       – 1313.0 

 Not elected

 MIRZA, Tahir      – 925.3

 ZARDOSHTI, Anahita       – 750.8 

 MUKHTAR, Muzzammil      – 601.8 

 CLEVERLEY, Michael      – 396.1 

 COULTAS, Valerie       – 336.6 

 CASHMAN, Ruth       – 261.5 

 SADUR, Khalid      – 177.2 

 PETHIYAGODA, Kadira      – 154.3 

 GILL, Raj      – 76.7 

 WALES  

 Elected 

 DONNELLAN, Maria       – 567.0

 Not elected

 BAILEY, Elizabeth       – 289.0 

 HAGERTY, Sue       – 225.0 

 O’NEILL, Martin      – 162.0 

 SCOTLAND 

 Following the resignation of Niall Christie in April 2026, the CEC voted on whether to hold a by-election to replace him or recalculate the results of the most recent election without Niall, in line with the standing orders. The CEC voted to recalculate. Jim Monaghan was elected. You can find the full STV recalculation here 

 Elected 

 MONAGHAN, Jim      – 732.0 

 Not elected

 DRUMMOND, Ian      – 599.0

 Footer

 Promoted by Your Party, The Atrium 89-93 Fonthill Road, 
London, N4 3 JH

 Privacy policy 

 Cookie policy

=== FILE: sources/21_yp_official_x_posts_2026-12-03_16_EXTRACT.txt ===
SOURCE-ID: YP-21
TITLE: @thisisyourparty official X posts on the vote, name and result, 3-16 Dec 2026 (verbatim)
URL: https://x.com/thisisyourparty
AUTHOR: Your Party (official X account)
PUBLISHED: 2026-12-03 to 2026-12-16
RETRIEVED: 2026-12-17 (UTC; retrieval run 2026-12-17T07:2x-07:4xZ, box retrieval)
TIER: P1-official
EXTRACTION: X API full-archive search (connector), verbatim post text, keyword filter disclosed in file TYPOGRAPHY: Typography: em dashes (U+2014) in source text rendered as ' - ' per house style; raw capture retained unaltered under raw_captures/ with its own hash.
NOTES: Includes 2026-12-03 'We have listened on the name' post and 2026-12-15 result posts. Retweets of Yes messages alleged in YP-30 are not captured here (retweets excluded; any deleted posts not retrievable).
WINDOW: T4 addendum (evidence window 2026-12-03 to 2026-12-17; bridge items dated 2026-12-01/02 flagged in TIMELINE_T4_addendum.md)
----------------------------------------------------------------------

SELECTION RULE: all original posts (retweets excluded) by @thisisyourparty returned by X full-archive search for 2026-12-02T13:00Z to 2026-12-17T07:00Z (59 posts across 4 pages; search may not be exhaustive), filtered to those whose text matches vote|ballot|name|Alternative|leader|reset|chapter|CEC|consult|undertak|feedback|policy conference|motions. 45 posts retained. Unfiltered JSON is in raw_captures/. Times are UTC as returned by X.

[2026-12-03T19:53:50.000Z] https://x.com/thisisyourparty/status/2128578474587939157
Your Party members are writing the next chapter.

A national policy conference in May 2027. A members’ consultation on campaigns. A decision on leadership.

We have listened on the name: no change without a further consultation and decision by members. https://t.co/4mqhWjvi4b

[2026-12-04T10:17:47.000Z] https://x.com/thisisyourparty/status/2128795896691282269
We are unapologetically socialist and we are not going anywhere.

Rent controls. Council homes. Public ownership. Taxes on the rich. Peace not war. Members vote on policy, campaigns and leadership until 11.59pm on 14 December.

The rich have plenty of parties. This one is yours.

[2026-12-04T16:29:57.000Z] https://x.com/thisisyourparty/status/2128889553650102356
Socialist policies written by members, for a better life for all

Renters, workers, carers and campaigners, not lobbyists. A national policy conference in May 2027. Six policy areas. Motions submitted by members

It starts with a Yes vote by 11.59pm on 14 December. Members decide https://t.co/AjcUcMuues

[2026-12-04T21:33:51.000Z] https://x.com/thisisyourparty/status/2128966033369121251
A blank sheet of paper. That is where our policies begin.

Members fill it: peace not war, a more equal society, public ownership, planet before profit, homes for all, stronger communities.

It starts with this vote. Closes 11.59pm, Monday 14 December.
https://t.co/sUvL5eHhoK

[2026-12-05T08:42:15.000Z] https://x.com/thisisyourparty/status/2129134243188277566
They use socialism as an insult. Your Party uses it as a promise.

Nobody left without a home. Nobody left behind. Public ownership. Planet before profit. Peace not war. Members vote on policy, campaigns and leadership until 11.59pm on 14 December.

A promise we intend to keep.

[2026-12-05T09:10:28.000Z] https://x.com/thisisyourparty/status/2129141343951921514
The powerful use socialism as an insult. Your Party uses it as a promise.

Nobody left without a home. Nobody left behind. Public ownership. Planet before profit. Peace not war. Members vote on policy, campaigns and leadership until 11.59pm 14 December.

A promise we will to keep

[2026-12-05T09:41:07.000Z] https://x.com/thisisyourparty/status/2129149055758401991
The powerful use socialism as an insult. Your Party uses it as a promise.

Nobody left without a home. Nobody left behind. Public ownership. Planet before profit. Peace not war. Members vote on policy, campaigns and leadership until 11.59pm on 14 December.

A promise we will keep

[2026-12-05T12:06:51.000Z] https://x.com/thisisyourparty/status/2129185732338286923
A promise needs a plan. This is ours.

A Yes vote opens an online portal for members’ motions. Those motions go to a national policy conference in May 2027. Members decide what we stand for.

Read the package and vote by 11.59pm, Monday 14 December.
https://t.co/sUvL5eHPei

[2026-12-06T14:19:30.000Z] https://x.com/thisisyourparty/status/2129581502279151864
We are socialists and we are done asking permission.

Build the homes. Tax the rich. Take back the power. Protect the planet. End the wars. Members vote on policy, campaigns and leadership until 11.59pm on 14 December.

The powerful have their billionaires. You are the many.

[2026-12-06T14:23:10.000Z] https://x.com/thisisyourparty/status/2129582425114341565
We are socialists and we are done asking permission.

Build the homes. Tax the rich. Take back the power. Protect the planet. End the wars. Your Party members vote on policy, campaigns and leadership until 11.59pm, 14 Dec.

The powerful have their billionaires. You are the many.

[2026-12-06T16:54:44.000Z] https://x.com/thisisyourparty/status/2129620569192870351
One member, one vote. One package.

Yes means:

• Member motions and a policy conference in May 2027
• Consultation on campaigns
• An elected leader by Autumn 2027

The name: no change without a further decision by members

Vote by 11.59pm, 14 December:
https://t.co/sUvL5eHPei

[2026-12-08T10:39:00.000Z] https://x.com/thisisyourparty/status/2130250788828270697
Class war is real. The rich are waging it, and so far they are winning.

Rents raised. Services cut. Rivers polluted. Your Party is on the side of the working class. Members vote on policy, campaigns and leadership until 11.59pm, 14 Dec.

The rich are few. You are many. Join us

[2026-12-08T13:02:48.000Z] https://x.com/thisisyourparty/status/2130286975701733403
Nobody is coming to save the working class except the working class.

A Yes vote lets Your Party members write the policy: motions in six areas, then a national conference in May 2027.

Read what is on the ballot. Voting closes 11.59pm, Monday 14 Dec.

https://t.co/4DWJUAUoZL

[2026-12-08T19:27:49.000Z] https://x.com/thisisyourparty/status/2130383866951057649
The political elite, big business and billionaire media want you divided and silent.

Tonight, 8pm: Jeremy Corbyn and Your Party members will be neither. A New Chapter: Rent controls. Public ownership. Peace not war.

Capitalism cannot be fixed. It can only be ended. By you.

[2026-12-08T19:33:17.000Z] https://x.com/thisisyourparty/status/2130385245845303683
The political elite, big business and billionaire media need you divided and silent.

Tonight, 8pm: Jeremy Corbyn and Your Party members will be neither. A New Chapter: Rent controls. Public ownership. Peace not war.

Capitalism cannot be fixed. It can only be ended. By you.

[2026-12-08T19:57:50.000Z] https://x.com/thisisyourparty/status/2130391420607615054
The working class built everything. It is time we ran everything.

We are socialists. A Yes vote means our members write the policy, shape the campaigns and elect the leader. Voting closes 11.59pm, Monday 14 Dec.

Read the ballot. Then make history: https://t.co/sUvL5eHPei

[2026-12-09T18:25:39.000Z] https://x.com/thisisyourparty/status/2130730612310921327
There is always money for war. Never for the hospital, the school or the home.

Peace not war is one of our six core policy areas to bring about a better life for all. No policy is written yet. Socialists write it - if members vote for it!

They fund bombs. What would you fund? https://t.co/ZkH3q6whqO

[2026-12-10T07:25:29.000Z] https://x.com/thisisyourparty/status/2130926862369219039
Members are voting now on whether to open all six policy areas to proposals, with a national policy conference in May 2027 to decide them.

Voting closes 11.59pm, Monday 14 December.

Read the plan: https://t.co/sUvL5eHPei

[2026-12-10T10:14:33.000Z] https://x.com/thisisyourparty/status/2130969410772885580
Nobody gets rich by working harder than a nurse. They get rich by owning what we all need. 

A more equal society: one of our six core policy areas. We start with a blank sheet of paper. Socialists will fill it - if members vote for it!

The rich wrote the rules. Now write ours. https://t.co/Dfeo8epDBL

[2026-12-10T11:44:13.000Z] https://x.com/thisisyourparty/status/2130991973808964075
The blank sheet is real. If the vote passes, members propose policies under each of the six areas, and a national policy conference in May 2027 decides which are adopted.

Voting closes 11.59pm, Monday 14 December.

Read the plan: https://t.co/sUvL5eHhoK

[2026-12-10T13:08:46.000Z] https://x.com/thisisyourparty/status/2131013255103750554
"In two years' time I want us to be known for our flagship policies on things like water, war and wealth. This is a package that can do that."

Your Party Chair Jenn Forbes explains why the party's Central Executive Committee has put a vote to members on resetting the party. https://t.co/FmwBmwBf1t

[2026-12-10T13:14:15.000Z] https://x.com/thisisyourparty/status/2131014631715991644
Voting remains LIVE for Your Party members until Monday. Vote here:

https://t.co/71qbEGRzY0

[2026-12-11T12:20:43.000Z] https://x.com/thisisyourparty/status/2131363549087760555
You vote for MPs. Nobody lets you vote on who owns your water.

Take back the power: one of six core policy areas. A heading, not a policy. Members vote to accept or reject it. The socialist policy is yours to write.

Democracy should mean we vote on public ownership too https://t.co/bwgHbzO3R4

[2026-12-11T13:12:33.000Z] https://x.com/thisisyourparty/status/2131376591423086679
That democracy starts in our own party. If the members’ vote passes, our socialist members propose policies under all six areas, and a national policy conference in May 2027 decides.

Voting closes 11.59pm, Monday 14 December.

Read the plan: https://t.co/sUvL5eHPei

[2026-12-11T15:34:14.000Z] https://x.com/thisisyourparty/status/2131412249180852322
If you're a Your Party member, vote here:

https://t.co/71qbEGRzY0

[2026-12-11T15:34:14.000Z] https://x.com/thisisyourparty/status/2131412246891020347
"We can mobilise and excite communities when we work together to achieve a sense of unity and purpose in Your Party. Please support it." - Jeremy Corbyn

🗳️ Your Party members: VOTE on whether to reset the party for a new chapter!

Voting is live until Monday. Link below👇 https://t.co/R8uPRcmzJe

[2026-12-12T10:43:06.000Z] https://x.com/thisisyourparty/status/2131701368758894802
How we write ours: if the members’ vote passes, our socialist members bring motions under all six areas, and a national policy conference in May 2027 decides which become policy.

Voting closes 11.59pm, Monday 14 December.

Read the plan: https://t.co/sUvL5eHhoK

[2026-12-12T16:28:46.000Z] https://x.com/thisisyourparty/status/2131788359290991089
A home is a human right. Britain treats it as someone else’s investment.

Homes for all: one of our six core policy areas. Rent controls? Council homes? Our socialist members vote first. Then they write the answer.

Landlords have had their say. Now have yours https://t.co/EcRbxkVymu

[2026-12-12T17:20:13.000Z] https://x.com/thisisyourparty/status/2131801306725601749
How Your Party members have their say: if the vote passes, a motions portal opens under all six areas, and a national policy conference in May 2027 adopts the policies members propose.

Voting closes 11.59pm, Monday 14 December.

Read the plan: https://t.co/sUvL5eHhoK

[2026-12-13T09:20:58.000Z] https://x.com/thisisyourparty/status/2132043088315187516
Our first policies will be seen as our flagships, so our socialist members choose them. If their vote passes, they bring motions under all six areas to a national policy conference in May 2027.

Voting closes 11.59pm, Monday 14 December.

Read the plan: https://t.co/sUvL5eHPei

[2026-12-13T13:16:42.000Z] https://x.com/thisisyourparty/status/2132102411338780740
Nobody knows the issues a community faces better than those who live in it.

So, part of the package Your Party members are voting on is a national consultation on our campaigning priorities.

Tell us the issues &amp; why they matter. Then let's get campaigning!

Vote closes Monday. https://t.co/hu2W34xN4H

[2026-12-13T13:18:22.000Z] https://x.com/thisisyourparty/status/2132102833680113872
How it would work: if members accept the proposal, the consultation will open as part of the reset. Members’ suggestions will produce a shortlist of campaigning priorities.

Voting closes 11.59pm, Monday 14 December.

Vote now: https://t.co/71qbEGS7Ny

[2026-12-13T16:50:15.000Z] https://x.com/thisisyourparty/status/2132156156453785764
Your Party members: cast your ballots by 23:59 Monday here: https://t.co/71qbEGRzY0

[2026-12-13T16:50:15.000Z] https://x.com/thisisyourparty/status/2132156154125902171
‼️ Not long left to vote! 

Your Party members have until midnight Monday to vote on whether to reset the party for a new chapter. 🗳️

Your vote matters! Link below 👇 https://t.co/IRDheQw4b5

[2026-12-14T07:00:02.000Z] https://x.com/thisisyourparty/status/2132370009364062599
Your Party members can vote until 23:59 here: https://t.co/71qbEGRzY0

[2026-12-14T07:00:02.000Z] https://x.com/thisisyourparty/status/2132370008986554643
💥 Last day to vote! 💥

Watch Jeremy Corbyn explain why it’s important for Your Party members to vote on the proposal to reset the party.

The vote closes TONIGHT at midnight! Cast your ballot! 🗳️👇 https://t.co/A8nWoGwb1C

[2026-12-14T09:38:30.000Z] https://x.com/thisisyourparty/status/2132409891142967804
One leader, or many?

Your Party members are voting on a package that would switch us to an elected leader, or keep the current collective leadership model.

Not decided at the top. Members decide.

Voting closes Monday night! Link below👇 https://t.co/2zsPLnQkjd

[2026-12-14T09:38:31.000Z] https://x.com/thisisyourparty/status/2132409895416701337
Your Party’s CEC is proposing to end its own role as the collective leadership of the party, in favour of an elected leader. The CEC would remain the executive.

A leader would be elected at the next full CEC elections, slated for Autumn 2027.

Vote now: https://t.co/71qbEGRzY0

[2026-12-14T17:45:30.000Z] https://x.com/thisisyourparty/status/2132532444754555181
At midnight tonight, the vote closes.

Six policy areas. A campaigns consultation. How we are led.

One package, put to Your Party members to accept or reject.

Not decided at the top. Decided by you. Link below👇 https://t.co/6JfiiLx6Gq

[2026-12-14T17:48:54.000Z] https://x.com/thisisyourparty/status/2132533301906911700
Voting closes at 11.59pm tonight, Monday 14 December. Members only.

One question: do you support this package to reset the party?

Read the plan and vote: https://t.co/71qbEGS7Ny

[2026-12-14T21:28:38.000Z] https://x.com/thisisyourparty/status/2132588601229877529
Less than 3 Hours left. Not days.

Your Party members are voting on policy, campaigns and leadership. If you are a member and have not voted, your say runs out at midnight.

Decided by members, or decided without you. Link below👇 https://t.co/6THKH4HRpj

[2026-12-14T23:46:47.000Z] https://x.com/thisisyourparty/status/2132623367878455579
Britain holds 10 of the world’s 17 remaining colonies.

Today is the UN’s International Day Against Colonialism in All Its Forms and Manifestations. 116 countries created it. The US and Israel voted no. A Labour government abstained. 

A Labour government still holds all 10.

[2026-12-15T10:38:09.000Z] https://x.com/thisisyourparty/status/2132787287025168501
The result is in...

77% of Your Party members who voted said YES to the proposal to reset the party! 23% voted NO. 

A new chapter for the party is beginning!

A huge thank you to all who voted. https://t.co/zIf6k2t7Lc

[2026-12-15T10:38:10.000Z] https://x.com/thisisyourparty/status/2132787290946638234
Your Party will now move ahead with a policy conference, a campaigns consultation, and move towards an elected leader.

Members can view the results on our website: https://t.co/siLUX4KeVj https://t.co/sjZsv1b7xV

[2026-12-15T19:53:58.000Z] https://x.com/thisisyourparty/status/2132927162944815127
Your Party members have voted Yes to holding elections next year for a party leader - a switch from the current collective leadership.

Members want a national figurehead to maximise the party’s impact.


=== FILE: sources/22_sultana_x_statement_leaving_2026-12-11_TRANSCRIPT.txt ===
SOURCE-ID: YP-22
TITLE: Zarah Sultana: statement on leaving Your Party (X post, three images, transcribed)
URL: https://x.com/zarahsultana/status/2131442333484827008
AUTHOR: Zarah Sultana MP
PUBLISHED: 2026-12-11T17:33:47Z
RETRIEVED: 2026-12-17 (UTC; retrieval run 2026-12-17T07:2x-07:4xZ, box retrieval)
TIER: P2-witness-opposition
EXTRACTION: X API post lookup (connector); image text transcribed by eye; images hashed in raw_captures/
NOTES: Primary statement for the resignation date (11 Dec 2026). Officer Group named as Corbyn, Forbes, Aspinall, Regan, Bellingham. Claims are allegations (see marker in file).
WINDOW: T4 addendum (evidence window 2026-12-03 to 2026-12-17; bridge items dated 2026-12-01/02 flagged in TIMELINE_T4_addendum.md)
----------------------------------------------------------------------

TRANSCRIPTION of the three images attached to https://x.com/zarahsultana/status/2131442333484827008 (post text: "My statement on leaving Your Party:"), posted 2026-12-11T17:33:47Z. Images: pbs.twimg.com/media/HZRnfyUXQAAoUFX.jpg, HZRnfyOWsAAIxkM.jpg, HZRnfymXQAAn6aP.jpg (raw image files and hashes in raw_captures/). Transcribed by eye from the images on 2026-12-17; check against the images before quoting.

[Image 1/3]
On 30 November 2026, the first day of my maternity leave, I received a letter from Howe & Co, solicitors acting on behalf of Your Party's Officer Group: Jeremy Corbyn MP, Jennifer Forbes, Dawn Aspinall, Louise Regan and Cassi Bellingham. It formally objected to the closing down of MOU Operations Ltd at Companies House, a step we had already agreed. This has happened when I am weeks away from giving birth, despite the fact that my responsibilities at MOU have been discharged and all funds held by the company have been transferred to Your Party.

In July 2025, I left the Labour Party after 14 years to lead the co-founding process of Your Party with Jeremy Corbyn MP, following a unanimous vote by the project's organising committee. I was a director of Your Party UK Ltd from the day it was incorporated, on 31 July 2025. My aim was to help build a working-class socialist party: one rooted in member democracy, accountability and financial transparency.

Before Your Party had a bank account of its own, money given by members and supporters was held on trust by a company, MOU Operations Ltd, in the account the party itself had designated. This included the fees paid when membership opened. Your Party subsequently told those who had joined, "be assured you are a member". Every pound was held for the party and its members.

In autumn 2025, MOU's then-directors offered to hand the company to Your Party, together with its funds and liabilities. They warned that the alternative was to wind the company up, which would take months and put members' and supporters' funds at risk. No-one in the leadership was willing to take on that responsibility. On 29 October 2025, despite being told that others would also help, I stepped in alone. I became MOU's sole director so that members' money would reach the party and not be swallowed by any administrative process. That, I did, assisting Your Party for thirteen months on this matter.

This was done by agreement. On 17 June 2026, at a meeting between Jeremy Corbyn MP and me, convened by John McDonnell MP, we agreed the process for transferring the remaining funds to Your Party and then closing MOU down. MOU was no longer needed, as Your Party now had its own facilities to manage members' funds. On 28 September 2026, the final funds were transferred. Your Party has received more than £1.3 million from MOU. Its own solicitors have acknowledged in writing that the sums held in the MOU account were transferred to the party. That account now stands at nil.

[Image 2/3]
I believed this matter had been resolved by agreement. No-one raised any questions with me before the letter of 30 November 2026 was sent. Their objection raised queries about the administrative and legal costs incurred by the company, which had already been recorded in its filed accounts. Any query could have been raised with me directly and resolved without further legal action.

Instead, in my view, this needless legal correspondence is deliberate. It continues a pattern of vindictive and harassing treatment that I have had to endure. Its practical effect is to personally control me and keep me bound as the sole director of a dormant company, with its continuing statutory obligations, for an indefinite period. To do this despite having agreed to the contrary, when all funds have been transferred and knowing that I am shortly to give birth, is disgraceful. The objection is vexatious and unjustified. It should be withdrawn immediately.

The past year and a half has been the worst period of my life. I have been subjected to smears, hostile media briefings and character assassination - all of it baseless, defamatory and untrue. I should be beginning my maternity leave looking forward to the arrival of my first child. Instead, I am continuing to deal with treatment that has caused me distress and harm throughout my pregnancy. At times, I have felt as though I am being held hostage by a process I entered in good faith, with genuine hope and belief in what we could build together.

The democratic principles we set out to champion have been undermined, while the transparency and accountability members deserve have been conspicuously absent. Members deserve to know how the millions of pounds entrusted to Your Party have been spent, how many staff have been employed and how decisions about the party's finances have been made. I wanted to help build a party in which members were in control, not MPs or unelected bureaucrats; where leadership was accountable and members had a meaningful say in the party's direction. Unfortunately, that basic ambition has not materialised.

This was never a disagreement about personalities. It was about the kind of party we wanted to build and who would control it.

[Image 3/3]
I am leaving Your Party. I do so with profound sadness, but also with the conviction that I cannot continue to subject myself to this treatment. I hope to put this dark chapter behind me, focus on my constituents and my family, and move forward with my life.

The hope of building a genuinely democratic, transparent, working-class socialist party was real. It deserved so much better. I am deeply sorry that the project has come to this, but I have never lost sight of what we set out to build or why it mattered.

I will always speak truth to power, whoever holds it and whatever form it takes. I will not be bullied, intimidated or silenced. Leaving Your Party does not mean abandoning the struggle. I remain committed to fighting for socialism and anti-Zionism, standing with Palestine and all oppressed peoples, defending the most vulnerable in society against cruel cuts and on picket lines with workers in struggle.

The need for a mass working-class movement and a genuine socialist alternative has never been greater. That fight is bigger than any political party, and I will continue to play my part in it, in whatever capacity I can.

Solidarity, always.

ZARAH SULTANA MP
MP for Coventry South

[ALLEGATION] Every factual claim against the Officers' Group in this statement is the author's account. Your Party "rejects" it (YP-27, YP-28, YP-29); a party spokesperson cites "regulatory and reporting obligations" (YP-27). Not independently verified.


=== FILE: sources/23_yp_cymru_isg_x_statement_2026-12-12_TRANSCRIPT.txt ===
SOURCE-ID: YP-23
TITLE: Your Party Cymru Interim Steering Group statement on the Wales consultation (X post, two images, transcribed)
URL: https://x.com/YourPartyCymru/status/2131797510351978674
AUTHOR: Your Party Cymru Interim Steering Group
PUBLISHED: 2026-12-12T17:05:08Z
RETRIEVED: 2026-12-17 (UTC; retrieval run 2026-12-17T07:2x-07:4xZ, box retrieval)
TIER: P1-official (Cymru ISG; sub-national party organ, position adverse to UK framing)
EXTRACTION: X API post lookup (connector); image text transcribed by eye
NOTES: Cymru to decide its own national structure and leadership model in separate all-member votes; 3-month consultation announced via repost of @Maria4CEC4Cymru (handle suggests the Wales CEC member listed in YP-20; identity not verified).
WINDOW: T4 addendum (evidence window 2026-12-03 to 2026-12-17; bridge items dated 2026-12-01/02 flagged in TIMELINE_T4_addendum.md)
----------------------------------------------------------------------

TRANSCRIPTION of the two images attached to https://x.com/YourPartyCymru/status/2131797510351978674 (post text: "Statement from Your Party Cymru #YourParty #YourPartyCymru"), posted 2026-12-12T17:05:08Z. Image 1 is Welsh, image 2 is English. Raw images hashed in raw_captures/. Transcribed by eye 2026-12-17.

[Image 2, English]
YOUR PARTY CYMRU
FROM THE INTERIM STEERING GROUP OF YOUR PARTY CYMRU
Some material now circulating describes the Wales consultation as covering 'local' structures only. That is not correct.
Wales is a nation with our own parliament, the Senedd, our own language and our own reserved section of the Your Party constitution.
In Cymru, members will be consulted on our national structure and will decide our leadership model for our self-determined nation. We will decide each question in a separate all-member vote.
Under the Cymru Standing Orders, our founding documents can only be changed through Cymru conference or a binding all-Wales vote.
We are Cymru.
We are Your Party.
12 December 2026

[Image 1, Welsh, heading only]
GAN GRŴP LLYWIO DROS DRO YOUR PARTY CYMRU
Mae deunydd sy'n cylchredeg nawr yn dweud mai strwythurau 'lleol' yn unig sydd dan sylw yn ymgynghoriad Cymru. Dydy hynny ddim yn gywir.
(Body text parallels the English version; dated 12 Rhagfyr 2026.)

[Linked post reposted by @YourPartyCymru at 2026-12-12T17:05:26Z]
@Maria4CEC4Cymru, 2026-12-12T17:01:52Z, https://x.com/Maria4CEC4Cymru/status/2131796692227735945 :
"@YourPartyCymru will be opening our 3 month consultation on our national structure and options for our leadership model. Full details shortly" (two images attached, not transcribed; GAPS_T4 T4-G7).

NOTE: This statement does not itself mention the 1 Dec constitutional challenge under referendum rule 8.2; that challenge is reported only in YP-30, YP-31 and YP-32 (original not located: GAPS_T4 T4-G6).


=== FILE: sources/24_morningstar_name_change_paused_2026-12-09_EXTRACT.txt ===
SOURCE-ID: YP-24
TITLE: Your Party pauses name change to The Alternative (extracts)
URL: https://morningstaronline.co.uk/article/your-party-pauses-name-change
AUTHOR: Morning Star
PUBLISHED: 2026-12-09
RETRIEVED: 2026-12-17 (UTC; retrieval run 2026-12-17T07:2x-07:4xZ, box retrieval)
TIER: S-secondary
EXTRACTION: web reader, full text retrieved; load-bearing paragraphs copied verbatim to this file
NOTES: Reports name change 'paused pending further consultations'; describes parliamentary group as 'two-strong' on 9 Dec.
WINDOW: T4 addendum (evidence window 2026-12-03 to 2026-12-17; bridge items dated 2026-12-01/02 flagged in TIMELINE_T4_addendum.md)
----------------------------------------------------------------------

EXTRACT STATUS: selected paragraphs verbatim from the full article (retrieved complete via web reader 2026-12-17; full reader text retained in raw_captures/). Typography: em dashes (U+2014) in source text rendered as ' - ' per house style; raw capture retained unaltered under raw_captures/ with its own hash.

Politics / 9 December 2026 Your Party pauses name change to The Alternative

YOUR PARTY has suspended its attempt to rebrand in the midst of a vote on a name-change.

The 50,000 members of the troubled left party had been asked to approve a name switch to The Alternative in a ballot also seeking backing for constitutional changes.

But the new name  -  no alternatives to Alternative were offered  -  has been paused pending further consultations with members.

There appears to have been some backlash within the party both to the name, which is mainly associated with the far-right AfD in Germany  -  and to what is perceived as the high-handed way it was to be imposed.

The vote on other issues, including holding a policy-making conference next year and moving to a single-leadership model, presumed to be tailored for Jeremy Corbyn, will still go ahead, with results due next week.

Mr Corbyn is presently the leader of the party’s two-strong parliamentary group, with the divided and under-strength executive as the collective leadership.


=== FILE: sources/25_morningstar_reset_result_2026-12-15_EXTRACT.txt ===
SOURCE-ID: YP-25
TITLE: You Party [sic] members back party reset after troubled 18 months (extracts)
URL: https://morningstaronline.co.uk/article/your-party
AUTHOR: Morning Star
PUBLISHED: 2026-12-15
RETRIEVED: 2026-12-17 (UTC; retrieval run 2026-12-17T07:2x-07:4xZ, box retrieval)
TIER: S-secondary
EXTRACTION: web reader, full text retrieved; load-bearing paragraphs copied verbatim to this file
NOTES: Corbyn 'now its sole MP'; Williams and Mullings resigned; 'Only 11 of the 24 elected executive members now remain in post' [UNVERIFIED count]; 'about 16,000' voted is the paper's own arithmetic on a claimed 50,000 membership [DERIVED, not a party figure].
WINDOW: T4 addendum (evidence window 2026-12-03 to 2026-12-17; bridge items dated 2026-12-01/02 flagged in TIMELINE_T4_addendum.md)
----------------------------------------------------------------------

EXTRACT STATUS: selected paragraphs verbatim from the full article (retrieved complete via web reader 2026-12-17; full reader text retained in raw_captures/). Typography: em dashes (U+2014) in source text rendered as ' - ' per house style; raw capture retained unaltered under raw_captures/ with its own hash.

Politics / 15 December 2026 You Party members back party reset after troubled 18 months

YOUR Party members have voted to back a package of changes aimed at resetting the party after a troubled 18 months.

More than 77 per cent of members supported measures including replacing the party’s collective leadership with a single leader, who will be elected next year, it was announced.

Although no voting figures were released, turnout was 32 per cent. Based on the party’s claimed membership of 50,000, this would suggest that about 16,000 members voted.

The approved measures include holding a policy conference next May, the first since the party’s founding conference a year ago.

A proposal to change the party’s name to Alternative was dropped following a backlash from members over the potential for confusion with Germany’s neo-fascist AfD.

Jeremy Corbyn is the party’s parliamentary leader and now its sole MP, following the resignation of Zarah Sultana last week.

Two further executive members have since resigned. Candi Williams and Mel Mullings alleged undemocratic conduct and indifference to racism within the party.

Only 11 of the 24 elected executive members now remain in post.


=== FILE: sources/26_morningstar_corbyn_hails_vote_2026-12-16_EXTRACT.txt ===
SOURCE-ID: YP-26
TITLE: Corbyn hails Your Party vote (extracts)
URL: https://morningstaronline.co.uk/article/corbyn-hails-your-party-vote
AUTHOR: Morning Star
PUBLISHED: 2026-12-16
RETRIEVED: 2026-12-17 (UTC; retrieval run 2026-12-17T07:2x-07:4xZ, box retrieval)
TIER: S-secondary
EXTRACTION: web reader, full text retrieved; load-bearing paragraphs copied verbatim to this file
NOTES: Corbyn statement quoted ('Today, a new chapter begins'); original statement not located on X (GAPS_T4 T4-G8). 'No figures have been released.'
WINDOW: T4 addendum (evidence window 2026-12-03 to 2026-12-17; bridge items dated 2026-12-01/02 flagged in TIMELINE_T4_addendum.md)
----------------------------------------------------------------------

EXTRACT STATUS: selected paragraphs verbatim from the full article (retrieved complete via web reader 2026-12-17; full reader text retained in raw_captures/). Typography: em dashes (U+2014) in source text rendered as ' - ' per house style; raw capture retained unaltered under raw_captures/ with its own hash.

Politics / 16 December 2026 Corbyn hails Your Party vote

JEREMY CORBYN has hailed a members’ vote in favour of a package of reset measures as opening a “new chapter” in the history of Your Party.

In a statement issued after the party reported that 77 per cent of voting members had backed the changes, including the election of a sole leader, Mr Corbyn said: “Today, a new chapter begins. Let’s write it, together.

Mr Corbyn urged people to join the party.

The changes agreed include holding a policy conference next May, but a proposed change of name has been deferred for further consultation.

A party spokesperson added that Your Party now had “a chance for a fresh start” by moving “forward with an elected leader as a national figurehead, and a more collaborative, less factional executive.”

“The need for an explicitly socialist party that puts campaigning and organising at the heart of everything it does is as great as ever.”

The turnout in the ballot was just under a third of “eligible members.” The party claims 50,000 members in total, but the number eligible to vote may have been smaller. No figures have been released.


=== FILE: sources/27_guardian_sultana_quits_2026-12-12_EXTRACT.txt ===
SOURCE-ID: YP-27
TITLE: Zarah Sultana quits Your Party after accusing its leaders of 'bullying' (extracts)
URL: https://www.theguardian.com/politics/2026/dec/12/zarah-sultana-quits-your-party-after-accusing-its-leaders-of-bullying
AUTHOR: Helena Horton / The Guardian
PUBLISHED: 2026-12-12 06.43 EST
RETRIEVED: 2026-12-17 (UTC; retrieval run 2026-12-17T07:2x-07:4xZ, box retrieval)
TIER: S-secondary
EXTRACTION: web reader, full text retrieved; load-bearing paragraphs copied verbatim to this file
NOTES: Party response: rejects claims; 'regulatory and reporting obligations'. Corbyn 'rejects any categorisation of vindictive behaviour' (sources).
WINDOW: T4 addendum (evidence window 2026-12-03 to 2026-12-17; bridge items dated 2026-12-01/02 flagged in TIMELINE_T4_addendum.md)
----------------------------------------------------------------------

EXTRACT STATUS: selected paragraphs verbatim from the full article (retrieved complete via web reader 2026-12-17; full reader text retained in raw_captures/). Typography: em dashes (U+2014) in source text rendered as ' - ' per house style; raw capture retained unaltered under raw_captures/ with its own hash.

Sat 12 Dec 2026 06.43 EST

Zarah Sultana has quit Your Party after accusing its leaders of “bullying, intimidating and silencing” her, as well as sending her legal correspondence on the first day of her maternity leave.

She has become the third party member to resign after two of five Independent Alliance MPs – who had won urban, formerly Labour seats on Gaza-focused platforms – quit the party because of “persistent infighting and a struggle for power”.

In a lengthy statement posted on social media, she accused Corbyn and the other leaders of Your Party of “vindictive and harassing treatment”. She claimed this was related to a dormant company made to hold members’ fees when it launched in 2025.

“To do this despite having agreed to the contrary, when all funds have been transferred and knowing that I am shortly to give birth, is disgraceful,” she said. Sultana claimed she received a letter from solicitors on 30 November, the first day of her maternity leave, from Your Party’s office group, which objected to the closure of the company.

Your Party has rejected these claims and said it is acting within its legal and regulatory obligations. A source close to the party said: “It’s always someone else’s fault.”

A Your Party spokesperson said: “First of all, we wish Zarah and her family well for the future. Since September 2025, Your Party has engaged in good-faith attempts to resolve complex financial and data issues related to MoU Ltd, following the launch of an unauthorised membership portal.

“As a political party, we have regulatory and reporting obligations, which we are legally bound to fulfil. Our goal has always been to resolve these outstanding issues and meet our legal obligations, as our members would expect.”

It is understood that Corbyn rejects any categorisation of vindictive behaviour, and sources said he did not speak publicly about Sultana so would not be making a statement.


=== FILE: sources/28_bbc_sultana_quits_2026-12-11_EXTRACT.txt ===
SOURCE-ID: YP-28
TITLE: MP Sultana quits Your Party she founded with Corbyn (extracts)
URL: https://www.bbc.co.uk/news/articles/cq2e8l7mvkelo
AUTHOR: Jenny Sneesby / BBC News
PUBLISHED: 2026-12-11
RETRIEVED: 2026-12-17 (UTC; retrieval run 2026-12-17T07:2x-07:4xZ, box retrieval)
TIER: S-secondary
EXTRACTION: web reader, full text retrieved; load-bearing paragraphs copied verbatim to this file
NOTES: Dates the X statement to Friday 11 Dec; party rejects her account.
WINDOW: T4 addendum (evidence window 2026-12-03 to 2026-12-17; bridge items dated 2026-12-01/02 flagged in TIMELINE_T4_addendum.md)
----------------------------------------------------------------------

EXTRACT STATUS: selected paragraphs verbatim from the full article (retrieved complete via web reader 2026-12-17; full reader text retained in raw_captures/). Typography: em dashes (U+2014) in source text rendered as ' - ' per house style; raw capture retained unaltered under raw_captures/ with its own hash.

11 December 2026

Zarah Sultana has quit Your Party, the left-wing political party she co-founded with Jeremy Corbyn.

On Friday, Sultana wrote on X that she had been "subjected to smears, hostile media briefings and character assassination". It is understood that Your Party rejects Sultana's account of events.

Former Labour Party leader Corbyn has apparently not commented on Sultana's resignation.

In September, Your Party announced it had opened its 50th local branch and had plans to open 50 more.


=== FILE: sources/29_independent_sultana_leaves_2026-12-11_EXTRACT.txt ===
SOURCE-ID: YP-29
TITLE: Zarah Sultana leaves Your Party as she hits out at 'vindictive and harassing treatment' (extracts)
URL: https://www.independent.co.uk/news/uk/politics/zarah-sultana-your-party-row-jeremy-corbyn-b3101354.html
AUTHOR: Nicole Wootton-Cane / The Independent
PUBLISHED: 2026-12-11 22:10 GMT
RETRIEVED: 2026-12-17 (UTC; retrieval run 2026-12-17T07:2x-07:4xZ, box retrieval)
TIER: S-secondary
EXTRACTION: web reader, full text retrieved; load-bearing paragraphs copied verbatim to this file
NOTES: Corroborates date and content of YP-22.
WINDOW: T4 addendum (evidence window 2026-12-03 to 2026-12-17; bridge items dated 2026-12-01/02 flagged in TIMELINE_T4_addendum.md)
----------------------------------------------------------------------

EXTRACT STATUS: selected paragraphs verbatim from the full article (retrieved complete via web reader 2026-12-17; full reader text retained in raw_captures/). Typography: em dashes (U+2014) in source text rendered as ' - ' per house style; raw capture retained unaltered under raw_captures/ with its own hash.

Friday 11 December 2026 22:10 GMT

Zarah Sultana has left Your Party and blasted what she called alleged “vindictive and harassing treatment” from co-founder Jeremy Corbyn.

Despite previous agreements to wind down the now-defunct company, officers had now formally objected in a step she claimed was to “personally control me” and keep her bound as the sole director.

Your Party said it rejects her statement, adding its goal was to resolve outstanding issues and meet legal and regulatory obligations.


=== FILE: sources/30_leftfield_fox_leaving_2026-12-16_EXTRACT.txt ===
SOURCE-ID: YP-30
TITLE: 77% of a 32% turnout isn't a mandate - why I'm leaving Your Party (extracts)
URL: https://leftfield.org.uk/articles/your-party-new-chapter-vote-leaving
AUTHOR: Alex Fox / Left Field
PUBLISHED: 2026-12-16
RETRIEVED: 2026-12-17 (UTC; retrieval run 2026-12-17T07:2x-07:4xZ, box retrieval)
TIER: P2-witness-opposition
EXTRACTION: web reader, full text retrieved; load-bearing paragraphs copied verbatim to this file
NOTES: Outgoing Herefordshire and Worcestershire branch chair. Reports Welsh ISG challenge under rule 8.2; alleges official X account retweeted Yes messages then removed them [ALLEGATION]; Williams resignation 13 Dec; all three remaining Grassroots Left CEC members resigned [dates for Clarke and Mullings not given].
WINDOW: T4 addendum (evidence window 2026-12-03 to 2026-12-17; bridge items dated 2026-12-01/02 flagged in TIMELINE_T4_addendum.md)
----------------------------------------------------------------------

EXTRACT STATUS: selected paragraphs verbatim from the full article (retrieved complete via web reader 2026-12-17; full reader text retained in raw_captures/). Typography: em dashes (U+2014) in source text rendered as ' - ' per house style; raw capture retained unaltered under raw_captures/ with its own hash.

16 December 2026

Your Party members have backed the ‘New Chapter’ package by 77% – on a 32% turnout. An all-or-nothing ballot written by the officers is no mandate, argues outgoing Herefordshire and Worcestershire branch chair Alex Fox.

Fewer than one member in four backed the package that ends the collective leadership our founding conference chose a year ago. In February, 61.8% of verified members voted in the elections for the Central Executive Committee (CEC). Turnout has nearly halved in ten months.

It's clear that Your Party has stopped listening, and the membership has started leaving. Following the result, I am leaving Your Party and standing down as chair of the Herefordshire and Worcestershire branch.

The party’s own page states the package was “developed by the officers and parliamentary leader Jeremy Corbyn”, and the CEC then “agreed to put this package to the members”.

However, four of the CEC's own members say it had not met since July. Three regional representatives elected on the Grassroots Left slate said they could not attend the 30 November meeting that signed off the package, because of its timing and the short notice. Voting opened the same day.

Many members argue that the officers’ group had no authority to call this vote at all. The interim steering group of Your Party Cymru lodged a formal constitutional challenge with the returning officer, asking for the referendum to be suspended under rule 8.2.

Then, days into the vote, the leadership put the name on hold. The Alternative would now go to a further consultation and a later decision by members. Anyone who voted in the first few days voted on a different package from everyone who voted after.

The official Your Party account on X was observed to ‘retweet’ messages encouraging members to vote ‘Yes’ and while these were removed at a later time - it is reasonable to assume they were seen by potentially thousands of people.

The members’ Zoom meeting on 8 December gave a platform to speakers for a yes vote and only allowed one contribution from a critic - possibly by accident.

Zarah Sultana, who co-founded the party, left on 11 December. She accused key figures of a “pattern of vindictive and harassing treatment”. She said that on the first day of her maternity leave she had received a letter from solicitors acting for the party’s Officer Group.

Two days later, Candi Williams, the Grassroots Left representative for the South West, stood down from the CEC. “I can no longer, in good conscience, stand in a party that treats its members like this,” she wrote.

Candi Williams announced on 13 December that she had stood down from the CEC.

With Megan Clarke in the West Midlands and Mel Mullings in London, the last three Grassroots Left members of the CEC have now resigned over the package. Grassroots Left won seven seats on the CEC in February. It now has none.

In a letter from CEC members to Corbyn seen by Squawkbox, CEC members from TM stated that the “chief executive instructed CEC members how to vote” and confusion around the running order of votes caused one amendment to pass - against the wishes of chair Jenn Forbes - who unilaterally ruled it out of order.


=== FILE: sources/31_wsws_marsden_humiliating_end_2026-12-16_EXTRACT.txt ===
SOURCE-ID: YP-31
TITLE: Corbyn's Your Party project comes to humiliating end (extracts)
URL: https://www.wsws.org/en/articles/2026/12/16/zyms-d16.html
AUTHOR: Chris Marsden / World Socialist Web Site
PUBLISHED: 2026-12-16
RETRIEVED: 2026-12-17 (UTC; retrieval run 2026-12-17T07:2x-07:4xZ, box retrieval)
TIER: C-commentary
EXTRACTION: web reader, full text retrieved; load-bearing paragraphs copied verbatim to this file
NOTES: Hostile commentary (SEP). Load-bearing for: 1 Dec three-member statement; 'What's in a name?' email by 3 Dec; claim that Appendix A still renamed the party [UNVERIFIED: Appendix A is a Google Doc, not captured].
WINDOW: T4 addendum (evidence window 2026-12-03 to 2026-12-17; bridge items dated 2026-12-01/02 flagged in TIMELINE_T4_addendum.md)
----------------------------------------------------------------------

EXTRACT STATUS: selected paragraphs verbatim from the full article (retrieved complete via web reader 2026-12-17; full reader text retained in raw_captures/). Typography: em dashes (U+2014) in source text rendered as ' - ' per house style; raw capture retained unaltered under raw_captures/ with its own hash.

16 December 2026

Voting in Your Party’s online plebiscite closed at midnight on December 14. With it, the party launched by Jeremy Corbyn and Zarah Sultana in July 2025 has been essentially wound up.

According to its website, just over 77 percent of those who voted in a turnout of just 32 percent of eligible voters supported four proposals of the leadership clique around Corbyn that collectively constitute an obituary notice.

There were no amendments, no separate votes on each proposal and no debate. Members were offered a single yes-or-no answer to the “New Chapter” package drawn up by Corbyn and the party’s Officers’ Group. The package was announced and the ballot opened on the same day.

The new name was to be “The Alternative”. No one around Corbyn apparently seemed to have noticed, or cared, that the name echoes that of the far-right Alternative für Deutschland (AfD). But this was too much even for a largely passive and declining membership, prompting three elected members of the Central Executive Committee (CEC) to issue a public statement December 1 objecting to the name and the bundling of the proposals. The Welsh Interim Steering Group also lodged a constitutional challenge with the Returning Officer.

The leadership responded with a manoeuvre. By December 3, Corbyn and party chair and chief fixer Jennifer Forbes had emailed members under the heading “What’s in a name?” promising a “consultation”. The official announcement of the ballot result granted such “a consultation with you on changing the party name,” cynically urging members to “get your thinking caps on.”

However, members still voted on the same four-part package, such that the constitutional appendix still stated that references to Your Party would become references to The Alternative. The planned transformation of the party continued unchecked.

However, on November 30, the same day the Your Party ballot opened, and the first day of Sultana’s maternity leave, solicitors Howe & Co wrote to her on behalf of the Officers’ Group led by Corbyn and Forbes, objecting to MOU’s closure at Companies House and raising queries over administrative and legal costs.

In a self-pitying letter, Sultana complains that this serves to keep her “bound as the sole director of a dormant company”, with its continuing statutory obligations and the legal exposure that entails. She resigned from Your Party in protest on December 11.


=== FILE: sources/32_foulkes_mid_vote_change_2026-12-07_EXTRACT.txt ===
SOURCE-ID: YP-32
TITLE: Should Your Party Have Changed its 'New Chapter' Referendum While People Were Still Voting? (extracts)
URL: https://deborahwafoulkes.substack.com/p/should-your-party-have-changed-its
AUTHOR: Deborah W.A. Foulkes
PUBLISHED: 2026-12-07
RETRIEVED: 2026-12-17 (UTC; retrieval run 2026-12-17T07:2x-07:4xZ, box retrieval)
TIER: C-analysis
EXTRACTION: web reader, full text retrieved; load-bearing paragraphs copied verbatim to this file
NOTES: Most detailed account of: 1 Dec three-member statement; Welsh ISG challenge to the Returning Officer under rule 8.2 (same day, 1 Dec); Corbyn-Forbes 'What's in a name?' email by 3 Dec with verbatim undertaking; rules updated 2 Dec. Author flags her own verification limits.
WINDOW: T4 addendum (evidence window 2026-12-03 to 2026-12-17; bridge items dated 2026-12-01/02 flagged in TIMELINE_T4_addendum.md)
----------------------------------------------------------------------

EXTRACT STATUS: selected paragraphs verbatim from the full article (retrieved complete via web reader 2026-12-17; full reader text retained in raw_captures/). Typography: em dashes (U+2014) in source text rendered as ' - ' per house style; raw capture retained unaltered under raw_captures/ with its own hash.

Dec 07, 2026

Discussions at two members’ meetings on 6 December revealed that people had different understandings of what they were voting on.

On 1 December, three elected CEC members, Candi, Megan and Mel, issued a public statement entitled A Message to Members. They reported that they’d been unable to attend the CEC meeting on 30 November because of its timing and the short notice given to members with employment commitments, despite having previously raised concerns about accessibility.

Four distinct proposals have been rolled into one package deal and put to members in a single yes-or-no plebiscite.

These are the publicly expressed positions of the three elected representatives. Their account of the CEC meeting hasn’t been independently verified against its complete records, and the official referendum webpage states that the CEC agreed to put the package to members. Nevertheless, the statement is important as a contemporaneous record establishing that concerns about both the name and the voting mechanism were being articulated by elected representatives before the subsequent undertaking concerning the name.

On the same day, the Interim Steering Group (ISG) of Your Party Cymru submitted a formal constitutional challenge to the Returning Officer, requesting suspension of the referendum under rule 8.2.

The Welsh ISG identified concerns about the absence of an evidenced review of different leadership models, the procedure for initiating constitutional amendments, the applicable voting threshold and the combination of different categories of decision into one binary question. It specifically questioned the constitutional authority for including a change of the party’s name within a referendum purportedly authorised by the constitutional provision requiring a review of leadership models.

In an email entitled What’s in a name?, available by 3 December 2026, Corbyn and Forbes acknowledged that many members weren’t happy with the proposed name. They explained that the name had been intended to communicate a fresh start alongside the other organisational changes.

So, we want to give you an undertaking: this vote is not the final decision on the name. After the vote has closed, we will launch a consultation with members on a new name, opening it up for your suggestions. The name will not be changed without a further decision by the membership at the end of that process.

They also pointed out that any chosen name would be subject to approval by the Electoral Commission for use in elections. The same email continued to encourage members to participate in the vote on the package as a whole.

The party communicated the undertaking through its official social media channels and amended the referendum webpage to reflect it. At first sight, this might appear to demonstrate the organisation’s adaptive capacity: members have expressed dissatisfaction with a proposal and the leadership has modified its position in response.

The naming undertaking wasn’t the only development affecting the referendum after voting commenced. The referendum rules published on the party’s website are marked as having been updated on 2 December 2026.

The Welsh ISG’s challenge, submitted the previous evening, had identified the absence of a specified threshold as one of its concerns. The precise changes between the original and updated versions of the rules would need to be established through a comparison of both complete versions. The updated document alone doesn’t establish whether rule 7.3 introduced a new threshold or explicitly recorded one that had previously been intended.

The chronology doesn’t establish that either development resulted specifically from the Welsh ISG’s challenge or the statement by the three CEC members. The naming email attributes the undertaking more generally to feedback from members, and the precise decision-making processes leading to both developments remain to be established.


=== END OF PACKET. Return Blocks 1, 2 and 3 only. ===
