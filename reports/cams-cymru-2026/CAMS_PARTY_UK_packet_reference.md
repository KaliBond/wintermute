# CAMS-PARTY (UK) Scorer Packet — Reference Reconstruction

**Status**: reconstruction, not an original artifact. The original UK scorer packet was distributed to the three scorers in December 2025 during the CAMS-PARTY run and was not itself archived in this repository. This reference was rebuilt on 2026-12-08 from the archived run stamps (Appendix C of `reports/your-party-cams-2026/index.html`), the frozen corpus (`YP_CAMS_corpus/`), and the node-mapping notes. Everything load-bearing is quoted from those sources; anything a replicator needs beyond them is covered by the CAMS-CYMRU packet in `reports/cams-cymru-2026/`, which uses the identical protocol and is the canonical packet text.

## Scope

- Society: Your Party UK, scored as an organisation (population = the party and its membership).
- Time points: T0 founding design (2025-11-30, documents only); T1 CEC and officers formed (~2026-03); T2 crisis window (~2026-07/08); T3 frozen pre-referendum (2026-12-02). T4 (post-referendum, closes 2026-12-14) is a separate point, never folded back into T3.
- Node mapping: `YP_CAMS_corpus/YP_CAMS_node_mapping.csv` and `YP_CAMS_node_mapping_notes.md` — functional mapping (designed organ vs observed organ), with Shield, Craft and the Hands activation posture reserved to the study owner.

## Evidence

`YP_CAMS_corpus/`: `MANIFEST.csv` (19 numbered sources, tiered P1/P2/S/C, allegation markers), `TIMELINE.md`, `GAPS.md` (G1-G8: adopted founding documents, referendum instruments, CEC papers behind retrieval walls; T0 designed-state scoring is clause-level for the provisions Foulkes quotes verbatim), frozen payloads under `sources/`.

## Protocol (as executed, per Appendix C of the results page)

1. Three scorers, blind to each other's outputs; run stamps: `#STAMP,R1,Kimi K2.8,...`, `#STAMP,R2,claude-opus-5-5,...`, `#STAMP,R3,GPT-6,...` (all KSCORESv1, 2026-12-02/03). Self-stamping with true model name; no fabrication.
2. Raw C/K/S/A only, 0-10; no derived quantities at the scorer layer. NA where evidence is thin, with textual explanation.
3. Per-cell justification strings citing source IDs; commentary kept out of the score CSV.
4. Contested nodes (Shield Candidate A/B, Craft designed-vs-de-facto, Hands posture): score the primary candidate, flag the contest, leave the ruling to the study owner.
5. Registry discipline: R3 arrived self-stamped R2; registry-corrected to R3 with the transformation disclosed and cell-by-cell verification that nothing else changed.
6. Aggregation (compile layer): ensemble means per cell, pairwise availability; nine cells on two runs; canonical operators recomputed and verified to machine precision (max deviation 1.1e-15 against V = C + K − S + 0.5·A).

## Deviation of record

R1 of the UK run was executed by the orchestrator with knowledge of the study context; the UK Appendix C does not record a blinding statement for R1, so replications should treat the UK R1 stamp as not fully blind and prefer the Cymru protocol's explicit stamp requirement.

## To repeat

Freeze the corpus (hash all payloads), write a packet in the style of `reports/cams-cymru-2026/CAMS_CYMRU_packet_R2R3.md` using this reference and the node-mapping files above, hand it blind to your scorers, and follow the compile discipline in the Cymru packet's section 4. The Cymru packet's rules 1-7 are the standing protocol text; this file exists so both studies' packets are linked from the same repository, as promised in the Cymru write-up.
