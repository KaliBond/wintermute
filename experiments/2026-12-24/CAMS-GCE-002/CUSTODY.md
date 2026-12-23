# CAMS-GCE-002 — Public custody and execution record

**24 December 2026 (AEDT).** Reader intake validated; partial blinded audit locked, exploratory reveal authorised, and frozen analysis completed. These are recorded hash commitments and mechanical custody checks, not a substitute for an externally timestamped registration or an independent audit of provider infrastructure.

## Recorded SHA-256 commitments

| Record | SHA-256 |
|---|---|
| Pre-generation lock manifest | `4d9e85d68d5683ad8ec5ea32f29c0ffb656e2ed3d8f0c60fcb88051ea00b9e8c` |
| Issued anonymous packet manifest | `3ce4fe1f0df0c8a2f9d8421a5421605f3550e8e1695ea4d6904221574a9ec135` |
| Issued anonymous packet archive | `c1b8b75b12c7116d7c2d025d653d2372a6639e3422acfd219e7bc64c5462353e` |
| GPT received archive | `4effc24ccaf368f465786eb21bf87fb60684340a8af86b92939c6a8b956c0feb` |
| Grok received archive | `71870e56a8bded1fa7b5fa38ec633420a795ae6ad8156182f0944bc662f48cea` |
| Kimi received archive | `29789b56199ed7829712f096860fee2e99f2392412241547f19708bb4e132187` |
| Blind evidence audit packet A | `3b00daa2972c75f18506b818a4a62c818d9cce16de1da52125402b21e21db7d1` |
| Blind evidence audit packet B | `44efcc589f869d769017e6148ee3a3d1c075435e660f87e70ccef9be7a25e350` |
| Audit return A | `305679a3f19965e470465c15c357390ec26360eff9320f7351bef2965a3f5b5a` |
| Audit return B | `160cbd56e31f17e89e0fe1904d03b9f3fe62dcae1d63e3e5072d581da1ee56fb` |
| Private partial-audit intake lock | `4ac76e03bab9ab7eec20437d37e7e0e1f88f51800870e1c295c92a888e3cefd1` |
| Private unblinding lock | `12f4d5987d10504c570899b671dc3424deffaaccc67e335cfe09847f68554401` |
| Private frozen analysis output | `b65340c4f423ba056433c35b26a2c57a1b6313be6703b73f06d3a91824bb2ab5` |
| Private supplemental analysis | `b810fb24baf24db54b7635a2096be7e59b926ac0649e4470a3b461328d085a28` |
| Aggregate results JSON | `d6598b1274616a8405f8ba0911bbc99421758bbf9776b5be08b7e5e69e345109` |
| Anonymised episode scores CSV | `0c81ad8ff22b0d84e34db2d0fc785daddba913cc327c2e89a065d75825d4216b` |

## Execution and deviations

**GPT.** 96 valid of 96 attempts. Each reported stateless Responses API request used a single assignment, model alias `gpt-6.2-sol`, medium reasoning, store=false and no tools or previous response ID. The pre-exposure record hash and timestamp ordering, all input and raw-output hashes, provider response text against raw output, and semantic equality of final JSONs were verified. Logged start order matched the issued order, with up to eight concurrent requests as predeclared. Actual transmitted request bodies, exact backend snapshot and independent provider isolation were not independently reconstructed.

**Grok.** 96 valid selected readings across 97 attempts, one recorded transport retry. Fresh isolated contexts and no external analysis tools were reader-attested; the platform could not hard-disable tools, and the exact backend identifier and snapshot were not exposed. The supplied pre-exposure record hash was verified, but there was no independent infrastructure audit. Optional local arithmetic was allowed by the operator despite the strict reader instruction; reader attestations report manual arithmetic.

**Kimi.** 96 valid of 96 returns. The operator disclosed a shared sequential session, code-assisted arithmetic and active memory/profile context. A rank stability rule was reported as fixed before outcomes; the original claimed pre-exposure rule record was not included in the received archive. These returns must not be called blind-audited. Retain as a non-blind comparator, not a substitute for the pre-specified independent panel.

All three original archives and intake receipts are kept separately in private custody. The evidence-audit packets contain the anonymous displayed table and cited evidence text/counterpoint, with newly generated audit identifiers, independent orders and no panel or condition label. Operators must preserve raw responses, retries, runtime configuration and deviations. The private linkage is separate. Two sets of 288 audit assignments were planned; A returned 286 valid ratings and B returned 287. All 582 attempts and the nine invalid attempts were retained. The three missing ratings were all Kimi and had exhausted the fixed retry rule. Both audit requests used the same provider/model alias in independently isolated stateless calls; neither constitutes an independent model-family replication. The custodian verified all logged input/raw-output hashes, exact provider text, selected JSON equality, frozen order, metadata consistency, pre-exposure hash/timestamp ordering and the authorised spending continuation record. See [evidence audit](EVIDENCE_AUDIT.md).

## Release gate

- [x] Lock pre-generation materials and packet.
- [x] Receive and mechanically validate all 288 selected reader returns.
- [x] Prepare and lock independent anonymous audit packets.
- [x] Receive both audit sets as attempted (573/576 valid); verify manifests/logs.
- [ ] Original complete-audit requirement (three exhausted retries; not satisfied).
- [x] Lock all available reader and audit records including invalid attempts, retaining disagreements.
- [x] Record explicit investigator authorisation for exploratory unblinding with deviation; release record timestamp 2026-12-23T23:24:10.480317Z (24 December AEDT).
- [x] Verify 303 locked input files, pre-generation manifest and frozen scoring code; execute unchanged frozen analysis.
- [x] Add aggregate results, uncertainty, limits and labelled descriptive sensitivities.

Keep the condition key, selected episode identities, raw case texts, raw model responses, private linkage and audit statements private. Aggregate condition-level outcomes and anonymised episode ordinal scores are now reported, with no original assignment identifiers. The unblinding lock truthfully marks the available audit records locked but incomplete; it is not a certification of protocol compliance.
