# Your Party UK CAMS-PARTY: T4 post-referendum addendum (local working folder)

Prepared 2026-12-17 by Reportmister for Kari McKern. Nothing here has been pushed, committed or opened as a PR. The frozen T0-T3 corpus and report in KaliBond/wintermute are untouched.

## Contents

| Path | What it is |
|---|---|
| `sources/` | 16 T4 source files, YP-17 to YP-32, same header format as `YP_CAMS_corpus/sources/` |
| `raw_captures/` | Unaltered captures behind the sources: curl HTML, web-reader text, X API JSON, statement images |
| `MANIFEST_T4.csv` | T4 source register, same columns as the frozen `MANIFEST.csv` (SHA-256 and bytes per source) |
| `TIMELINE_T4_addendum.md` | Dated T4 entries with source IDs, tiers and markers |
| `GAPS_T4.md` | T4 gap register, plus inherited issues that need Kari's ruling |
| `T4_blind_scoring_packet.md` | Master blind packet (KSCORESv1), run ID left as {RUN_ID} |
| `packet_variants/` | The same packet with the run ID filled in: T4-R1 (Kimi), T4-R2 (Claude), T4-R3 (GPT). Paste the matching file whole |
| `compile/yp_t4_compile.py` | Central compile for the returns (validation, ensemble means, canonical v1.0-Final operators, T3 to T4 deltas) |
| `MANIFEST_T4_SHA256.txt` | sha256sum of every frozen file above, with freeze timestamps |
| `_ref_origin_main/` | Read-only reference copy of `YP_CAMS_corpus/` and `reports/your-party-cams-2026/` from origin/main at 0df4738. Not part of the freeze; can be deleted |

## Running the scorers

1. Open a fresh session in each model with browsing and tools off.
2. Paste `packet_variants/T4_blind_scoring_packet_T4-R1_for_Kimi.md` into Kimi, `..._T4-R2_for_Claude.md` into Claude and `..._T4-R3_for_GPT.md` into GPT. Each file is self-contained (about 108 KB).
3. Save each reply as is. Split Block 1 (score CSV) into `T4-R1.csv` and so on; keep Blocks 2 and 3 alongside.
4. Hand the replies to Reportmister to seal and hash on receipt, then compile:
   `python3 compile/yp_t4_compile.py --runs T4-R1.csv T4-R2.csv T4-R3.csv --ref _ref_origin_main/reports/your-party-cams-2026 --out results`

## Compile readiness (checked 2026-12-17)

- `python3 compile/yp_t4_compile.py --selftest _ref_origin_main/reports/your-party-cams-2026` reproduces the published T0-T3 system metrics from the published ensemble means (maximum absolute deviation 1.5e-4, the rounding of the published files). The operators are those in `technical_guide/worked_example/cams_worked_example.py`; sigma_V uses the sample SD, as the published file does.
- A synthetic three-run test (random values in /tmp, not kept) ran end to end, including an NA cell.
- The compile refuses duplicate run IDs, a wrong header, misordered nodes, non-integer scores and any cell that is NA in every run (that needs Kari's ruling).

## Suggested PR shape (only when Kari asks)

Add, do not edit: `YP_CAMS_corpus/T4_addendum/` holding `sources/`, `MANIFEST_T4.csv`, `TIMELINE_T4_addendum.md`, `GAPS_T4.md`, `MANIFEST_T4_SHA256.txt` and the packet, with the compiled T4 files under `reports/your-party-cams-2026/T4/` once the runs exist. Any change to the published page goes in as a dated note.
