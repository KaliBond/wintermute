# E06-P1 feasibility check (14 Dec 2026, before any trial or packet was built)

Kari placed the sealed BIO-005 files on Drive (folder BIO005_sealed_handover, 14 Dec 2026 03:04 UTC). Both hashes match the published ledger (bio005_blind_test/hashes.txt, lines 55 and 58):

- items.csv sha256 87685612c3c88224201bc24185bd4969ffb12c13e43b5921a2fda223d9b268cd (180 items, 60 per domain)
- key_cams.csv sha256 5659b76125b1a516c52eb9fa1b52dbf08e3f9936ce72e8dca4e652c845e0d4a2 (one node per item, no multi-function marks)

Neither file is committed here; the key stays sealed until scoring.

## Key coverage by domain (items per function)

| Function | cell | colony | institution |
|---|---|---|---|
| Helm | 11 | 14 | 24 |
| Shield | 9 | 16 | 8 |
| Lore | 4 | 8 | 4 |
| Stewards | 5 | 8 | 14 |
| Craft | 5 | 8 | **0** |
| Hands | 16 | **0** | 1 |
| Archive | **0** | 2 | 4 |
| Flow | 10 | 4 | 5 |

## Result

The frozen construction rule (v1.0 addendum, point 2) needs every function in every domain, as source once and as correct and decoy target. With these counts only 14 of the 24 trials can be built:

- 6 trials have no source or no correct candidate at all: cell→colony Hands and Archive, colony→institution Craft and Hands, institution→cell Craft and Archive.
- 4 more have no item for their fixed decoy function: cell→colony Craft, colony→institution Shield and Lore, institution→cell Shield.

Under the protocol, "an inability to compile 24 sound trials yields feasibility only". No trial, packet or scorer material has been built. The next step waits on Kari's choice between recording feasibility only, an amended smaller test, or adding newly cited items to fill the gaps.

The gaps are themselves a finding: the sealed key assigns no colony process to Hands and no institutional process to Craft, so the eight functions are not evenly recoverable across the three levels in this corpus.
