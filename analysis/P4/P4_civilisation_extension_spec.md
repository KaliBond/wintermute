# P4 Extension — Three-Domain Operator Portability: Civilisation Panel

**Status:** Protocol frozen 2027-01-01. First-pass results (transcription-based, unaudited) recorded in §6. Not citable until the recomputation protocol in §5 has been run to the two-audit house standard.

## 1. Purpose

`analysis/operator_portability_synthesis.md` §7.2 states that the three-domain test (civilisation → nation → corporation) has not been run: "the historical-civilisation panel exists in the project's data but has not been tested against the national and corporate bands reported here." This extension specifies that test, pre-registers its criteria, and records a first-pass result.

## 2. Data

| Entity | Source file | Span | Cadence |
|---|---|---|---|
| Rome | `cleaned_datasets/Rome_CAMS_recalculated_cleaned.csv` | 10–450 CE | 10-yr |
| Latium Vetus | `cleaned_datasets/LatimVetus_ENS_460_2010_cleaned.csv` | 460–2010 CE | 20-yr |
| WorldCom (corporate check) | `analysis/P4/WorldCom_ENS.csv` | 1996–2004 | annual |

National and corporate comparison distributions are those of the audited synthesis (§3–4). Where the audited source CSVs are available they should be recomputed rather than quoted; otherwise the P4 nine-firm set is used with the vintage caveat in §7.

## 3. Operators (canonical, unchanged)

- Node value (validation only): V_i = C_i + K_i − S_i + 0.5·A_i
- Quality factor: q_i = (0.6·C_i + 0.4·A_i)/10
- Pairwise bond: W_ij = sqrt(q_i·q_j) · 2^(−(S_i+S_j)/10)
- Aggregate bond strength: B̄ = (2/(N(N−1))) Σ_{i<j} W_ij, N = 8
- Algebraic connectivity: λ₂ = second-smallest eigenvalue of L = D − W

## 4. Frozen criteria (pre-registered before recomputation)

- **P.4.1-C (structural portability, civilisation domain).** ρ(B̄, λ₂) ≥ 0.85 for each civilisation entity, matching F-P4.1. Trigger if any entity falls below 0.85.
- **P.4.4-C (bridge/separation).** An entity is a *bridge* if more than 80% of its entity-years' B̄ fall inside the corporate band AND KS D < 0.15 against the pooled corporate B̄ distribution. It is a *separation* case if containment < 50% or D > 0.30. Logic mirrors F-P4.5.
- **Within-domain heterogeneity.** Report KS D and Cohen's d for Rome vs Latium Vetus; compare against within-corporate drift (D = 0.214–0.276, synthesis §3.2).
- **Row validation.** Every row must satisfy V = C + K + 0.5·A − S within 0.051. Violations are reported, never silently corrected. Entity-years with fewer than eight nodes are omitted, not interpolated.

## 5. Recomputation protocol

1. Run `p4_civilisation_recompute.py` from repo root. It reads the raw CSVs listed in §2, validates every row, computes B̄ and λ₂ per entity-year, writes `analysis/P4/P4_civilisation_recomputed_results.csv`, and evaluates the §4 criteria.
2. Recompute the corporate comparison band from the audited synthesis source CSVs where available; otherwise use the P4 nine-firm set and flag the vintage drift (§7).
3. Independent second pass by a different operator/tool, per house standard, before any citation.

## 6. First-pass results (unaudited, transcription-based)

| Entity | n | B̄ range | B̄ mean | ρ(B̄,λ₂) | Corporate band | France band | Denmark band |
|---|---|---|---|---|---|---|---|
| Rome 10–450 | 45 | 0.0846–0.5098 | 0.2829 | 0.993 | 93.3% | 95.6% | 73.3% |
| Latium Vetus 460–1880 | 36 | 0.0890–0.3529 | 0.2283 | 0.967 | 100.0% | 100.0% | 58.3% |
| WorldCom 1996–2004 | 9 | 0.0582–0.3261 | 0.2024 | 0.998 | — | — | — |

Audited comparison bands: corporate [0.076, 0.448]; France [0.067, 0.491]; Denmark [0.223, 0.876].

KS Rome vs Latium Vetus: D = 0.367, p = 0.007; Cohen's d = 0.60.

Preliminary reading: both civilisation panels behave as bridge entities. Latium Vetus is the strongest bridge case on record (100% corporate containment). Rome's 6.7% excursion above the corporate band is concentrated in the Antonine-peak slices (140–150); its Third-Century crisis trough (240–260) sits just above the corporate floor. Roughly 1,500 years of Roman institutional history fits almost entirely inside the dynamic range nine modern firms traverse in two decades: recursive nesting does not widen the operators' range; regime position does.

## 7. Known caveats

- First pass subsampled Latium Vetus at 40-year cadence with the post-1880 tail truncated; transcription was spot-validated (48 node-values across six year-slices) rather than fully recomputed. The script in §5 removes both limitations.
- Vintage drift: WorldCom 2002 B̄ = 0.058 sits below the audited corporate floor of 0.076 (~0.02).
- K₈ redundancy: B̄ and λ₂ derive from the same fully-connected weight matrix; ρ ≈ 0.98 is mechanically expected (synthesis §3.1a interpretation boundary applies).
- Rome ends 450, Latium Vetus begins 460: sequential continuations treated as separate entities; the between-entity KS partly reflects era difference (imperial peak vs late-antique stress).

## 8. Claim boundary

- **Supported (pending audit):** structural portability holds for the civilisation domain (ρ ≥ 0.96 for all entities).
- **Supported with qualification:** civilisation panels behave as bridge entities under the frozen criteria, pending full-cadence recomputation and corporate-band recomputation.
- **Not established:** any claim that the civilisation domain occupies a distinct parametric regime; any causal or predictive reading of these operators.
