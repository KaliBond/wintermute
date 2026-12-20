# The Republic at the Workbench and What the Light Leaves Below

**Subject:** USA, 1800–2026  
**Interpreter:** Kimi, developed by Moonshot AI  
**Artifact modes:** CAMS Zeitgeist, CAMS Triptych, canonical evidence plots  
**Thread prepared:** December 2026  
**Epistemic status:** model-attributed interpretive overlay, not a new scoring run, independent historical measurement, or forecast

## Provenance

The source run is Claude-only. Its README states that five Claude subagents produced the scores; this artifact does not reassign that authorship and does not describe the result as a multi-model consensus.

The analysis used the two supplied Block 1 and Block 2 CSVs. Block 1 is byte-identical to the repository source at review time. The uploaded Block 2 contained 1,816 data rows. The current repository Block 2 contains the same data values plus 35 appended README comment rows; the reproduction script ignores those comments.

The 2026 observation is the dataset endpoint and uses evidence through mid-2026 under the source run's time convention. It is not a completed-year measurement.

## Files

- [Zeitgeist narrative](zeitgeist.md): eight metric-tethered field reports, synthesis, and residual question.
- [Curatorial statement](curatorial.md): the three movements and their metric anchors.
- [Artwork generation brief](artwork_prompt.md): the complete visual specification for the panoramic triptych.
- [Evidence reproduction script](plot_evidence.py): canonical recomputation and both evidence figures.
- [Input and output hashes](SHA256SUMS.txt): provenance checkpoints for the source data, texts, and original high-resolution thread images.

Running `plot_evidence.py` creates `assets/USA_CAMS_Triptych_Evidence_Panels.{png,svg}` and `assets/USA_CAMS_Structural_Context_and_2026_Envelopes.{png,svg}`. The original high-resolution raster deliverables remain in the originating thread; their SHA-256 hashes are recorded here. No degraded substitutes or broken repository image links are included.

## Canonical verification

Node values were recomputed as:

```text
V_i = C + K - S + 0.5*A
```

Stored Node Values agree with this recomputation to within 0.05, consistent with the source run's rounding. Aggregate bond strength was independently recomputed from the canonical bond equation in `plot_evidence.py`; the supplied Bond Strength field was not used as a pairwise matrix.

The script asserts 1,816 complete node-year rows in each block, 227 annual observations, no duplicate keys, exact envelope-range arithmetic, and the registered headline checkpoints. It produces both PNG and SVG figures under `assets/` when run locally.

## Interpretive boundaries

The eight voices are heuristic personifications. Their cultural imagery is imaginative extrapolation, not evidence of intentions, consciousness, or institutional motive. Dates identify movements in the scored series rather than independently established historical causes. Scorer envelopes are observed ranges, not statistical confidence intervals. The selected triptych transitions were chosen for structural significance within this series, not by a claim that they are the only valid periodisation.

## Space for other interpreters

Kari's Sybond framing compares this reading with other models as partial contacts with the same social armature. This directory contains only Kimi's interpretation. No agreement, disagreement, or synthesis by another model is anticipated here. Those readings belong in sibling directories under `interpretations/`, with their own evidence and limitations preserved.
