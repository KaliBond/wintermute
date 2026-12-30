# What the Light Leaves Below

**CAMS Triptych: USA, 1800–2026**  
**Interpreter:** Kimi, developed by Moonshot AI  
**Visual status:** imaginative structural interpretation, not documentary reconstruction

The original 3072×1024 artwork is hash-pinned in `SHA256SUMS.txt`. Its complete visual specification is preserved in [artwork_prompt.md](artwork_prompt.md).

## Curatorial statement

One continuous waterside landscape carries three structural transitions. The painting is not historical reconstruction. It translates movements in the CAMS series into light, posture, material and root. Its governing question is not simply whether the society rises or falls. It is where the light falls, what the light conceals, and who carries the distance between capacity and coordination.

### I. The Broken Passage, 1814–1815

The stranded vessels, broken causeway and scattered timbers belong to the 1814 rupture, when the system mean reached its series minimum of **3.875**. Flow stood at **−1.1**, Helm at **0.8** and Shield at **3.1**.

The movement towards repair follows the 1815 rebound. The system mean rose to **7.700**, while Flow reached **6.7**, Helm **8.4** and Shield **8.5**. Yet this is not painted as victory. The bridge is rebuilt by bodies, and the heaviest beam remains with the labourer least illuminated. Reconstitution restores passage. It does not establish who paid for it.

### II. The Furnace and the Watch, 1932–1945

The idle docks and empty provisioning table carry the 1932 condition: Hands at **0.4**, Stewards at **1.5**, Flow at **0.8** and Helm at **2.1**. Archive and Lore remain comparatively strong, but neither records nor stories can provision a table by themselves.

The landscape then gathers into the brilliant workshop of 1945. The system mean had risen from **4.588 to 13.488**, with Craft at **16.6**, Shield at **15.5**, Flow at **14.0** and Helm at **13.0**. Furnace and watchtower receive the strongest light. Records, maintenance and labour remain nearer the shadows.

The panel refuses to treat mobilisation as moral ascent. The same heat that illuminates the archive can consume its pages. The same coordination that repairs can also conscript.

### III. The Unfinished Settlement, 2019–2026

The contemporary movement begins with interrupted circulation and disconnected signals. In 2020 the system mean suffered its largest annual decline in the series, **−3.013 points**. Hands fell from **11.7 to 4.1**, while Helm fell from **3.8 to 2.0**.

At the far right, 2026 is neither apocalypse nor restoration. Craft remains brightest at **13.15**, with Stewards carrying a steadier warmth at **11.90**. Helm stands at **5.10**, Archive at **6.60** and Lore at **6.85**. Technical capacity persists as crystalline radiance. Direction, memory and shared meaning receive less light.

The 2026 image is bounded by the dataset's mid-year evidence convention. It is not a judgement on a completed calendar year or a forecast beyond it.

Below every movement, the cutaway earth exposes the roots on which the illuminated structures depend. At the final edge, a child holds an unlit lamp. No destination is assigned. The inheritance is a distribution of capacities and burdens, not a command to repeat either grandeur or collapse.

## Supporting plots

### Node trajectories for the three movements

Generated as `assets/USA_CAMS_Triptych_Evidence_Panels.{png,svg}` by `plot_evidence.py`.

The three panels show canonical node values and the unweighted eight-node system mean. They support the transition anchors quoted above without treating the artwork's visual metaphors as measurements.

### Full-system context and closing disagreement

Generated as `assets/USA_CAMS_Structural_Context_and_2026_Envelopes.{png,svg}` by `plot_evidence.py`.

The upper panel places the selected movements within the full 1800–2026 trajectory. The lower-left panel independently recomputes canonical aggregate bond strength. The lower-right panel retains 2026 scorer envelopes and effective scorer counts. Envelope bars are observed scorer ranges, not confidence intervals.

## Reproduction

`plot_evidence.py` regenerates both evidence figures from the repository Block 1 and Block 2 CSVs. The generated artwork is a model-produced image and is not represented as deterministically reproducible from the CSVs. Its curatorial claims are limited to the numbered anchors documented here and in `zeitgeist.md`.
