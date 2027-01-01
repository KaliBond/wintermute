# CAMS national report kit

Copy [the report template](report-template.md) for each society and assessment period. Fill out the institutional profiles, event timeline, and source register using the CSV headers in `templates/`. Use stable source IDs across the report and tables. Separate multiple nodes or source IDs with a vertical bar. Reserve the event plot labels for selected turning points.

Install the dependency with `python -m pip install -r requirements.txt`. Run the generator from this directory.

```sh
python generate.py --scores corpus/alder/scores.csv --events corpus/alder/events.csv --output corpus/alder
python generate.py --scores corpus/rowan/scores.csv --events corpus/rowan/events.csv --uncertainty corpus/rowan/uncertainty.csv --output corpus/rowan
```

The generator takes canonical, complete annual CAMNATIONS or CAMNATIONS5 score grids for one society. It verifies Node Value and normalised Bond Strength and checks that the optional ensemble envelope matches the score keys. Use an empty events table with the header when no turning points have been selected.

The generator writes PNG and SVG figures and a signed annual delta CSV. The first year is a baseline with blank deltas. With ensemble data it also writes a sorted scorer disagreement table. Keep figures, scores, event and evidence tables, and the completed report together. Add each assessment to [the corpus index](corpus/index.csv). Use a fresh output directory when changing scoring methods.

Alder and Rowan are fictional. The commands above regenerate their exhibits from the checked-in scores and event records. The template also describes how to present gaps in reports based on NA-aware runs.
