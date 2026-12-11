# Nations Lens interpreter

A pure reading of CAMS scores. The page calls it in the browser. A later API can call the same file in Node. This folder does not start a server.

`interpret.js` takes parsed rows and an options object. It returns JSON. It does not touch the DOM, the network, or local storage.

## Input row

```json
{
  "subject": "Japan",
  "year": 1900,
  "snapshot_end": 1900,
  "node": "Helm",
  "C": 6,
  "K": 7,
  "A": 5,
  "S": 4,
  "flag": null
}
```

`year` is the first year of the snapshot. `snapshot_end` is the last year. A one-year snapshot has the same year in both. A five-year snapshot spans five calendar years, for example 1900 and 1904.

`C`, `K`, `A`, `S` are Coherence, Capacity, Abstraction and Stress. A missing score is `null`. The token NA in a CSV becomes `null` before it reaches this function. The function does not invent a number for a null. Derived values that need the missing vital are `null` too.

`flag` is optional. The JUNO adapter copies a source note onto it when that note is marked FLAG or RESCORE.

One call is one subject and one snapshot scale. Mixed subjects, mixed scales, overlaps, and (by default) gaps are refused.

## Options

Flat object. Omitted keys use `DEFAULT_CONFIG`.

| Key | Default | Meaning |
|---|---|---|
| `valueMode` | `"computed"` | `"computed"` uses C + K - S + 0.5A when all four vitals are numbers. `"published"` uses `publishedNodeValues` and does not fill a blank. |
| `publishedNodeValues` | `null` | Map of `"year\|node"` to a number or null. Record view only. |
| `gaps` | `"reject"` | `"mark"` leaves a hole and names the previous scored snapshot. The record view uses `"mark"` because the published file has holes and filling them would invent scores. |
| `enforceWindow` | `true` | When true, every snapshot must sit inside `yearMin` and `yearMax`. |
| `yearMin`, `yearMax` | 1900, 2022 | Nation scoring window. The page passes 1950 and 2022 for organisations. The record view does not use this cap. It shows the years present in the file. |
| `minSnapshots` | 10 | The record view passes 1. |
| `maxSnapshots` | `null` | Null means the window is the only cap. |
| `integerScores` | `true` | Visitor scores must be whole numbers from 1 to 10, or null. The record view turns this off. |
| `requireAllNodes` | `true` | Visitor sets need all eight nodes in every snapshot. |
| `leadMin`, `lagQuiet`, `lagMove`, `turnMean` | 0.5, 0.3, 0.5, 0.3 | Lead, lag and turn, in node-value points per snapshot, not per calendar year. |
| `coherenceMove`, `bondMove`, `sharpMove` | 0.8, 0.04, 1 | Break, recovery, and the sharpest-move list. |
| `origin`, `sourceLabel` | | Copied onto the output. The module does not check provenance. |

Bonds use the JUNO bond operator: q = (0.6C + 0.4A) / 10, w = sqrt(q) * 2^(-S/10), bond = clip(w_i * w_j, 0, 1). A bond is null when either node is missing Coherence, Abstraction or Stress.

## Output

```json
{
  "ok": true,
  "errors": [],
  "warnings": [],
  "subject": "Japan",
  "snapshot_years": 1,
  "value_mode": "computed",
  "origin": "model",
  "source_label": "Visitor-supplied scores",
  "series_narrative": "...",
  "open_index": 3,
  "turning_points": [
    {"year": 1905, "snapshot_end": 1905, "label": "1905", "index": 5, "delta_mean_value": -2.1}
  ],
  "snapshots": [
    {
      "year": 1900,
      "snapshot_end": 1900,
      "label": "1900",
      "index": 0,
      "flags": [],
      "narrative": "...",
      "nodes": [
        {"node": "Helm", "C": 6, "K": 7, "A": 5, "S": 4, "value": 11.5, "delta_value": null, "mean_bond": 0.24}
      ],
      "interplay": {
        "mean_value": 8.1,
        "mean_coherence": 6.0,
        "mean_stress": 4.2,
        "mean_bond": 0.22,
        "n_bonds": 28,
        "lead": "Helm",
        "strain": "Hands",
        "tightest": {"a": "Helm", "b": "Lore", "bond": 0.31},
        "loosest": {"a": "Hands", "b": "Flow", "bond": 0.11},
        "leaders": [],
        "laggards": [],
        "delta_mean_value": null,
        "bonds": [{"a": "Helm", "b": "Shield", "bond": 0.2}]
      }
    }
  ]
}
```

`errors` are `{code, message}`. When `ok` is false, `snapshots` is empty. Narratives do not count missing cells and do not praise them. A missing vital is mentioned only when a bond had to be left out, or when the previous scored snapshot is not the next one in line.

`junoCsvToRows` maps `juno/v3/JUNO_Unified_Dataset_v3_2026-10-19.csv` into rows plus a published node-value map. That file is the only record series. Visitor rows are a separate call.

## Prompts

`prompt.js` plans a contiguous run of snapshots and fills `templates/Universal_CAMS_Scorer_v0.2.txt`. Placeholders only. The v0.1 file is the supplied source and is not loaded by the page.

A set is at least 10 snapshots (`minSnapshots`). The page default maximum is whatever fits the window (`maxSnapshots: null`). Sets longer than `promptBatch` (10) are split into prompts of 10, with a shorter last prompt if needed. The split is so a model can finish one sitting without dropping rows. `stitchSnapshots` joins the CSVs and rejects a gap, an overlap, or a snapshot that was not in the plan.

The scorer still says "For every requested year". Five-year snapshots are described in `{SCALE_ROUTE}` and in the CSV schema (`snapshot_start`, `snapshot_end`). That wording was not edited. The owner may want a later template revision so a five-year snapshot is named in the scorer itself.

The paste may be a CSV alone, or a CSV plus a run record. A justification ledger is ignored and not kept. The named model is the run record's exact model identifier when present, otherwise the name the visitor typed.

## Request capture

`capture.js` posts one JSON object if `captureEndpoint` in `config.js` is non-empty. The default is `""`, and then `fetch` is not called.

Allowed fields, and no others:

```json
{
  "route": "nation run-on-empty",
  "entity_name": "Japan",
  "entity_type": "nation",
  "country": null,
  "sector": null,
  "snapshot_years": 1,
  "start_year": 1900,
  "snapshot_count": 111,
  "span_end": 2010,
  "timestamp": "2026-12-11T00:00:00.000Z"
}
```

`route` is one of `nation run-on-empty`, `nation prompt`, `organisation prompt`, `own scores upload`.

`entity_type` is `nation`, `Corporation`, `Government Department`, or `NGO`.

`start_year` is the first snapshot. `span_end` is the last year covered. `snapshot_count` is how many snapshots were asked for, or, for the record view, how many scored snapshots that subject has in the file.

Scores, pasted replies, uploaded CSV text, ledgers, run records, and readings are not fields on this object. The hook does not read cookies, and it does not add an IP address or other identifier. `credentials` is `omit`.
