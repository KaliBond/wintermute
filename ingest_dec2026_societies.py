"""
Add ensemble-mean series that are already in the repo to cleaned_datasets/cams_index.json,
so the default (non-JUNO) view of Explorer, Interpreter, Zeitgeist, Thermodynamic Jungle and
Advanced Analysis lists them. Those tools build their society menus from Object.keys(DB).

Same pattern as ingest_new_csvs.py / ingest_uae_brazil.py: {society: {year: {node: [C,K,S,A]}}}.
Rules:
  - Never overwrite an existing key. Societies already in the index with older data get a
    "(cam5 ensemble)" variant key, matching the existing naming.
  - Every year must have all 8 canonical nodes with four numeric values, or the series is refused.
  - Italy and Netherlands 1850-2026 rescores are left out on purpose: datasets.html marks whether
    they supersede the published figures as an open methodology decision.
Run from the repo root:  python ingest_dec2026_societies.py
"""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
INDEX = ROOT / "cleaned_datasets" / "cams_index.json"
NODES = ["Helm", "Shield", "Lore", "Stewards", "Craft", "Hands", "Archive", "Flow"]
DIMS = ["Coherence", "Capacity", "Stress", "Abstraction"]

# (index key, source CSV relative to repo root)
SOURCES = [
    # Not in the index at all
    ("Belgium", "juno/Belgium_CAMS_m5n_1900-2026_block1.csv"),
    ("Cambodia", "cleaned_datasets/Cambodia_ENS_1850_2026_cleaned.csv"),
    ("Democratic Republic of the Congo", "cleaned_datasets/DRC_ENS_1960_2026_cleaned.csv"),
    ("Eritrea", "analysis/camnations5_eritrea_1993_2026.csv"),
    ("Ethiopia", "cleaned_datasets/Ethiopia_ENS_1960_2026_cleaned.csv"),
    ("Greece", "cleaned_datasets/Greece_ENS_1875_2026_cleaned.csv"),
    ("Laos", "cleaned_datasets/Laos_ENS_1875_2026_cleaned.csv"),
    ("Mauritania", "cleaned_datasets/Mauritania_ENS_1960_2026_cleaned.csv"),
    ("Mongolia", "cleaned_datasets/Mongolia_ENS_1850_2026_cleaned.csv"),
    ("Morocco", "juno/Morocco_CAMS_m5n_1900-2026_block1.csv"),
    ("Nigeria", "cleaned_datasets/Nigeria_ENS_1960_2026_cleaned.csv"),
    ("Portugal", "juno/Portugal_CAMS_m5n_1900-2026_block1.csv"),
    ("Sri Lanka", "juno/Sri_Lanka_CAMS_m5n_1900-2026_block1.csv"),
    ("Vietnam", "juno/Vietnam_CAMS_mfin_1965-2026_block1.csv"),
    # In the index under the plain name with older data: add the ensemble as a variant
    ("Egypt (cam5 ensemble)", "cleaned_datasets/Egypt_ENS_1952_2026_cleaned.csv"),
    ("France (cam5 ensemble)", "cleaned_datasets/France_ENS_1850_2026_cleaned.csv"),
    ("Iran (cam5 ensemble)", "cleaned_datasets/Iran_ENS_1875_2026_cleaned.csv"),
    ("New Zealand (cam5 ensemble)", "cleaned_datasets/NewZealand_ENS_1875_2026_cleaned.csv"),
]


def num(v):
    f = float(v)
    return int(f) if f == int(f) else f


def load(path):
    out = {}
    with open(ROOT / path, newline="", encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            node = (r.get("Node") or "").strip()
            if node not in NODES:
                raise ValueError(f"{path}: unexpected node {node!r}")
            year = str(int(float(r["Year"])))
            out.setdefault(year, {})[node] = [num(r[d]) for d in DIMS]
    for year, nodes in out.items():
        missing = [n for n in NODES if n not in nodes]
        if missing:
            raise ValueError(f"{path}: {year} missing {missing}")
    return {y: {n: out[y][n] for n in NODES} for y in sorted(out, key=int)}


def main():
    raw = INDEX.read_bytes()
    bom = raw.startswith(b"\xef\xbb\xbf")
    index = json.loads(raw.decode("utf-8-sig"))
    added = 0
    for key, path in SOURCES:
        if key in index:
            print(f"skip   {key}: already in index")
            continue
        series = load(path)
        index[key] = series
        added += 1
        years = list(series)
        print(f"add    {key}: {years[0]}-{years[-1]}, {len(years)} years  <- {path}")
    if not added:
        print("Nothing to add.")
        return 0
    body = json.dumps(index, separators=(",", ":")).encode("utf-8")
    INDEX.write_bytes((b"\xef\xbb\xbf" if bom else b"") + body)
    print(f"\n{added} series added; index now has {len(index)} societies.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
