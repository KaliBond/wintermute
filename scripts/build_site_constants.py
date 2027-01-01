"""Write corpus counts in site-constants.js and llms.txt from datasets.json.

Usage (from repo root):  python scripts/build_site_constants.py
Also called by scripts/build_site_index.py.

datasets.json is the source of truth for the published cleaned_datasets corpus:
  SOCIETIES      unique society labels
  INDEX_SERIES   dataset files (total_files), including envelopes
  INDEX_RECORDS  node-year records (total_records)

Other measures stay separate: the JUNO 48-society panel, and cams_index.json.
"""
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)

DATASETS = "datasets.json"
CONSTANTS = "site-constants.js"
LLMS = "llms.txt"


def corpus_figures():
    data = json.load(open(DATASETS, encoding="utf-8"))
    datasets = data["datasets"]
    files = data["total_files"]
    records = data["total_records"]
    societies = len({d["society"] for d in datasets})
    if files != len(datasets):
        sys.exit(f"ERROR: datasets.json total_files {files} != listed files {len(datasets)}")
    record_sum = sum(d.get("records") or 0 for d in datasets)
    if records != record_sum:
        sys.exit(f"ERROR: datasets.json total_records {records} != record sum {record_sum}")
    return {
        "societies": societies,
        "files": files,
        "records": records,
        "generated": data.get("generated") or "",
    }


def replace_const(src, name, value):
    pattern = rf"^(\s*{name}:\s*)([^,\n]+)(,.*)$"
    new, n = re.subn(pattern, rf"\g<1>{value}\3", src, count=1, flags=re.M)
    if n != 1:
        sys.exit(f"ERROR: could not update {name} in {CONSTANTS}")
    return new


def write_constants(fig):
    src = open(CONSTANTS, encoding="utf-8").read()
    src = replace_const(src, "SOCIETIES", str(fig["societies"]))
    src = replace_const(src, "INDEX_SERIES", str(fig["files"]))
    src = replace_const(src, "INDEX_RECORDS", str(fig["records"]))
    src = re.sub(
        r" \* Sources\n(?: \*.*\n)+",
        " * Sources\n"
        " *   SOCIETIES / INDEX_SERIES / INDEX_RECORDS  →  datasets.json\n"
        " *     SOCIETIES      unique society labels\n"
        " *     INDEX_SERIES   dataset files (total_files), including envelopes\n"
        " *     INDEX_RECORDS  node-year records (total_records)\n"
        " *   Other counts stay separate: JUNO 48-society panel; cams_index.json series.\n"
        " *   VALIDATED_DATASETS            →  datasets.html audit, Stress-column pass\n"
        " *   FRAMEWORK_VERSION             →  README.md badge + research-diary.html tags\n"
        " *   OPERATORS_EXTENSION           →  cams-explorer.html, cams-interpreter.html\n",
        src,
        count=1,
    )
    src = re.sub(
        r"  // ── Corpus \(from [^)]+\) ─+",
        "  // ── Corpus (from datasets.json) ──────────────────────────────────────────",
        src,
        count=1,
    )
    src = re.sub(
        r"(  SOCIETIES:\s+\d+,\s+// ).*",
        rf"\g<1>Unique society labels in datasets.json",
        src,
        count=1,
    )
    src = re.sub(
        r"(  INDEX_SERIES:\s+\d+,\s+// ).*",
        rf"\g<1>Dataset files in datasets.json, including envelopes",
        src,
        count=1,
    )
    src = re.sub(
        r"(  INDEX_RECORDS:\s+\d+,\s+// ).*",
        rf"\g<1>Node-year records in datasets.json",
        src,
        count=1,
    )
    open(CONSTANTS, "w", encoding="utf-8", newline="\n").write(src)


def write_llms(fig):
    if not os.path.exists(LLMS):
        return
    src = open(LLMS, encoding="utf-8").read()
    records = f"{fig['records']:,}"
    src = re.sub(
        r"^\d+ societies · [\d,]+\+? records · fully open CSV datasets$",
        f"{fig['societies']} societies · {records} records · {fig['files']} dataset files · fully open CSV datasets",
        src,
        count=1,
        flags=re.M,
    )
    src = re.sub(
        r"(- \[Public Datasets\]\(https://neuralnations.org/datasets.html\) — free CSV downloads, ).*",
        rf"\g<1>{fig['societies']} societies, {fig['files']} dataset files, {records} records",
        src,
        count=1,
    )
    open(LLMS, "w", encoding="utf-8", newline="\n").write(src)


def main():
    fig = corpus_figures()
    write_constants(fig)
    write_llms(fig)
    print(
        f"corpus from datasets.json ({fig['generated']}): "
        f"{fig['societies']} societies, {fig['files']} dataset files, {fig['records']:,} records"
    )


if __name__ == "__main__":
    main()
