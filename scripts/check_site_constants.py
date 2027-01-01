"""Fail if public corpus counts drift from datasets.json.

Usage (from repo root):  python scripts/check_site_constants.py
"""
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)

CURRENT_PAGES = [
    "site-constants.js",
    "llms.txt",
    "faq.html",
    "start-here.html",
    "seshat-explorer.html",
    "results.html",
    "explore.html",
    "contact.html",
    "about.html",
    "research.html",
    "complex-adaptive-humans-24.html",
    "research-diary.html",
    "grok.html",
]

# Current-facing claims only. Dated diary and newsletter snapshots may keep old figures.
STALE = [
    (re.compile(r"39,?351"), "old record count 39,351"),
    (re.compile(r"\b38 societies\b"), "old society count 38 societies"),
    (re.compile(r"\b45 series\b"), "old series count 45 series"),
    (re.compile(r"\b45 historical series\b"), "old series count 45 historical series"),
    (re.compile(r"30,856"), "old record count 30,856"),
]


def figures():
    data = json.load(open("datasets.json", encoding="utf-8"))
    return {
        "SOCIETIES": len({d["society"] for d in data["datasets"]}),
        "INDEX_SERIES": data["total_files"],
        "INDEX_RECORDS": data["total_records"],
    }


def const_value(src, name):
    m = re.search(rf"^\s*{name}:\s*([^,\n]+),", src, re.M)
    if not m:
        sys.exit(f"ERROR: {name} missing from site-constants.js")
    raw = m.group(1).strip().strip('"')
    return int(raw) if raw.isdigit() else raw


def main():
    fig = figures()
    src = open("site-constants.js", encoding="utf-8").read()
    errors = []
    for key, expected in fig.items():
        got = const_value(src, key)
        if got != expected:
            errors.append(f"site-constants.js {key} is {got}, datasets.json has {expected}")

    current_needles = {
        "faq.html": [str(fig["SOCIETIES"]), f"{fig['INDEX_RECORDS']:,}", str(fig["INDEX_SERIES"])],
        "start-here.html": [str(fig["SOCIETIES"]), f"{fig['INDEX_RECORDS']:,}", str(fig["INDEX_SERIES"])],
        "llms.txt": [str(fig["SOCIETIES"]), f"{fig['INDEX_RECORDS']:,}", str(fig["INDEX_SERIES"])],
        "seshat-explorer.html": [str(fig["SOCIETIES"]), f"{fig['INDEX_RECORDS']:,}", str(fig["INDEX_SERIES"])],
    }
    for path, needles in current_needles.items():
        text = open(path, encoding="utf-8").read()
        for needle in needles:
            if needle not in text:
                errors.append(f"{path} does not contain current corpus figure {needle}")

    # research-diary current notes only: the reading-note block and the datasets link.
    diary = open("research-diary.html", encoding="utf-8").read()
    reading = re.search(r"<strong>Reading note:</strong>.*?</p>", diary, re.S)
    note = reading.group(0) if reading else ""
    datasets_link = re.search(r"Open datasets:.*?</a>", diary, re.S)
    current_diary = note + "\n" + (datasets_link.group(0) if datasets_link else "")
    for needle in (str(fig["SOCIETIES"]), f"{fig['INDEX_RECORDS']:,}", str(fig["INDEX_SERIES"])):
        if needle not in current_diary:
            errors.append(f"research-diary.html current reading note missing {needle}")

    for path in CURRENT_PAGES:
        text = open(path, encoding="utf-8").read()
        scan = text
        if path == "research-diary.html":
            scan = current_diary
        if path == "grok.html":
            # Keep dated snapshot cards; check the current website line only.
            m = re.search(r"<strong>Website:</strong>.*", text)
            scan = m.group(0) if m else text
        for cre, label in STALE:
            if cre.search(scan):
                errors.append(f"{path} still has {label}")

    if errors:
        print("Corpus count check failed:")
        for e in errors:
            print(" ", e)
        sys.exit(1)
    print(
        f"corpus counts match datasets.json: "
        f"{fig['SOCIETIES']} societies, {fig['INDEX_SERIES']} dataset files, {fig['INDEX_RECORDS']:,} records"
    )


if __name__ == "__main__":
    main()
