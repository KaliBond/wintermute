"""Check coder files and keys for completeness before analysis. Exits non-zero on a hard error.
Usage: python analysis/validate.py --data DATA_DIR
"""
import argparse
import pathlib
import sys

import pandas as pd

from common import AGIL, CAMS_NODES, MILLER, load_assignments, load_code_map, load_items, load_key


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    d = pathlib.Path(ap.parse_args().data)
    items = load_items(d)
    ids = set(items["item_id"])
    ok = True
    for name, col, allowed in [("cams", "node", CAMS_NODES), ("agil", "agil", AGIL), ("miller", "subsystem", MILLER)]:
        k = load_key(d, name, col, allowed)
        if k is None:
            print(f"[warn] key_{name}.csv not found")
            if name == "cams":
                ok = False
            continue
        miss = ids - set(k)
        print(f"key_{name}: {len(k)} items, {len(miss)} missing")
        if miss and name == "cams":
            ok = False
    a = load_assignments(d, load_code_map(d))
    for run, g in a.groupby("coder_run"):
        cov = g["item_id"].nunique() / len(ids)
        dup = g["item_id"].duplicated().sum()
        k = g["group_label"].nunique()
        flag = "" if cov >= 0.95 and dup == 0 else "  <-- check"
        print(f"{run}: coverage {cov:.0%}, groups {k}, duplicates {dup}{flag}")
        if cov < 0.95:
            ok = False
    deps = d / "dependencies.csv"
    if deps.exists():
        dep = pd.read_csv(deps)
        unknown = (set(dep["source_item_id"]) | set(dep["target_item_id"])) - ids
        print(f"dependencies: {len(dep)} rows, {len(unknown)} unknown item ids")
        if unknown:
            ok = False
    else:
        print("[warn] dependencies.csv not found; H2 will be skipped")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
