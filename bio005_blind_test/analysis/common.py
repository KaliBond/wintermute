"""Shared helpers for the CAMS BIO-005 blind test.

Scoring is separate from calculation: coders and key sessions only write raw CSVs.
Everything numeric is computed here.
"""
import hashlib
import json
import pathlib

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]

CAMS_NODES = ["Helm", "Shield", "Lore", "Stewards", "Craft", "Hands", "Archive", "Flow"]
AGIL = ["A", "G", "I", "L"]
MILLER = [
    "reproducer", "boundary", "ingestor", "distributor", "converter", "producer",
    "matter_energy_storage", "extruder", "motor", "supporter", "input_transducer",
    "internal_transducer", "channel_and_net", "timer", "decoder", "associator",
    "memory", "decider", "encoder", "output_transducer",
]
DOMAINS = ["cell", "colony", "institution"]

# One colour per function, used in every figure and still.
NODE_COLOURS = {
    "Helm": "#c0392b", "Shield": "#7f8c8d", "Lore": "#8e44ad", "Stewards": "#d4a017",
    "Craft": "#e67e22", "Hands": "#27ae60", "Archive": "#2c3e50", "Flow": "#2e86c1",
}
DOMAIN_COLOURS = {"cell": "#16a085", "colony": "#b9770e", "institution": "#5b2c6f"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_items(data_dir):
    items = pd.read_csv(pathlib.Path(data_dir) / "items.csv")
    need = {"item_id", "domain", "text", "citation"}
    missing = need - set(items.columns)
    if missing:
        raise ValueError(f"items.csv missing columns {missing}")
    bad = set(items["domain"]) - set(DOMAINS)
    if bad:
        raise ValueError(f"unknown domains {bad}")
    if items["item_id"].duplicated().any():
        raise ValueError("duplicate item_id in items.csv")
    return items.reset_index(drop=True)


def load_key(data_dir, name, column, allowed):
    """Load a sealed key (keys/key_<name>.csv with item_id,<column>)."""
    path = pathlib.Path(data_dir) / "keys" / f"key_{name}.csv"
    if not path.exists():
        return None
    k = pd.read_csv(path)
    bad = set(k[column]) - set(allowed)
    if bad:
        raise ValueError(f"{path.name}: labels outside the scheme: {bad}")
    return dict(zip(k["item_id"], k[column]))


def load_assignments(data_dir, code_map):
    """Read every coder CSV in assignments/ and map item_code back to item_id.

    Each file: assignments/<coder_id>__<provider>__<model>__run<k>.csv with columns item_code,group_label.
    """
    adir = pathlib.Path(data_dir) / "assignments"
    frames = []
    for f in sorted(adir.glob("*.csv")):
        df = pd.read_csv(f, dtype=str)
        df.columns = [c.strip().lower() for c in df.columns]
        if not {"item_code", "group_label"} <= set(df.columns):
            raise ValueError(f"{f.name}: needs item_code,group_label")
        parts = f.stem.split("__")
        df["coder_run"] = f.stem
        df["coder_id"] = parts[0]
        df["provider"] = parts[1] if len(parts) > 1 else "unknown"
        df["item_code"] = df["item_code"].str.strip()
        df["group_label"] = df["group_label"].astype(str).str.strip()
        frames.append(df[["coder_run", "coder_id", "provider", "item_code", "group_label"]])
    if not frames:
        raise FileNotFoundError("no coder files in assignments/")
    a = pd.concat(frames, ignore_index=True)
    a["item_id"] = a["item_code"].map(code_map)
    unknown = a["item_id"].isna().sum()
    if unknown:
        raise ValueError(f"{unknown} assignment rows have unknown item_code")
    return a


def load_code_map(data_dir):
    m = pd.read_csv(pathlib.Path(data_dir) / "item_code_map.csv", dtype=str)
    return dict(zip(m["item_code"], m["item_id"]))


def write_json(obj, path):
    def conv(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))
    pathlib.Path(path).write_text(json.dumps(obj, indent=2, default=conv))
