"""Build juno/v3/frozen_hits_v1.json from CAMS_Signature_Pack_v1.md.

Records the frozen-threshold run's hits exactly as published (prereg 1b9b9f1,
results 58fcaaf). Nothing is recomputed. Draft-only entries are skipped.
Usage: python3 scripts/build_frozen_hits.py
"""
import json, re, pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC = ROOT / "juno/v3/CAMS_Signature_Pack_v1.md"
OUT = ROOT / "juno/v3/frozen_hits_v1.json"
FROZEN = ["Archive amnesia", "Helm Incompetence", "Helm isolation", "Shield inversion",
          "Late abstraction collapse", "Narrative–material gap"]

def years(text):
    out = []
    for part in re.split(r",\s*", text.strip()):
        m = re.fullmatch(r"(\d{4})(?:–(\d{4}))?", part.strip())
        if m:
            a = int(m.group(1)); b = int(m.group(2) or a)
            out.extend(range(a, b + 1))
    return out

md = SRC.read_text(encoding="utf-8")
sigs, hits, windows, constant = {}, {}, {}, {}

# Per-signature sections: face, frozen rule, counts, named windows, constant firers
for name in FROZEN:
    m = re.search(r"### " + re.escape(name) + r"\n(.*?)(?=\n### |\n## )", md, re.S)
    body = m.group(1)
    face = re.search(r"^\*(.+?)\*$", body, re.M)
    rule = re.search(r"\*\*Rule\.\*\*.*?Frozen: (.+?)$", body, re.M)
    counts = re.search(r"\*\*Counts\.\*\*\s*Frozen: ([^.]+)\.", body)
    sigs[name] = {"face": face.group(1) if face else "",
                  "rule": rule.group(1).strip() if rule else "",
                  "counts": counts.group(1).strip() if counts else ""}
    windows[name] = []
    for w in re.finditer(r"^- (.+?) (\d{4})(?:–(\d{4}))?: (SURVIVED|did not survive)(?: \((.+?)\))?$", body, re.M):
        windows[name].append({"society": w.group(1), "start": int(w.group(2)),
                              "end": int(w.group(3) or w.group(2)),
                              "survived": w.group(4) == "SURVIVED",
                              "fired": years(w.group(5) or "")})
    constant[name] = sorted(set(re.findall(r"^\| (.+?) ⚑ constant firer \|", body, re.M)))

# By-nation index: frozen hits only (lines without the [draft only] prefix)
idx = md.split("## By-nation index", 1)[1]
for block in re.finditer(r"### (.+?)\n(.*?)(?=\n### |\Z)", idx, re.S):
    soc = re.sub(r"\s*\((STEP)\)$", "", block.group(1).strip())
    for line in block.group(2).splitlines():
        m = re.match(r"^- (?!\[draft only\])(.+?): (.+)$", line)
        if m and m.group(1) in FROZEN:
            hits.setdefault(soc, {})[m.group(1)] = years(m.group(2))

step = sorted(re.sub(r"\s*\(STEP\)$", "", s) for s in re.findall(r"### (.+? \(STEP\))", idx))
data = {"source": "juno/v3/CAMS_Signature_Pack_v1.md",
        "run": "Frozen-threshold run, prereg commit 1b9b9f1, results 58fcaaf",
        "exclusions": "Frozen-run exclusions: Denmark, India, Turkey, Israel before 2015, Canada and Thailand.",
        "step_coded": step, "signatures": sigs, "windows": windows,
        "constant_firers": constant, "hits": hits}
OUT.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
n = sum(len(v) for s in hits.values() for v in s.values())
print(f"{OUT.relative_to(ROOT)}: {len(hits)} societies, {n} firing years")
for k in FROZEN:
    print(f"  {k}: {sum(len(s.get(k, [])) for s in hits.values())} years; counts line: {sigs[k]['counts']}")
