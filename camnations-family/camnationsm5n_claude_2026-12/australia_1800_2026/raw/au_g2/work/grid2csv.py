import sys, re
NODES = [("H","Helm"),("Sh","Shield"),("L","Lore"),("St","Stewards"),("Cr","Craft"),("Ha","Hands"),("Ar","Archive"),("F","Flow")]
HEADER = "Society,Year,Node,Coherence,Capacity,Stress,Abstraction"
def parse(path):
    rows = []
    for line in open(path):
        line = line.strip()
        if not line: continue
        year, rest = line.split(":", 1)
        parts = [p.strip() for p in rest.split(";")]
        assert len(parts) == 8, (year, parts)
        for (abbr, name), p in zip(NODES, parts):
            toks = p.split()
            assert toks[0] == abbr, (year, p)
            vals = toks[1:]
            assert len(vals) == 4, (year, p)
            for v in vals:
                assert v == "NA" or (v.isdigit() and 1 <= int(v) <= 10), (year, p)
            rows.append(["Australia", year.strip(), name] + vals)
    return rows
out, ins = sys.argv[1], sys.argv[2:]
rows = []
for p in ins: rows += parse(p)
with open(out, "w") as f:
    f.write(HEADER + "\n")
    for r in rows: f.write(",".join(r) + "\n")
print(out, len(rows))
