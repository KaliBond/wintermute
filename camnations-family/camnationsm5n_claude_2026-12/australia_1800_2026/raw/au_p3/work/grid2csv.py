import sys, re
NODES = [("H","Helm"),("Sh","Shield"),("L","Lore"),("St","Stewards"),("Cr","Craft"),("Ha","Hands"),("Ar","Archive"),("F","Flow")]
HEADER = "Society,Year,Node,Coherence,Capacity,Stress,Abstraction"
def parse(path):
    out = {}
    for line in open(path):
        line = line.strip()
        if not line: continue
        y, rest = line.split(":", 1)
        y = int(y)
        parts = [p.strip() for p in rest.split(";")]
        assert len(parts) == 8, (y, parts)
        rows = []
        for (abbr, name), p in zip(NODES, parts):
            toks = p.split()
            assert toks[0] == abbr, (y, toks)
            vals = toks[1:]
            assert len(vals) == 4, (y, toks)
            for v in vals:
                assert v == "NA" or (v.isdigit() and 1 <= int(v) <= 10), (y, v)
            rows.append(f"Australia,{y},{name},{','.join(vals)}")
        assert y not in out
        out[y] = rows
    return out
# usage: grid2csv.py out.csv start end grid1 [grid2 ...]
outp, start, end = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
data = {}
for g in sys.argv[4:]:
    data.update(parse(g))
with open(outp, "w") as f:
    f.write(HEADER + "\n")
    for y in range(start, end + 1):
        assert y in data, f"missing {y}"
        for r in data[y]:
            f.write(r + "\n")
print(outp, "ok")
