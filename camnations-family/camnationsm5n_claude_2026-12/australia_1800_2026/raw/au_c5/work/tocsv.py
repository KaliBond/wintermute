import sys, re
NODES = [("H","Helm"),("Sh","Shield"),("L","Lore"),("St","Stewards"),("Cr","Craft"),("Ha","Hands"),("Ar","Archive"),("F","Flow")]
def parse(paths):
    rows = {}
    for p in paths:
        for line in open(p):
            line = line.strip()
            if not line: continue
            y, rest = line.split(":", 1)
            y = int(y)
            parts = [s.strip() for s in rest.split(";")]
            assert len(parts) == 8, (y, parts)
            vals = []
            for (ab, name), part in zip(NODES, parts):
                t = part.split()
                assert t[0] == ab, (y, t)
                assert len(t) == 5, (y, t)
                for v in t[1:]:
                    assert v == "NA" or 1 <= int(v) <= 10, (y, v)
                vals.append((name, t[1:]))
            assert y not in rows, y
            rows[y] = vals
    return rows
def write(rows, lo, hi, out):
    with open(out, "w") as f:
        f.write("Society,Year,Node,Coherence,Capacity,Stress,Abstraction\n")
        for y in range(lo, hi + 1):
            for name, v in rows[y]:
                f.write("Australia,%d,%s,%s\n" % (y, name, ",".join(v)))
if __name__ == "__main__":
    lo, hi, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    rows = parse(sys.argv[4:])
    write(rows, lo, hi, out)
