import sys, glob, re
NODES = [("H","Helm"),("Sh","Shield"),("L","Lore"),("St","Stewards"),("Cr","Craft"),("Ha","Hands"),("Ar","Archive"),("F","Flow")]
PARTS = [(1800,1844),(1845,1865),(1866,1884),(1885,1907),(1908,1934),(1935,1959),(1960,1984),(1985,2011),(2012,2026)]
HDR = "Society,Year,Node,Coherence,Capacity,Stress,Abstraction"
base = "/mnt/project-files/australia_1800_2026/raw/au_x9/"
grid = {}
for f in sorted(glob.glob(base + "work/grid_*.txt")):
    for line in open(f):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        y, rest = line.split(":", 1)
        y = int(y)
        assert y not in grid, y
        segs = [s.strip() for s in rest.split(";")]
        assert len(segs) == 8, (y, segs)
        rows = []
        for (ab, name), seg in zip(NODES, segs):
            t = seg.split()
            assert t[0] == ab, (y, seg)
            vals = t[1:]
            assert len(vals) == 4, (y, seg)
            for v in vals:
                assert v == "NA" or (v.isdigit() and 1 <= int(v) <= 10), (y, seg)
            rows.append("Australia,%d,%s,%s" % (y, name, ",".join(vals)))
        grid[y] = rows
which = sys.argv[1:] 
allrows = []
for a, b in PARTS:
    if all(y in grid for y in range(a, b + 1)):
        rows = [r for y in range(a, b + 1) for r in grid[y]]
        open(base + "part_%d_%d.csv" % (a, b), "w").write(HDR + "\n" + "\n".join(rows) + "\n")
        print("wrote part", a, b, len(rows))
        allrows += rows
    else:
        allrows = None if allrows is None else allrows
        missing = [y for y in range(a, b + 1) if y not in grid]
        if any(y in grid for y in range(a,b+1)):
            print("incomplete part", a, b, "missing", missing[:5])
        allrows = None
        break
if allrows is not None and len(allrows) == 227 * 8:
    open(base + "1800_2026.csv", "w").write(HDR + "\n" + "\n".join(allrows) + "\n")
    print("wrote joined", len(allrows))
