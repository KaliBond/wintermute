import sys, glob, re, os
here = os.path.dirname(os.path.abspath(__file__))
out = os.path.dirname(here)
codes = ["H","Sh","L","St","Cr","Ha","Ar","F"]
names = ["Helm","Shield","Lore","Stewards","Craft","Hands","Archive","Flow"]
grid = {}
for fn in sorted(glob.glob(os.path.join(here, "grid_*.txt"))):
    for line in open(fn):
        line = line.strip()
        if not line: continue
        y, rest = line.split(":", 1)
        y = int(y)
        assert y not in grid, y
        parts = [p.strip().split() for p in rest.split(";")]
        assert [p[0] for p in parts] == codes, (y, parts)
        for p in parts:
            assert len(p) == 5, (y, p)
            for v in p[1:]:
                assert v == "NA" or (v.isdigit() and 1 <= int(v) <= 10), (y, p)
        grid[y] = [p[1:] for p in parts]
HEADER = "Society,Year,Node,Coherence,Capacity,Stress,Abstraction"
ranges = [(1800,1827),(1828,1852),(1853,1879),(1880,1903),(1904,1929),(1930,1954),(1955,1971),(1972,1996),(1997,2011),(2012,2026)]
def rows(a,b):
    r=[]
    for y in range(a,b+1):
        for n,v in zip(names, grid[y]):
            r.append("Lebanon,%d,%s,%s" % (y, n, ",".join(v)))
    return r
done = []
for a,b in ranges:
    if all(y in grid for y in range(a,b+1)):
        with open(os.path.join(out, "part_%d_%d.csv" % (a,b)), "w") as f:
            f.write(HEADER+"\n"+"\n".join(rows(a,b))+"\n")
        done.append((a,b))
print("parts written:", done)
if len(done) == len(ranges):
    allrows = []
    for a,b in ranges: allrows += rows(a,b)
    with open(os.path.join(out, "1800_2026.csv"), "w") as f:
        f.write(HEADER+"\n"+"\n".join(allrows)+"\n")
    print("joined rows:", len(allrows))
