import sys, glob, os
W = "/mnt/project-files/new_zealand_1800_2026/raw/z_h5"
NODES = ["Helm","Shield","Lore","Stewards","Craft","Hands","Archive","Flow"]
HDR = "Society,Year,Node,Coherence,Capacity,Stress,Abstraction"
PARTS = [(1800,1825),(1826,1850),(1851,1873),(1874,1897),(1898,1925),(1926,1954),(1955,1978),(1979,2012),(2013,2026)]
def val(c):
    if c == "X": return "10"
    if c == "N": return "NA"
    if c in "123456789": return c
    raise ValueError(c)
grid = {}
for f in sorted(glob.glob(os.path.join(W, "work", "grid_*.txt"))):
    for line in open(f):
        line = line.strip()
        if not line: continue
        p = line.split()
        y = int(p[0]); g = p[1:]
        assert len(g) == 8 and all(len(x) == 4 for x in g), line
        assert y not in grid, y
        grid[y] = g
def rows(a, b):
    out = []
    for y in range(a, b+1):
        for n, g in zip(NODES, grid[y]):
            out.append("New Zealand,%d,%s,%s" % (y, n, ",".join(val(c) for c in g)))
    return out
allrows = []
for a, b in PARTS:
    if all(y in grid for y in range(a, b+1)):
        r = rows(a, b)
        open(os.path.join(W, "part_%d_%d.csv" % (a, b)), "w").write(HDR + "\n" + "\n".join(r) + "\n")
        allrows += r
        print("wrote part", a, b, len(r))
if len(allrows) == 227*8:
    open(os.path.join(W, "1800_2026.csv"), "w").write(HDR + "\n" + "\n".join(allrows) + "\n")
    print("wrote joined", len(allrows))
