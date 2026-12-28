import sys, glob
S = sys.argv[1]
NODES = ["Helm","Shield","Lore","Stewards","Craft","Hands","Archive","Flow"]
H = "Society,Year,Node,Coherence,Capacity,Stress,Abstraction"
parts = [(1800,1828),(1829,1851),(1852,1873),(1874,1894),(1895,1912),(1913,1934),(1935,1955),(1956,1977),(1978,1995),(1996,2018),(2019,2026)]
def chk(fn, a, b):
    L = open(fn).read().splitlines()
    assert L[0] == H and L.count(H) == 1, fn
    rows = L[1:]
    assert len(rows) == (b-a+1)*8, (fn, len(rows))
    na = 0
    for i, r in enumerate(rows):
        f = r.split(",")
        assert len(f) == 7 and f[0] == "Syria", r
        assert int(f[1]) == a + i//8 and f[2] == NODES[i%8], r
        for v in f[3:]:
            if v == "NA": na += 1
            else: assert 1 <= int(v) <= 10, r
    return rows, na
allrows = []
for a, b in parts:
    rows, _ = chk(f"{S}/part_{a}_{b}.csv", a, b); allrows += rows
rows, na = chk(f"{S}/1800_2026.csv", 1800, 2026)
assert rows == allrows
print("OK rows", len(rows), "NA", na)
