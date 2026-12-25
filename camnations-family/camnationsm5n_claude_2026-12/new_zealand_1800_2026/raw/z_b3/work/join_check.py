import csv, sys
W = sys.argv[1]
parts = ["1800_1825","1826_1850","1851_1873","1874_1897","1898_1925","1926_1954","1955_1978","1979_2012","2013_2026"]
HDR = "Society,Year,Node,Coherence,Capacity,Stress,Abstraction"
lines = []
for p in parts:
    L = open(f"{W}/part_{p}.csv").read().splitlines()
    assert L[0] == HDR
    lines += L[1:]
open(f"{W}/1800_2026.csv","w").write(HDR + "\n" + "\n".join(lines) + "\n")
NODES = ["Helm","Shield","Lore","Stewards","Craft","Hands","Archive","Flow"]
rows = list(csv.reader(open(f"{W}/1800_2026.csv")))
assert ",".join(rows[0]) == HDR
data = rows[1:]
print("data rows", len(data))
assert len(data) == 1816
na = 0; i = 0
prev = {}
for y in range(1800, 2027):
    for n in NODES:
        r = data[i]; i += 1
        assert r[0] == "New Zealand" and int(r[1]) == y and r[2] == n, r
        assert len(r) == 7
        for v in r[3:]:
            if v == "NA": na += 1
            else: assert v.isdigit() and 1 <= int(v) <= 10, r
        if n in prev:
            for k, (a, b) in enumerate(zip(prev[n], r[3:])):
                if a != "NA" and b != "NA" and abs(int(a) - int(b)) >= 3:
                    print("jump>=3", y, n, "CKSA"[k], a, "->", b)
        prev[n] = r[3:]
print("NA count", na, "OK")
