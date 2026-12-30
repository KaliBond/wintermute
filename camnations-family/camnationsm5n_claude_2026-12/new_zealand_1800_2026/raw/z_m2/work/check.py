import csv, sys
NODES = ["Helm","Shield","Lore","Stewards","Craft","Hands","Archive","Flow"]
rows = list(csv.reader(open(sys.argv[1])))
assert rows[0] == "Society,Year,Node,Coherence,Capacity,Stress,Abstraction".split(','), rows[0]
d = rows[1:]
print("data rows", len(d))
assert len(d) == 1816
na = 0; i = 0
prev = {}
jumps = []
for y in range(1800, 2027):
    for n in NODES:
        r = d[i]; i += 1
        assert r[0] == "New Zealand" and int(r[1]) == y and r[2] == n, r
        for v in r[3:]:
            if v == "NA": na += 1
            else: assert v.isdigit() and 1 <= int(v) <= 10, r
        if n in prev:
            for k, (a, b) in enumerate(zip(prev[n], r[3:])):
                if a != "NA" and b != "NA" and abs(int(a) - int(b)) >= 2:
                    jumps.append((y, n, "CKSA"[k], a, b))
        prev[n] = r[3:]
print("NA count", na)
print("jumps>=2:", jumps)
