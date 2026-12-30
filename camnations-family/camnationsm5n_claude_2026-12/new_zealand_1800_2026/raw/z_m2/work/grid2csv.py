#!/usr/bin/env python3
"""Convert grid_*.txt (lines: YEAR g1..g8, groups CKSA, X=10, N=NA) into CSV part files."""
import glob, os, sys
NODES = ["Helm","Shield","Lore","Stewards","Craft","Hands","Archive","Flow"]
PARTS = [(1800,1825),(1826,1850),(1851,1873),(1874,1897),(1898,1925),(1926,1954),(1955,1978),(1979,2012),(2013,2026)]
here = os.path.dirname(os.path.abspath(__file__))
out = os.path.dirname(here)
def val(ch):
    if ch == 'X': return '10'
    if ch == 'N': return 'NA'
    if ch in '123456789': return ch
    raise ValueError(ch)
rows = {}
for fn in sorted(glob.glob(os.path.join(here, 'grid_*.txt'))):
    for ln, line in enumerate(open(fn), 1):
        line = line.split('#',1)[0].strip()
        if not line: continue
        parts = line.split()
        y = int(parts[0]); g = parts[1:]
        if len(g) != 8 or any(len(x) != 4 for x in g):
            sys.exit(f"bad line {fn}:{ln}: {line}")
        if y in rows: sys.exit(f"duplicate year {y}")
        rows[y] = [[val(c) for c in x] for x in g]
HDR = "Society,Year,Node,Coherence,Capacity,Stress,Abstraction\n"
def lines(a, b):
    o = []
    for y in range(a, b+1):
        if y not in rows: continue
        for n, v in zip(NODES, rows[y]):
            o.append(f"New Zealand,{y},{n},{','.join(v)}\n")
    return o
written = []
for a, b in PARTS:
    if all(y in rows for y in range(a, b+1)):
        with open(os.path.join(out, f"part_{a}_{b}.csv"), 'w') as f:
            f.write(HDR); f.writelines(lines(a, b))
        written.append((a, b))
if len(written) == len(PARTS):
    with open(os.path.join(out, "1800_2026.csv"), 'w') as f:
        f.write(HDR); f.writelines(lines(1800, 2026))
print("parts written:", written)
