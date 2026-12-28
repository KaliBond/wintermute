import sys, glob, os, re

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK = os.path.join(BASE, "work")
HEADER = "Society,Year,Node,Coherence,Capacity,Stress,Abstraction"
NODES = [("H", "Helm"), ("Sh", "Shield"), ("L", "Lore"), ("St", "Stewards"),
         ("Cr", "Craft"), ("Ha", "Hands"), ("Ar", "Archive"), ("F", "Flow")]
PARTS = [(1800, 1828), (1829, 1851), (1852, 1873), (1874, 1894), (1895, 1912),
         (1913, 1934), (1935, 1955), (1956, 1977), (1978, 1995), (1996, 2018),
         (2019, 2026)]


def load():
    grid = {}
    for fn in sorted(glob.glob(os.path.join(WORK, "grid_*.txt"))):
        for line in open(fn):
            line = line.strip()
            if not line:
                continue
            y, rest = line.split(":", 1)
            y = int(y)
            if y in grid:
                raise SystemExit(f"duplicate year {y}")
            segs = [s.strip() for s in rest.split(";")]
            if len(segs) != 8:
                raise SystemExit(f"year {y}: {len(segs)} nodes")
            rows = []
            for (ab, name), seg in zip(NODES, segs):
                toks = seg.split()
                if toks[0] != ab or len(toks) != 5:
                    raise SystemExit(f"year {y}: bad seg {seg}")
                vals = toks[1:]
                for v in vals:
                    if v != "NA" and not (v.isdigit() and 1 <= int(v) <= 10):
                        raise SystemExit(f"year {y}: bad value {v}")
                rows.append(f"Syria,{y},{name}," + ",".join(vals))
            grid[y] = rows
    return grid


def main():
    grid = load()
    written = []
    for a, b in PARTS:
        if all(y in grid for y in range(a, b + 1)):
            fn = os.path.join(BASE, f"part_{a}_{b}.csv")
            with open(fn, "w") as f:
                f.write(HEADER + "\n")
                for y in range(a, b + 1):
                    f.write("\n".join(grid[y]) + "\n")
            written.append(fn)
    if all(y in grid for y in range(1800, 2027)):
        with open(os.path.join(BASE, "1800_2026.csv"), "w") as f:
            f.write(HEADER + "\n")
            for y in range(1800, 2027):
                f.write("\n".join(grid[y]) + "\n")
        written.append("1800_2026.csv")
    print("\n".join(written))


main()
