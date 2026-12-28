import sys, glob, re
NODES = [("H","Helm"),("Sh","Shield"),("L","Lore"),("St","Stewards"),("Cr","Craft"),("Ha","Hands"),("Ar","Archive"),("F","Flow")]
HEADER = "Society,Year,Node,Coherence,Capacity,Stress,Abstraction"
def load(workdir):
    grid = {}
    for fn in sorted(glob.glob(workdir + "/grid_*.txt")):
        for line in open(fn):
            line = line.strip()
            if not line: continue
            y, rest = line.split(":", 1)
            y = int(y)
            parts = [p.strip() for p in rest.split(";")]
            assert len(parts) == 8, (y, parts)
            rows = []
            for (ab, name), p in zip(NODES, parts):
                toks = p.split()
                assert toks[0] == ab, (y, toks)
                vals = toks[1:]
                assert len(vals) == 4, (y, toks)
                for v in vals:
                    assert v == "NA" or (v.isdigit() and 1 <= int(v) <= 10), (y, v)
                rows.append(f"Syria,{y},{name},{','.join(vals)}")
            assert y not in grid, y
            grid[y] = rows
    return grid
if __name__ == "__main__":
    workdir, outdir, a, b = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    grid = load(workdir)
    out = [HEADER]
    for y in range(a, b + 1):
        out.extend(grid[y])
    fn = f"{outdir}/part_{a}_{b}.csv" if not (a == 1800 and b == 2026) else f"{outdir}/1800_2026.csv"
    open(fn, "w").write("\n".join(out) + "\n")
    print(fn, len(out) - 1)
