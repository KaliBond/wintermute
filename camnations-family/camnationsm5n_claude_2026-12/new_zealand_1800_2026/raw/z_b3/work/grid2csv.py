import sys
NODES = ["Helm","Shield","Lore","Stewards","Craft","Hands","Archive","Flow"]
HDR = "Society,Year,Node,Coherence,Capacity,Stress,Abstraction"
def val(ch):
    if ch == "X": return "10"
    if ch == "N": return "NA"
    if ch in "123456789": return ch
    raise ValueError(ch)
def convert(grid, out, y0, y1):
    rows = []
    years = []
    for line in open(grid):
        line = line.strip()
        if not line: continue
        parts = line.split()
        y = int(parts[0]); g = parts[1:]
        assert len(g) == 8, line
        years.append(y)
        for node, grp in zip(NODES, g):
            assert len(grp) == 4, line
            rows.append(f"New Zealand,{y},{node}," + ",".join(val(c) for c in grp))
    assert years == list(range(y0, y1 + 1)), (grid, years[:3], years[-3:])
    with open(out, "w") as f:
        f.write(HDR + "\n" + "\n".join(rows) + "\n")
    print(out, len(rows))
if __name__ == "__main__":
    convert(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
