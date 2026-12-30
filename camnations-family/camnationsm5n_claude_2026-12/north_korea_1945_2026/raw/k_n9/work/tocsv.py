import sys, re
NODES=[("H","Helm"),("Sh","Shield"),("L","Lore"),("St","Stewards"),("Cr","Craft"),("Ha","Hands"),("Ar","Archive"),("F","Flow")]
HDR="Society,Year,Node,Coherence,Capacity,Stress,Abstraction"
def parse(path):
    rows={}
    for line in open(path):
        line=line.strip()
        if not line: continue
        y,rest=line.split(":",1); y=int(y)
        parts=[p.strip() for p in rest.split(";")]
        assert len(parts)==8,(y,parts)
        out=[]
        for (ab,name),p in zip(NODES,parts):
            t=p.split(); assert t[0]==ab,(y,p); assert len(t)==5,(y,p)
            for v in t[1:]:
                assert v=="NA" or 1<=int(v)<=10,(y,p)
            out.append(f"North Korea,{y},{name},{','.join(t[1:])}")
        rows[y]=out
    return rows
grid, out, y0, y1 = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
rows=parse(grid)
assert sorted(rows)==list(range(y0,y1+1)),sorted(rows)
with open(out,"w") as f:
    f.write(HDR+"\n")
    for y in range(y0,y1+1):
        for r in rows[y]: f.write(r+"\n")
