import sys,re
NODES=[("H","Helm"),("Sh","Shield"),("L","Lore"),("St","Stewards"),("Cr","Craft"),("Ha","Hands"),("Ar","Archive"),("F","Flow")]
grid, out, y0, y1 = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
rows={}
for f in grid.split(","):
    for line in open(f):
        line=line.strip()
        if not line: continue
        yr,rest=line.split(":",1)
        parts=[p.strip() for p in rest.split(";")]
        assert len(parts)==8,(yr,parts)
        vals=[]
        for (ab,name),p in zip(NODES,parts):
            t=p.split()
            assert t[0]==ab,(yr,p)
            assert len(t)==5,(yr,p)
            for v in t[1:]:
                assert v=="NA" or 1<=int(v)<=10,(yr,p)
            vals.append((name,t[1:]))
        rows[int(yr)]=vals
with open(out,"w",encoding="utf-8") as o:
    o.write("Society,Year,Node,Coherence,Capacity,Stress,Abstraction\n")
    for y in range(y0,y1+1):
        for name,v in rows[y]:
            o.write("Türkiye,%d,%s,%s\n"%(y,name,",".join(v)))
print("ok",out)
