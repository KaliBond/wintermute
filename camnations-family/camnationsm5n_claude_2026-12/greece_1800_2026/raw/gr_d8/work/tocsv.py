import sys, re, glob, os
NODES=[("H","Helm"),("Sh","Shield"),("L","Lore"),("St","Stewards"),("Cr","Craft"),("Ha","Hands"),("Ar","Archive"),("F","Flow")]
HDR="Society,Year,Node,Coherence,Capacity,Stress,Abstraction"
base=os.path.dirname(os.path.abspath(__file__))
grid={}
for fn in sorted(glob.glob(os.path.join(base,"grid_*.txt"))):
    for line in open(fn):
        line=line.strip()
        if not line or line.startswith("#"): continue
        y,rest=line.split(":",1); y=int(y)
        parts=[p.strip() for p in rest.split(";")]
        assert len(parts)==8,(y,parts)
        rows=[]
        for (ab,name),p in zip(NODES,parts):
            t=p.split()
            assert t[0]==ab,(y,p)
            v=t[1:]; assert len(v)==4,(y,p)
            for x in v: assert x=="NA" or 1<=int(x)<=10,(y,p)
            rows.append(f"Greece,{y},{name},{','.join(v)}")
        assert y not in grid; grid[y]=rows
parts=[(1800,1837),(1838,1851),(1852,1872),(1873,1887),(1888,1903),(1904,1929),(1930,1959),(1960,1985),(1986,2005),(2006,2026)]
out=os.path.dirname(base)
for a,b in parts:
    if all(y in grid for y in range(a,b+1)):
        with open(os.path.join(out,f"part_{a}_{b}.csv"),"w") as f:
            f.write(HDR+"\n")
            for y in range(a,b+1): f.write("\n".join(grid[y])+"\n")
        print("wrote",a,b)
if all(y in grid for y in range(1800,2027)):
    with open(os.path.join(out,"1800_2026.csv"),"w") as f:
        f.write(HDR+"\n")
        for y in range(1800,2027): f.write("\n".join(grid[y])+"\n")
    print("wrote full")
