import sys, glob, re
NODES=[("H","Helm"),("Sh","Shield"),("L","Lore"),("St","Stewards"),("Cr","Craft"),("Ha","Hands"),("Ar","Archive"),("F","Flow")]
HDR="Society,Year,Node,Coherence,Capacity,Stress,Abstraction"
def load():
    g={}
    for fn in sorted(glob.glob("/mnt/project-files/lebanon_1800_2026/raw/lb_w3/work/grid_*.txt")):
        for line in open(fn):
            line=line.strip()
            if not line: continue
            y,rest=line.split(":",1); y=int(y)
            parts=[p.strip() for p in rest.split(";")]
            assert len(parts)==8,(y,parts)
            rows=[]
            for (ab,name),p in zip(NODES,parts):
                t=p.split(); assert t[0]==ab,(y,p); assert len(t)==5,(y,p)
                for v in t[1:]: assert v=="NA" or 1<=int(v)<=10,(y,p)
                rows.append(f"Lebanon,{y},{name},{t[1]},{t[2]},{t[3]},{t[4]}")
            assert y not in g; g[y]=rows
    return g
g=load()
a,b=int(sys.argv[1]),int(sys.argv[2])
out=sys.argv[3]
with open(out,"w") as f:
    f.write(HDR+"\n")
    for y in range(a,b+1):
        for r in g[y]: f.write(r+"\n")
print(out, (b-a+1)*8)
