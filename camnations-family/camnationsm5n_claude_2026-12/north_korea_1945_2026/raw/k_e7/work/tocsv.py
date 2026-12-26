import sys,re,glob
nodes=[("H","Helm"),("Sh","Shield"),("L","Lore"),("St","Stewards"),("Cr","Craft"),("Ha","Hands"),("Ar","Archive"),("F","Flow")]
def load():
    d={}
    for f in sorted(glob.glob(sys.argv[1]+"/grid_*.txt")):
        for line in open(f):
            line=line.strip()
            if not line: continue
            y,rest=line.split(":",1); y=int(y)
            parts=[p.strip().split() for p in rest.split(";")]
            assert len(parts)==8,(y,parts)
            row=[]
            for (ab,name),p in zip(nodes,parts):
                assert p[0]==ab,(y,p); assert len(p)==5,(y,p)
                for v in p[1:]: assert v=="NA" or 1<=int(v)<=10,(y,p)
                row.append((name,p[1:]))
            assert y not in d; d[y]=row
    return d
d=load()
lo,hi,out=int(sys.argv[2]),int(sys.argv[3]),sys.argv[4]
with open(out,"w") as f:
    f.write("Society,Year,Node,Coherence,Capacity,Stress,Abstraction\n")
    for y in range(lo,hi+1):
        for name,v in d[y]:
            f.write("North Korea,%d,%s,%s\n"%(y,name,",".join(v)))
