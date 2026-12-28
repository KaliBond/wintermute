import sys,re
NODES=[("H","Helm"),("Sh","Shield"),("L","Lore"),("St","Stewards"),("Cr","Craft"),("Ha","Hands"),("Ar","Archive"),("F","Flow")]
HDR="Society,Year,Node,Coherence,Capacity,Stress,Abstraction"
def load(files):
    g={}
    for f in files:
        for line in open(f):
            line=line.strip()
            if not line: continue
            y,rest=line.split(":",1); y=int(y)
            parts=[p.strip().split() for p in rest.split(";")]
            assert len(parts)==8,(y,len(parts))
            row=[]
            for (ab,name),p in zip(NODES,parts):
                assert p[0]==ab,(y,p); assert len(p)==5,(y,p)
                for v in p[1:]: assert v=="NA" or 1<=int(v)<=10,(y,p)
                row.append((name,p[1:]))
            assert y not in g; g[y]=row
    return g
if __name__=="__main__":
    a,b,out=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3]
    g=load(sys.argv[4:])
    with open(out,"w") as o:
        o.write(HDR+"\n")
        for y in range(a,b+1):
            for name,v in g[y]:
                o.write(",".join(["Syria",str(y),name]+v)+"\n")
