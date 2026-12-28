import sys,re
NODES=[("H","Helm"),("Sh","Shield"),("L","Lore"),("St","Stewards"),("Cr","Craft"),("Ha","Hands"),("Ar","Archive"),("F","Flow")]
HDR="Society,Year,Node,Coherence,Capacity,Stress,Abstraction"
def load(files):
    g={}
    for f in files:
        for line in open(f,encoding="utf-8"):
            line=line.strip()
            if not line: continue
            y,rest=line.split(":",1); y=int(y)
            parts=[p.strip().split() for p in rest.split(";")]
            assert len(parts)==8,(y,len(parts))
            rows=[]
            for (ab,name),p in zip(NODES,parts):
                assert p[0]==ab,(y,p)
                vals=p[1:]; assert len(vals)==4,(y,p)
                for v in vals: assert v=="NA" or 1<=int(v)<=10,(y,p)
                rows.append((name,vals))
            assert y not in g,y
            g[y]=rows
    return g
def write(g,y0,y1,out):
    with open(out,"w",encoding="utf-8",newline="\n") as fh:
        fh.write(HDR+"\n")
        for y in range(y0,y1+1):
            for name,v in g[y]:
                fh.write(",".join(["Türkiye",str(y),name]+v)+"\n")
if __name__=="__main__":
    y0,y1,out=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3]
    import glob
    g=load(sorted(glob.glob(sys.argv[4] if len(sys.argv)>4 else "grid_*.txt")))
    write(g,y0,y1,out)
