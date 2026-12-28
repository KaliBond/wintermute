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
            t=p.split()
            assert t[0]==ab,(y,p)
            v=t[1:]; assert len(v)==4,(y,p)
            for x in v: assert x=="NA" or 1<=int(x)<=10,(y,p)
            out.append((name,v))
        assert y not in rows; rows[y]=out
    return rows
def write(grids,y0,y1,outpath):
    rows={}
    for g in grids: rows.update(parse(g))
    with open(outpath,"w") as f:
        f.write(HDR+"\n")
        for y in range(y0,y1+1):
            for name,v in rows[y]:
                f.write(",".join(["Lebanon",str(y),name]+v)+"\n")
if __name__=="__main__":
    y0,y1,out=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3]
    write(sys.argv[4:],y0,y1,out)
