import sys,re
NODES=[("H","Helm"),("Sh","Shield"),("L","Lore"),("St","Stewards"),("Cr","Craft"),("Ha","Hands"),("Ar","Archive"),("F","Flow")]
HDR="Society,Year,Node,Coherence,Capacity,Stress,Abstraction"
def parse(files):
    d={}
    for fn in files:
        for line in open(fn,encoding="utf-8"):
            line=line.strip()
            if not line: continue
            y,rest=line.split(":",1); y=int(y)
            parts=[p.strip().split() for p in rest.split(";")]
            assert len(parts)==8,(y,len(parts))
            row=[]
            for (ab,name),p in zip(NODES,parts):
                assert p[0]==ab,(y,p)
                assert len(p)==5,(y,p)
                for v in p[1:]:
                    assert v=="NA" or 1<=int(v)<=10,(y,p)
                row.append((name,p[1:]))
            assert y not in d,y
            d[y]=row
    return d
if __name__=="__main__":
    a,b,out=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3]
    d=parse(sys.argv[4:])
    with open(out,"w",encoding="utf-8",newline="\n") as f:
        f.write(HDR+"\n")
        for y in range(a,b+1):
            for name,v in d[y]:
                f.write("Türkiye,%d,%s,%s\n"%(y,name,",".join(v)))
