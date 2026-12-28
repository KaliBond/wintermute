import sys,re
NODES=[("H","Helm"),("Sh","Shield"),("L","Lore"),("St","Stewards"),("Cr","Craft"),("Ha","Hands"),("Ar","Archive"),("F","Flow")]
HDR="Society,Year,Node,Coherence,Capacity,Stress,Abstraction"
def parse(files):
    rows={}
    for fn in files:
        for line in open(fn,encoding="utf-8"):
            line=line.strip()
            if not line: continue
            y,rest=line.split(":",1); y=int(y)
            parts=[p.strip().split() for p in rest.split(";")]
            assert len(parts)==8,(y,len(parts))
            out=[]
            for (ab,name),p in zip(NODES,parts):
                assert p[0]==ab,(y,p)
                vals=p[1:]; assert len(vals)==4,(y,p)
                for v in vals: assert v=="NA" or (v.isdigit() and 1<=int(v)<=10),(y,p)
                out.append(f"Türkiye,{y},{name},"+",".join(vals))
            assert y not in rows; rows[y]=out
    return rows
if __name__=="__main__":
    a,b,outfn=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3]
    rows=parse(sys.argv[4:])
    with open(outfn,"w",encoding="utf-8",newline="\n") as f:
        f.write(HDR+"\n")
        for y in range(a,b+1):
            for r in rows[y]: f.write(r+"\n")
    print(outfn,(b-a+1)*8)
