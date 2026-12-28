import sys, glob, re, os
HDR="Society,Year,Node,Coherence,Capacity,Stress,Abstraction"
NODES=[("H","Helm"),("Sh","Shield"),("L","Lore"),("St","Stewards"),("Cr","Craft"),("Ha","Hands"),("Ar","Archive"),("F","Flow")]
def load():
    rows={}
    for f in sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)),"grid_*.txt"))):
        for line in open(f):
            line=line.strip()
            if not line: continue
            y,rest=line.split(":",1); y=int(y)
            parts=[p.strip() for p in rest.split(";")]
            assert len(parts)==8,(y,parts)
            out=[]
            for (ab,name),p in zip(NODES,parts):
                t=p.split()
                assert t[0]==ab,(y,p)
                vals=t[1:]; assert len(vals)==4,(y,p)
                for v in vals: assert v=="NA" or 1<=int(v)<=10,(y,p)
                out.append((name,vals))
            assert y not in rows; rows[y]=out
    return rows
def write(a,b,path):
    rows=load()
    with open(path,"w") as fh:
        fh.write(HDR+"\n")
        for y in range(a,b+1):
            for name,v in rows[y]:
                fh.write("Lebanon,%d,%s,%s\n"%(y,name,",".join(v)))
if __name__=="__main__":
    a,b,path=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3]
    write(a,b,path)
