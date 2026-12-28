import sys,re,glob,os
NODES=[("H","Helm"),("Sh","Shield"),("L","Lore"),("St","Stewards"),("Cr","Craft"),("Ha","Hands"),("Ar","Archive"),("F","Flow")]
HDR="Society,Year,Node,Coherence,Capacity,Stress,Abstraction"
def load(d):
    g={}
    for f in sorted(glob.glob(os.path.join(d,"grid_*.txt"))):
        for line in open(f):
            line=line.strip()
            if not line: continue
            y,rest=line.split(":",1); y=int(y)
            parts=[p.strip() for p in rest.split(";")]
            assert len(parts)==8,(y,parts)
            rows=[]
            for (ab,name),p in zip(NODES,parts):
                t=p.split(); assert t[0]==ab,(y,p); assert len(t)==5,(y,p)
                for v in t[1:]:
                    assert v=="NA" or (v.isdigit() and 1<=int(v)<=10),(y,p)
                rows.append(["Greece",str(y),name]+t[1:])
            assert y not in g,y
            g[y]=rows
    return g
if __name__=="__main__":
    d=os.path.dirname(os.path.abspath(__file__)); out=os.path.dirname(d)
    g=load(d)
    a,b=int(sys.argv[1]),int(sys.argv[2])
    fn=sys.argv[3]
    with open(os.path.join(out,fn),"w") as f:
        f.write(HDR+"\n")
        for y in range(a,b+1):
            for r in g[y]: f.write(",".join(r)+"\n")
    print(fn,"ok",(b-a+1)*8)
