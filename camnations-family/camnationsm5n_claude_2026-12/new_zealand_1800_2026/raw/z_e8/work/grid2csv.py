import sys, os
NODES=["Helm","Shield","Lore","Stewards","Craft","Hands","Archive","Flow"]
PARTS=[(1800,1825),(1826,1850),(1851,1873),(1874,1897),(1898,1925),(1926,1954),(1955,1978),(1979,2012),(2013,2026)]
HDR="Society,Year,Node,Coherence,Capacity,Stress,Abstraction"
def v(c):
    return {"X":"10","N":"NA"}.get(c,c)
grid={}
for line in open(sys.argv[1]):
    line=line.strip()
    if not line or line.startswith("#"): continue
    f=line.split(); y=int(f[0]); g=f[1:]
    assert len(g)==8 and all(len(x)==4 for x in g), line
    assert y not in grid; grid[y]=g
out=sys.argv[2]
allrows=[]
for a,b in PARTS:
    rows=[]
    for y in range(a,b+1):
        for n,g in zip(NODES,grid[y]):
            rows.append(",".join(["New Zealand",str(y),n]+[v(c) for c in g]))
    open(os.path.join(out,f"part_{a}_{b}.csv"),"w").write(HDR+"\n"+"\n".join(rows)+"\n")
    allrows+=rows
open(os.path.join(out,"1800_2026.csv"),"w").write(HDR+"\n"+"\n".join(allrows)+"\n")
