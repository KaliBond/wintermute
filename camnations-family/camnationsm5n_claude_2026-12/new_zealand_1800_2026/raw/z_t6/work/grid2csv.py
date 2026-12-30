import sys
NODES=["Helm","Shield","Lore","Stewards","Craft","Hands","Archive","Flow"]
def val(c):
    return {"X":"10","N":"NA"}.get(c,c)
HDR="Society,Year,Node,Coherence,Capacity,Stress,Abstraction"
def rows(paths):
    out=[]
    for p in paths:
        for line in open(p):
            line=line.strip()
            if not line: continue
            parts=line.split()
            y=int(parts[0]); gs=parts[1:]
            assert len(gs)==8 and all(len(g)==4 for g in gs), line
            for n,g in zip(NODES,gs):
                out.append((y,"New Zealand,%d,%s,%s"%(y,n,",".join(val(c) for c in g))))
    return out
allrows=rows(sys.argv[2:])
parts=[(1800,1825),(1826,1850),(1851,1873),(1874,1897),(1898,1925),(1926,1954),(1955,1978),(1979,2012),(2013,2026)]
d=sys.argv[1]
for a,b in parts:
    with open("%s/part_%d_%d.csv"%(d,a,b),"w") as f:
        f.write(HDR+"\n")
        for y,r in allrows:
            if a<=y<=b: f.write(r+"\n")
with open("%s/1800_2026.csv"%d,"w") as f:
    f.write(HDR+"\n")
    for y,r in allrows: f.write(r+"\n")
