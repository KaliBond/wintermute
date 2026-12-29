import sys
nodes=["H","Sh","L","St","Cr","Ha","Ar","F"]
names=dict(H="Helm",Sh="Shield",L="Lore",St="Stewards",Cr="Craft",Ha="Hands",Ar="Archive",F="Flow")
ev={}
for line in open(sys.argv[1]):
    line=line.split("#")[0].strip()
    if not line: continue
    p=line.split(); y=int(p[0])
    d=ev.setdefault(y,{})
    for kv in p[1:]:
        k,v=kv.split("="); assert k in nodes and len(v)==4, (y,kv); d[k]=v
state={}; grid={}
for y in range(1800,2027):
    for k,v in ev.get(y,{}).items(): state[k]=v
    assert len(state)==8
    grid[y]=dict(state)
mode=sys.argv[2]
if mode=="check":
    for y in range(1801,2027):
        ch=[n for n in nodes if grid[y][n]!=grid[y-1][n]]
        if len(ch)==8: print("ALL8",y)
        for n in nodes:
            a,b=grid[y-1][n],grid[y][n]
            for i,dim in enumerate("CKSA"):
                dd=int(b[i])-int(a[i])
                if abs(dd)>=2: print("MOVE",y,names[n],dim,dd,a,b)
else:
    parts=[(1800,1814),(1815,1848),(1849,1867),(1868,1886),(1887,1896),(1897,1915),(1916,1937),(1938,1966),(1967,1987),(1988,2013),(2014,2026)]
    out=sys.argv[3]
    for i,(s,e) in enumerate(parts,1):
        with open(f"{out}/grid_p{i}.txt","w") as f:
            for y in range(s,e+1):
                f.write(str(y)+" "+" ".join(grid[y][n] for n in nodes)+"\n")
