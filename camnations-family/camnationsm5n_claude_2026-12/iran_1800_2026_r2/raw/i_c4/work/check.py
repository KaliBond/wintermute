import sys
NODES=[("H","Helm"),("Sh","Shield"),("L","Lore"),("St","Stewards"),("Cr","Craft"),("Ha","Hands"),("Ar","Archive"),("F","Flow")]
grid={}
for line in open(sys.argv[1]):
    line=line.strip()
    if not line: continue
    y,rest=line.split(":",1); y=int(y)
    d={}
    for part in rest.split(";"):
        p=part.split()
        if not p: continue
        d[p[0]]=tuple(int(x) for x in p[1:5]); assert len(p)==5 and p[0] in dict(NODES), line
    grid[y]=d
years=sorted(grid); assert years==list(range(1800,2027)), (years[0],years[-1],len(years))
state={}; out={}
for y in years:
    for k,v in grid[y].items():
        if k in state and state[k]==v: print("NOOP",y,k)
        if k in state:
            for i,dim in enumerate("CKSA"):
                if abs(v[i]-state[k][i])>=2: print("JUMP",y,k,dim,state[k][i],"->",v[i])
        state[k]=v
    assert len(state)==8
    out[y]=dict(state)
import pickle; pickle.dump(out,open(sys.argv[1]+".pkl","wb"))
