import sys
names={'H':'Helm','Sh':'Shield','L':'Lore','St':'Stewards','Cr':'Craft','Ha':'Hands','Ar':'Archive','F':'Flow'}
order=['H','Sh','L','St','Cr','Ha','Ar','F']
hdr="Society,Year,Node,Coherence,Capacity,Stress,Abstraction"
rows={}
for line in open(sys.argv[1]):
    line=line.strip()
    if not line: continue
    y,rest=line.split(':',1); y=int(y)
    parts=[p.split() for p in rest.split(';')]
    assert [p[0] for p in parts]==order,(y)
    for p in parts:
        assert len(p)==5
        for v in p[1:]: assert v=='NA' or 1<=int(v)<=10
    rows[y]=[f"North Vietnam,{y},{names[p[0]]},{','.join(p[1:])}" for p in parts]
out=sys.argv[2]
ranges=[(1945,1951),(1952,1961),(1962,1969),(1970,1975)]
allr=[]
for a,b in ranges:
    r=[x for y in range(a,b+1) for x in rows[y]]
    open(f"{out}/part_{a}_{b}.csv","w").write(hdr+"\n"+"\n".join(r)+"\n")
    allr+=r
open(f"{out}/1945_1975.csv","w").write(hdr+"\n"+"\n".join(allr)+"\n")
print(len(allr))
