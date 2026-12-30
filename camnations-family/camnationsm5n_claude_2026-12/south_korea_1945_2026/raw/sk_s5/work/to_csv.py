import sys,os
here=os.path.dirname(os.path.abspath(__file__)); out=os.path.dirname(here)
names={'H':'Helm','Sh':'Shield','L':'Lore','St':'Stewards','Cr':'Craft','Ha':'Hands','Ar':'Archive','F':'Flow'}
order=['H','Sh','L','St','Cr','Ha','Ar','F']
rows={}
for g in ['grid_a.txt','grid_b.txt','grid_c.txt']:
    for line in open(os.path.join(here,g)):
        line=line.strip()
        if not line: continue
        y,rest=line.split(':',1); y=int(y)
        parts=[p.split() for p in rest.split(';')]
        assert [p[0] for p in parts]==order,(y,parts)
        rows[y]=[f"South Korea,{y},{names[p[0]]},{','.join(p[1:5])}" for p in parts]
        for p in parts:
            assert len(p)==5
            for v in p[1:]: assert v=='NA' or 1<=int(v)<=10
assert sorted(rows)==list(range(1945,2027))
H="Society,Year,Node,Coherence,Capacity,Stress,Abstraction"
ranges=[(1945,1956),(1957,1974),(1975,1990),(1991,2011),(2012,2026)]
allr=[]
for a,b in ranges:
    r=[x for y in range(a,b+1) for x in rows[y]]
    open(os.path.join(out,f"part_{a}_{b}.csv"),'w').write(H+"\n"+"\n".join(r)+"\n")
    allr+=r
open(os.path.join(out,"1945_2026.csv"),'w').write(H+"\n"+"\n".join(allr)+"\n")
print(len(allr), sum(l.count('NA') for l in allr))
