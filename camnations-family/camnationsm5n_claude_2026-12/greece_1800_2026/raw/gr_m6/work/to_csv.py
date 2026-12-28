import re,sys,os
base=os.path.dirname(os.path.abspath(__file__))
out=os.path.dirname(base)
names={'H':'Helm','Sh':'Shield','L':'Lore','St':'Stewards','Cr':'Craft','Ha':'Hands','Ar':'Archive','F':'Flow'}
order=['H','Sh','L','St','Cr','Ha','Ar','F']
rows={}
for fn in sorted(os.listdir(base)):
    if not fn.startswith('grid_'): continue
    for line in open(os.path.join(base,fn)):
        line=line.strip()
        if not line: continue
        y,rest=line.split(':',1); y=int(y)
        assert y not in rows, y
        parts=[p.strip().split() for p in rest.split(';')]
        assert [p[0] for p in parts]==order,(y,parts)
        r=[]
        for p in parts:
            assert len(p)==5,(y,p)
            for v in p[1:]:
                assert v=='NA' or 1<=int(v)<=10,(y,p)
            r.append(['Greece',str(y),names[p[0]]]+p[1:])
        rows[y]=r
assert sorted(rows)==list(range(1800,2027))
H='Society,Year,Node,Coherence,Capacity,Stress,Abstraction\n'
parts=[(1800,1837),(1838,1851),(1852,1872),(1873,1887),(1888,1903),(1904,1929),(1930,1959),(1960,1985),(1986,2005),(2006,2026)]
allr=[]
for a,b in parts:
    with open(os.path.join(out,f'part_{a}_{b}.csv'),'w') as f:
        f.write(H)
        for y in range(a,b+1):
            for r in rows[y]:
                f.write(','.join(r)+'\n'); allr.append(r)
with open(os.path.join(out,'1800_2026.csv'),'w') as f:
    f.write(H)
    for r in allr: f.write(','.join(r)+'\n')
print(len(allr), sum(v=='NA' for r in allr for v in r[3:]))
