import sys,os
names={'H':'Helm','Sh':'Shield','L':'Lore','St':'Stewards','Cr':'Craft','Ha':'Hands','Ar':'Archive','F':'Flow'}
order=['H','Sh','L','St','Cr','Ha','Ar','F']
hdr='Society,Year,Node,Coherence,Capacity,Stress,Abstraction'
base=sys.argv[1]
rows={}
for line in open(os.path.join(base,'work','grid.txt')):
    line=line.strip()
    if not line: continue
    y,rest=line.split(':',1); y=int(y)
    parts=[p.split() for p in rest.split(';')]
    assert [p[0] for p in parts]==order,(y)
    out=[]
    for p in parts:
        assert len(p)==5
        for v in p[1:]:
            assert v=='NA' or 1<=int(v)<=10
        out.append('North Vietnam,%d,%s,%s'%(y,names[p[0]],','.join(p[1:])))
    rows[y]=out
assert sorted(rows)==list(range(1945,1976))
allr=[]
for a,b in [(1945,1951),(1952,1961),(1962,1969),(1970,1975)]:
    r=[x for y in range(a,b+1) for x in rows[y]]
    open(os.path.join(base,'part_%d_%d.csv'%(a,b)),'w').write(hdr+'\n'+'\n'.join(r)+'\n')
    allr+=r
open(os.path.join(base,'1945_1975.csv'),'w').write(hdr+'\n'+'\n'.join(allr)+'\n')
