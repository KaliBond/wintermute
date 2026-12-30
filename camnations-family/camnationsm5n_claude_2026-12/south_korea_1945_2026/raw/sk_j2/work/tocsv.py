import sys,glob
names={'H':'Helm','Sh':'Shield','L':'Lore','St':'Stewards','Cr':'Craft','Ha':'Hands','Ar':'Archive','F':'Flow'}
order=['H','Sh','L','St','Cr','Ha','Ar','F']
grid={}
for f in sorted(glob.glob(sys.argv[1]+'/grid_*.txt')):
    for line in open(f):
        line=line.strip()
        if not line: continue
        y,rest=line.split(':',1)
        y=int(y); parts=[p.strip().split() for p in rest.split(';')]
        assert [p[0] for p in parts]==order,(y,parts)
        for p in parts: assert len(p)==5,(y,p)
        assert y not in grid; grid[y]=parts
lo,hi,out=int(sys.argv[2]),int(sys.argv[3]),sys.argv[4]
with open(out,'w') as o:
    o.write('Society,Year,Node,Coherence,Capacity,Stress,Abstraction\n')
    for y in range(lo,hi+1):
        for p in grid[y]:
            for v in p[1:]: assert v=='NA' or 1<=int(v)<=10
            o.write('South Korea,%d,%s,%s\n'%(y,names[p[0]],','.join(p[1:])))
