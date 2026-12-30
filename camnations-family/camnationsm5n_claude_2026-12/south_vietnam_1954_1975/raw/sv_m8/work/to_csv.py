import sys
names={'H':'Helm','Sh':'Shield','L':'Lore','St':'Stewards','Cr':'Craft','Ha':'Hands','Ar':'Archive','F':'Flow'}
order=['H','Sh','L','St','Cr','Ha','Ar','F']
grid,out=sys.argv[1],sys.argv[2]
rows=['Society,Year,Node,Coherence,Capacity,Stress,Abstraction']
for line in open(grid):
    line=line.strip()
    if not line: continue
    y,rest=line.split(':',1)
    parts=[p.split() for p in rest.split(';')]
    assert [p[0] for p in parts]==order, y
    for p in parts:
        assert len(p)==5
        rows.append(','.join(['South Vietnam',y.strip(),names[p[0]]]+p[1:]))
open(out,'w').write('\n'.join(rows)+'\n')
