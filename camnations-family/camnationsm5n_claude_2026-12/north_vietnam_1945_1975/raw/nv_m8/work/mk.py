import sys
names={'H':'Helm','Sh':'Shield','L':'Lore','St':'Stewards','Cr':'Craft','Ha':'Hands','Ar':'Archive','F':'Flow'}
order=['H','Sh','L','St','Cr','Ha','Ar','F']
hdr="Society,Year,Node,Coherence,Capacity,Stress,Abstraction"
rows={}
for line in open('grid.txt'):
    line=line.strip()
    if not line: continue
    y,rest=line.split(':',1); y=int(y)
    parts=[p.split() for p in rest.split(';')]
    assert [p[0] for p in parts]==order,y
    out=[]
    for p in parts:
        assert len(p)==5
        for v in p[1:]: assert v=='NA' or 1<=int(v)<=10
        out.append(f"North Vietnam,{y},{names[p[0]]},{','.join(p[1:])}")
    rows[y]=out
assert sorted(rows)==list(range(1945,1976))
base='/mnt/project-files/north_vietnam_1945_1975/raw/nv_m8/'
for a,b in [(1945,1951),(1952,1961),(1962,1969),(1970,1975)]:
    with open(f'{base}part_{a}_{b}.csv','w') as f:
        f.write(hdr+'\n')
        for y in range(a,b+1): f.write('\n'.join(rows[y])+'\n')
with open(base+'1945_1975.csv','w') as f:
    f.write(hdr+'\n')
    for y in range(1945,1976): f.write('\n'.join(rows[y])+'\n')
