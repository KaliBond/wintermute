import sys,re,glob,os
here=os.path.dirname(os.path.abspath(__file__))
out=os.path.dirname(here)
codes=['H','Sh','L','St','Cr','Ha','Ar','F']
names=['Helm','Shield','Lore','Stewards','Craft','Hands','Archive','Flow']
HDR='Society,Year,Node,Coherence,Capacity,Stress,Abstraction'
grid={}
for f in sorted(glob.glob(os.path.join(here,'grid_*.txt'))):
    for line in open(f):
        line=line.strip()
        if not line: continue
        y,rest=line.split(':',1); y=int(y)
        parts=[p.strip() for p in rest.split(';')]
        assert len(parts)==8,(y,parts)
        vals=[]
        for code,p in zip(codes,parts):
            t=p.split()
            assert t[0]==code,(y,p)
            assert len(t)==5,(y,p)
            for v in t[1:]:
                assert v=='NA' or 1<=int(v)<=10,(y,p)
            vals.append(t[1:])
        assert y not in grid,y
        grid[y]=vals
parts=[(1800,1837),(1838,1851),(1852,1872),(1873,1887),(1888,1903),(1904,1929),(1930,1959),(1960,1985),(1986,2005),(2006,2026)]
def rows(a,b):
    r=[]
    for y in range(a,b+1):
        for n,v in zip(names,grid[y]):
            r.append(','.join(['Greece',str(y),n]+v))
    return r
done=[]
for a,b in parts:
    if all(y in grid for y in range(a,b+1)):
        with open(os.path.join(out,f'part_{a}_{b}.csv'),'w') as fh:
            fh.write(HDR+'\n'+'\n'.join(rows(a,b))+'\n')
        done.append((a,b))
if len(done)==10:
    with open(os.path.join(out,'1800_2026.csv'),'w') as fh:
        fh.write(HDR+'\n')
        for a,b in parts: fh.write('\n'.join(rows(a,b))+'\n')
print('parts written:',done)
