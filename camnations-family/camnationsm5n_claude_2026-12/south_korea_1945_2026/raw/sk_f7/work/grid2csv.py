import sys,re
nodes=[('H','Helm'),('Sh','Shield'),('L','Lore'),('St','Stewards'),('Cr','Craft'),('Ha','Hands'),('Ar','Archive'),('F','Flow')]
import glob
rows={}
for fn in sorted(glob.glob(sys.argv[1]+'/grid_*.txt')):
    for line in open(fn):
        line=line.strip()
        if not line: continue
        y,rest=line.split(':',1)
        parts=[p.strip() for p in rest.split(';')]
        assert len(parts)==8,(y,parts)
        r=[]
        for (ab,name),p in zip(nodes,parts):
            t=p.split()
            assert t[0]==ab and len(t)==5,(y,p)
            for v in t[1:]: assert v=='NA' or 1<=int(v)<=10,(y,p)
            r.append(','.join(['South Korea',y,name]+t[1:]))
        assert int(y) not in rows
        rows[int(y)]=r
a,b,out=int(sys.argv[2]),int(sys.argv[3]),sys.argv[4]
with open(out,'w') as f:
    f.write('Society,Year,Node,Coherence,Capacity,Stress,Abstraction\n')
    for y in range(a,b+1):
        for r in rows[y]: f.write(r+'\n')
