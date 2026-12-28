import sys,glob,os
nodes={'H':'Helm','Sh':'Shield','L':'Lore','St':'Stewards','Cr':'Craft','Ha':'Hands','Ar':'Archive','F':'Flow'}
order=['H','Sh','L','St','Cr','Ha','Ar','F']
HDR="Society,Year,Node,Coherence,Capacity,Stress,Abstraction"
here=os.path.dirname(os.path.abspath(__file__))
rows={}
for fn in sorted(glob.glob(os.path.join(here,'grid_*.txt'))):
    for line in open(fn):
        line=line.strip()
        if not line: continue
        y,rest=line.split(':',1); y=int(y)
        assert y not in rows, y
        segs=[s.split() for s in rest.split(';')]
        assert [s[0] for s in segs]==order,(y,segs)
        out=[]
        for s in segs:
            assert len(s)==5,(y,s)
            for v in s[1:]:
                assert v=='NA' or (v.isdigit() and 1<=int(v)<=10),(y,s)
            out.append("Syria,%d,%s,%s"%(y,nodes[s[0]],",".join(s[1:])))
        rows[y]=out
parts=[(1800,1828),(1829,1851),(1852,1873),(1874,1894),(1895,1912),(1913,1934),(1935,1955),(1956,1977),(1978,1995),(1996,2018),(2019,2026)]
outdir=os.path.dirname(here)
for a,b in parts:
    if all(y in rows for y in range(a,b+1)):
        with open(os.path.join(outdir,'part_%d_%d.csv'%(a,b)),'w') as f:
            f.write(HDR+"\n")
            for y in range(a,b+1): f.write("\n".join(rows[y])+"\n")
        print('wrote',a,b)
if all(y in rows for y in range(1800,2027)):
    with open(os.path.join(outdir,'1800_2026.csv'),'w') as f:
        f.write(HDR+"\n")
        for y in range(1800,2027): f.write("\n".join(rows[y])+"\n")
    print('wrote full')
