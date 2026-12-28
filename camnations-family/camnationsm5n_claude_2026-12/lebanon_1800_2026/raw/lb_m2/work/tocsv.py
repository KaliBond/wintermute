import sys,re
NODES={'H':'Helm','Sh':'Shield','L':'Lore','St':'Stewards','Cr':'Craft','Ha':'Hands','Ar':'Archive','F':'Flow'}
ORDER=['H','Sh','L','St','Cr','Ha','Ar','F']
HDR='Society,Year,Node,Coherence,Capacity,Stress,Abstraction'
def parse(files):
    rows={}
    for fn in files:
        for line in open(fn):
            line=line.strip()
            if not line: continue
            y,rest=line.split(':',1); y=int(y)
            parts=[p.strip() for p in rest.split(';')]
            assert len(parts)==8,(y,parts)
            out=[]
            for i,p in enumerate(parts):
                t=p.split(); assert t[0]==ORDER[i],(y,p); assert len(t)==5,(y,p)
                for v in t[1:]: assert v=='NA' or (v.isdigit() and 1<=int(v)<=10),(y,p)
                out.append((NODES[t[0]],t[1:]))
            assert y not in rows; rows[y]=out
    return rows
if __name__=='__main__':
    a,b=int(sys.argv[1]),int(sys.argv[2]); out=sys.argv[3]; files=sys.argv[4:]
    rows=parse(files)
    with open(out,'w') as f:
        f.write(HDR+'\n')
        for y in range(a,b+1):
            for n,v in rows[y]: f.write(','.join(['Lebanon',str(y),n]+v)+'\n')
