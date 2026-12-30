import sys,re
names={'H':'Helm','Sh':'Shield','L':'Lore','St':'Stewards','Cr':'Craft','Ha':'Hands','Ar':'Archive','F':'Flow'}
order=['H','Sh','L','St','Cr','Ha','Ar','F']
hdr="Society,Year,Node,Coherence,Capacity,Stress,Abstraction"
def rows(files):
    out=[]
    for fn in files:
        for line in open(fn):
            line=line.strip()
            if not line: continue
            y,rest=line.split(':',1)
            parts=[p.strip() for p in rest.split(';')]
            assert [p.split()[0] for p in parts]==order,(y,parts)
            for p in parts:
                t=p.split(); assert len(t)==5,(y,p)
                for v in t[1:]: assert v=='NA' or 1<=int(v)<=10,(y,p)
                out.append(f"South Korea,{int(y)},{names[t[0]]},{t[1]},{t[2]},{t[3]},{t[4]}")
    return out
outfn=sys.argv[1]; files=sys.argv[2:]
r=rows(files)
open(outfn,'w').write(hdr+"\n"+"\n".join(r)+"\n")
print(outfn,len(r))
