import sys
codes=['H','Sh','L','St','Cr','Ha','Ar','F']
names=['Helm','Shield','Lore','Stewards','Craft','Hands','Archive','Flow']
HDR="Society,Year,Node,Coherence,Capacity,Stress,Abstraction"
def rows(path):
    out=[]
    for line in open(path):
        line=line.strip()
        if not line: continue
        y,rest=line.split(':',1)
        parts=[p.strip() for p in rest.split(';')]
        assert len(parts)==8,line
        for code,name,p in zip(codes,names,parts):
            t=p.split()
            assert t[0]==code and len(t)==5,(line,p)
            out.append(f"South Korea,{int(y)},{name},{t[1]},{t[2]},{t[3]},{t[4]}")
    return out
outp=sys.argv[1]
r=[]
for g in sys.argv[2:]: r+=rows(g)
open(outp,'w').write(HDR+"\n"+"\n".join(r)+"\n")
print(outp,len(r))
