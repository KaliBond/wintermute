import sys,re,os
NODES=[("H","Helm"),("Sh","Shield"),("L","Lore"),("St","Stewards"),("Cr","Craft"),("Ha","Hands"),("Ar","Archive"),("F","Flow")]
HDR="Society,Year,Node,Coherence,Capacity,Stress,Abstraction"
def conv(src):
    rows=[]
    for line in open(src):
        line=line.strip()
        if not line: continue
        y,rest=line.split(":",1); y=int(y)
        parts=[p.strip().split() for p in rest.split(";")]
        assert len(parts)==8,(y,parts)
        for (ab,name),p in zip(NODES,parts):
            assert p[0]==ab and len(p)==5,(y,p)
            for v in p[1:]: assert v=="NA" or 1<=int(v)<=10,(y,p)
            rows.append(f"North Korea,{y},{name},{p[1]},{p[2]},{p[3]},{p[4]}")
    return rows
base=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
allrows=[]
for a,b in [(1945,1956),(1957,1974),(1975,1986),(1987,2003),(2004,2014),(2015,2026)]:
    r=conv(os.path.join(base,"work",f"grid_{a}_{b}.txt"))
    assert len(r)==8*(b-a+1)
    open(os.path.join(base,f"part_{a}_{b}.csv"),"w").write(HDR+"\n"+"\n".join(r)+"\n")
    allrows+=r
open(os.path.join(base,"1945_2026.csv"),"w").write(HDR+"\n"+"\n".join(allrows)+"\n")
print(len(allrows))
