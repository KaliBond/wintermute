import sys,re
nodes=[("H","Helm"),("Sh","Shield"),("L","Lore"),("St","Stewards"),("Cr","Craft"),("Ha","Hands"),("Ar","Archive"),("F","Flow")]
HDR="Society,Year,Node,Coherence,Capacity,Stress,Abstraction"
def rows(path):
    out=[]
    for line in open(path):
        line=line.strip()
        if not line: continue
        y,rest=line.split(":",1)
        parts=[p.strip().split() for p in rest.split(";")]
        assert [p[0] for p in parts]==[n[0] for n in nodes],line
        for (ab,name),p in zip(nodes,parts):
            assert len(p)==5,line
            for v in p[1:]: assert v=="NA" or 1<=int(v)<=10,line
            out.append(f"North Korea,{int(y)},{name},{','.join(p[1:])}")
    return out
base="/mnt/project-files/north_korea_1945_2026/raw/k_h2/"
parts=["1945_1956","1957_1974","1975_1986","1987_2003","2004_2014","2015_2026"]
allr=[]
for p in parts:
    r=rows(base+"work/grid_"+p+".txt")
    a,b=map(int,p.split("_"))
    assert sorted({int(x.split(",")[1]) for x in r})==list(range(a,b+1)) and len(r)==8*(b-a+1),p
    open(base+"part_"+p+".csv","w").write(HDR+"\n"+"\n".join(r)+"\n")
    allr+=r
open(base+"1945_2026.csv","w").write(HDR+"\n"+"\n".join(allr)+"\n")
print(len(allr), sum(x.count("NA") for x in allr))
