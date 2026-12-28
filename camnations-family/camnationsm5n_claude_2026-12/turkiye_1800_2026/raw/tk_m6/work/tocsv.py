import sys, glob, re
NODES=[("H","Helm"),("Sh","Shield"),("L","Lore"),("St","Stewards"),("Cr","Craft"),("Ha","Hands"),("Ar","Archive"),("F","Flow")]
HDR="Society,Year,Node,Coherence,Capacity,Stress,Abstraction"
PARTS=[(1800,1844),(1845,1867),(1868,1889),(1890,1902),(1903,1930),(1931,1955),(1956,1984),(1985,2009),(2010,2026)]
grid={}
for f in sorted(glob.glob("grid_*.txt")):
    for line in open(f, encoding="utf-8"):
        line=line.strip()
        if not line: continue
        y,rest=line.split(":",1); y=int(y)
        assert y not in grid, y
        segs=[s.strip() for s in rest.split(";")]
        assert len(segs)==8,(y,segs)
        rows=[]
        for (ab,name),s in zip(NODES,segs):
            t=s.split(); assert t[0]==ab,(y,t)
            vals=t[1:]; assert len(vals)==4,(y,t)
            for v in vals: assert v=="NA" or 1<=int(v)<=10,(y,t)
            rows.append(f"Türkiye,{y},{name},"+",".join(vals))
        grid[y]=rows
base="/mnt/project-files/turkiye_1800_2026/raw/tk_m6/"
allrows=[]
for a,b in PARTS:
    if not all(y in grid for y in range(a,b+1)): continue
    rows=[r for y in range(a,b+1) for r in grid[y]]
    open(f"{base}part_{a}_{b}.csv","w",encoding="utf-8").write(HDR+"\n"+"\n".join(rows)+"\n")
    print("wrote",a,b,len(rows))
    allrows+=rows
if len(grid)==227:
    open(base+"1800_2026.csv","w",encoding="utf-8").write(HDR+"\n"+"\n".join(allrows)+"\n")
    print("joined",len(allrows))
