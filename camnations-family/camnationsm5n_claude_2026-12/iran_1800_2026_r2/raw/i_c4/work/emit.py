import pickle,sys,os
d=sys.argv[1]; out=pickle.load(open(os.path.join(d,"work/grid.txt.pkl"),"rb"))
NODES=[("H","Helm"),("Sh","Shield"),("L","Lore"),("St","Stewards"),("Cr","Craft"),("Ha","Hands"),("Ar","Archive"),("F","Flow")]
HDR="Society,Year,Node,Coherence,Capacity,Stress,Abstraction"
parts=[(1800,1839),(1840,1864),(1865,1884),(1885,1899),(1900,1932),(1933,1957),(1958,1992),(1993,2013),(2014,2026)]
allrows=[]
for a,b in parts:
    rows=[]
    for y in range(a,b+1):
        for k,n in NODES:
            v=out[y][k]; assert all(1<=x<=10 for x in v)
            rows.append(f"Iran,{y},{n},"+",".join(map(str,v)))
    open(os.path.join(d,f"part_{a}_{b}.csv"),"w").write(HDR+"\n"+"\n".join(rows)+"\n")
    allrows+=rows
open(os.path.join(d,"1800_2026.csv"),"w").write(HDR+"\n"+"\n".join(allrows)+"\n")
