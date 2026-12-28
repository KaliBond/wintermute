import sys,glob,os
NODES=["Helm","Shield","Lore","Stewards","Craft","Hands","Archive","Flow"]
HDR="Society,Year,Node,Coherence,Capacity,Stress,Abstraction"
def chk(path,a,b):
    L=open(path).read().splitlines()
    assert L[0]==HDR and HDR not in L[1:],path
    rows=[l.split(",") for l in L[1:]]
    assert all(len(r)==7 for r in rows),path
    exp=[(y,n) for y in range(a,b+1) for n in NODES]
    assert [(int(r[1]),r[2]) for r in rows]==exp,path
    na=0
    for r in rows:
        assert r[0]=="Syria"
        for v in r[3:]:
            if v=="NA": na+=1
            else: assert v.isdigit() and 1<=int(v)<=10,(path,r)
    return len(rows),na
d=sys.argv[1]
for f in sorted(glob.glob(d+"/part_*.csv")):
    a,b=map(int,os.path.basename(f)[5:-4].split("_")); print(f,chk(f,a,b))
print("joined",chk(d+"/1800_2026.csv",1800,2026))
