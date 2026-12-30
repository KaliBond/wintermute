import csv,sys
N=["Helm","Shield","Lore","Stewards","Craft","Hands","Archive","Flow"]
H="Society,Year,Node,Coherence,Capacity,Stress,Abstraction"
def chk(p,y0,y1):
    L=open(p,encoding="utf-8").read().splitlines()
    assert L[0]==H and L.count(H)==1,p
    rows=[l.split(",") for l in L[1:]]
    na=0;exp=[(y,n) for y in range(y0,y1+1) for n in N]
    assert len(rows)==len(exp),(p,len(rows))
    for r,(y,n) in zip(rows,exp):
        assert len(r)==7 and r[0]=="Türkiye" and int(r[1])==y and r[2]==n,(p,r)
        for v in r[3:]:
            if v=="NA": na+=1
            else: assert 1<=int(v)<=10 and str(int(v))==v
    return len(rows),na
parts=[(1800,1844),(1845,1867),(1868,1889),(1890,1902),(1903,1930),(1931,1955),(1956,1984),(1985,2009),(2010,2026)]
allrows=[]
for a,b in parts:
    p=f"../part_{a}_{b}.csv"; print(p,chk(p,a,b)); allrows+=open(p,encoding="utf-8").read().splitlines()[1:]
print("joined",chk("../1800_2026.csv",1800,2026))
assert open("../1800_2026.csv",encoding="utf-8").read().splitlines()[1:]==allrows
print("join matches parts")
