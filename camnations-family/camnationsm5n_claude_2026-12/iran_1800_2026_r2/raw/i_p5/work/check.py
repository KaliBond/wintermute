import csv,glob
parts=["part_1800_1839.csv","part_1840_1864.csv","part_1865_1884.csv","part_1885_1899.csv","part_1900_1932.csv","part_1933_1957.csv","part_1958_1992.csv","part_1993_2013.csv","part_2014_2026.csv"]
H="Society,Year,Node,Coherence,Capacity,Stress,Abstraction"
NODES=["Helm","Shield","Lore","Stewards","Craft","Hands","Archive","Flow"]
out=[H]
for p in parts:
    L=open(p).read().splitlines()
    assert L[0]==H; out+=L[1:]
open("1800_2026.csv","w").write("\n".join(out)+"\n")
rows=list(csv.reader(open("1800_2026.csv")))
assert rows[0]==H.split(",")
d=rows[1:]; na=0
assert len(d)==1816,len(d)
for i,r in enumerate(d):
    assert len(r)==7 and r[0]=="Iran"
    assert int(r[1])==1800+i//8 and r[2]==NODES[i%8]
    for v in r[3:]:
        if v=="NA": na+=1
        else: assert 1<=int(v)<=10 and str(int(v))==v
print("rows",len(d),"NA",na)
# jumps >=2
prev={}
for r in d:
    k=r[2]; y=int(r[1]); v=r[3:]
    if k in prev:
        dif=[abs(int(a)-int(b)) for a,b in zip(v,prev[k])]
        if max(dif)>=2: print("jump",y,k,prev[k],"->",v)
    prev[k]=v
