import csv,sys
NODES=["Helm","Shield","Lore","Stewards","Craft","Hands","Archive","Flow"]
r=list(csv.reader(open(sys.argv[1])))
assert r[0]==["Society","Year","Node","Coherence","Capacity","Stress","Abstraction"]
d=r[1:]; print("rows",len(d))
assert len(d)==1816
na=0;i=0
for y in range(1800,2027):
    for n in NODES:
        row=d[i]; i+=1
        assert row[0]=="New Zealand" and int(row[1])==y and row[2]==n,row
        for v in row[3:]:
            if v=="NA": na+=1
            else: assert 1<=int(v)<=10,row
print("NA",na,"OK")
# big jumps report
prev={}
for row in d:
    k=row[2]; v=[int(x) for x in row[3:]]
    if k in prev:
        dif=[abs(a-b) for a,b in zip(v,prev[k])]
        if max(dif)>=3: print("jump3+",row)
    prev[k]=v
