import csv,sys
NODES=["Helm","Shield","Lore","Stewards","Craft","Hands","Archive","Flow"]
r=list(csv.reader(open(sys.argv[1])))
assert r[0]==["Society","Year","Node","Coherence","Capacity","Stress","Abstraction"]
d=r[1:]; assert len(d)==1816, len(d)
na=0;i=0
for y in range(1800,2027):
    for n in NODES:
        row=d[i]; i+=1
        assert row[0]=="New Zealand" and row[1]==str(y) and row[2]==n, row
        for s in row[3:]:
            if s=="NA": na+=1
            else: assert 1<=int(s)<=10, row
print("rows",len(d),"NA",na,"OK")
