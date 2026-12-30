import csv
N=["Helm","Shield","Lore","Stewards","Craft","Hands","Archive","Flow"]
r=list(csv.reader(open("/mnt/project-files/new_zealand_1800_2026/raw/z_h5/1800_2026.csv")))
assert r[0]==["Society","Year","Node","Coherence","Capacity","Stress","Abstraction"]
d=r[1:]; assert len(d)==1816, len(d)
na=0;i=0
for y in range(1800,2027):
    for n in N:
        row=d[i]; i+=1
        assert row[0]=="New Zealand" and int(row[1])==y and row[2]==n, row
        for v in row[3:]:
            if v=="NA": na+=1
            else: assert 1<=int(v)<=10 and str(int(v))==v, row
print("OK rows",len(d),"NA",na)
