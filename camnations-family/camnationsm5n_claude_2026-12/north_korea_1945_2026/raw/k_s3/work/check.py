import csv,sys
order=["Helm","Shield","Lore","Stewards","Craft","Hands","Archive","Flow"]
hdr="Society,Year,Node,Coherence,Capacity,Stress,Abstraction"
def check(fn,y0,y1):
    lines=open(fn).read().splitlines()
    assert lines[0]==hdr; assert hdr not in lines[1:]
    rows=[l.split(",") for l in lines[1:]]
    assert all(len(r)==7 for r in rows)
    assert all(r[0]=="North Korea" for r in rows)
    exp=[(str(y),n) for y in range(y0,y1+1) for n in order]
    assert [(r[1],r[2]) for r in rows]==exp
    na=0
    for r in rows:
        for v in r[3:]:
            if v=="NA": na+=1
            else: assert v.isdigit() and 1<=int(v)<=10
    return len(rows),na
for fn,a,b in [("part_1945_1956.csv",1945,1956),("part_1957_1974.csv",1957,1974),("part_1975_1986.csv",1975,1986),("part_1987_2003.csv",1987,2003),("part_2004_2014.csv",2004,2014),("part_2015_2026.csv",2015,2026),("1945_2026.csv",1945,2026)]:
    print(fn,check(fn,a,b))
parts=["part_1945_1956.csv","part_1957_1974.csv","part_1975_1986.csv","part_1987_2003.csv","part_2004_2014.csv","part_2015_2026.csv"]
body=[]
for p in parts: body+=open(p).read().splitlines()[1:]
assert open("1945_2026.csv").read().splitlines()[1:]==body
print("joined matches parts")
