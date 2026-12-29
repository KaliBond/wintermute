import sys,json
# usage: mk.py OUT Y0 Y1 SPECJSON ; spec: list of 8 lists of [a,b,"CKSA"]
out,y0,y1,spec=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),json.load(open(sys.argv[4]))
nodes=[]
for ns in spec:
    d={}
    for a,b,v in ns:
        for y in range(a,b+1):
            assert y not in d,(a,b); d[y]=v
    assert sorted(d)==list(range(y0,y1+1)),sorted(set(range(y0,y1+1))-set(d))
    nodes.append(d)
with open(out,"w") as f:
    for y in range(y0,y1+1):
        f.write(" ".join([str(y)]+[n[y] for n in nodes])+"\n")
print(out,y1-y0+1)
