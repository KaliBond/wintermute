import sys
nodes=["Helm","Shield","Lore","Stewards","Craft","Hands","Archive","Flow"]
src,dst,y0,y1=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4])
rows=[]; years=[]
for line in open(src):
    line=line.split('#')[0].strip()
    if not line: continue
    p=line.split(); y=int(p[0]); g=p[1:]
    assert len(g)==8,(y,g)
    years.append(y)
    for n,gr in zip(nodes,g):
        assert len(gr)==4,(y,gr)
        v=[("NA" if c=="N" else ("10" if c=="X" else c)) for c in gr]
        for x in v: assert x=="NA" or 1<=int(x)<=10
        rows.append(f"Iran,{y},{n},{','.join(v)}")
assert years==list(range(y0,y1+1)),years
with open(dst,"w") as f:
    f.write("Society,Year,Node,Coherence,Capacity,Stress,Abstraction\n")
    f.write("\n".join(rows)+"\n")
print(dst,len(rows))
