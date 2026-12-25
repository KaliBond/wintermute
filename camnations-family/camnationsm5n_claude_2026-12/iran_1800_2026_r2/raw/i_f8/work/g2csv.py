import sys
nodes=["Helm","Shield","Lore","Stewards","Craft","Hands","Archive","Flow"]
def v(c): return {"X":"10","N":"NA"}.get(c,c)
src,dst,y0,y1=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4])
rows=[];years=[]
for line in open(src):
    p=line.split()
    if not p: continue
    y=int(p[0]); toks=p[1:]
    assert len(toks)==8 and all(len(t)==4 for t in toks),line
    years.append(y)
    for n,t in zip(nodes,toks):
        rows.append(",".join(["Iran",str(y),n]+[v(c) for c in t]))
assert years==list(range(y0,y1+1)),(years[0],years[-1],len(years))
with open(dst,"w") as f:
    f.write("Society,Year,Node,Coherence,Capacity,Stress,Abstraction\n")
    f.write("\n".join(rows)+"\n")
print(dst,len(rows))
