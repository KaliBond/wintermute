import sys
nodes=["Helm","Shield","Lore","Stewards","Craft","Hands","Archive","Flow"]
src,dst=sys.argv[1],sys.argv[2]
out=["Society,Year,Node,Coherence,Capacity,Stress,Abstraction"]
for line in open(src):
    line=line.strip()
    if not line: continue
    parts=[p.split() for p in line.split("|")]
    year=parts[0][0]; groups=parts[1:]
    assert len(groups)==8,(year,len(groups))
    for n,g in zip(nodes,groups):
        assert len(g)==4,(year,n)
        out.append(",".join(["Austria",year,n]+g))
open(dst,"w").write("\n".join(out)+"\n")
print(dst,len(out)-1)
