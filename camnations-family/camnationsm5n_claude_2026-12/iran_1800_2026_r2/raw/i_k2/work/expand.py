import sys
nodes=["Helm","Shield","Lore","Stewards","Craft","Hands","Archive","Flow"]
def v(c):
    if c=='-': return 'NA'
    if c=='X': return '10'
    assert c in '123456789', c
    return c
src,dst,y0,y1=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4])
rows={}
for line in open(src):
    line=line.split('#')[0].strip()
    if not line: continue
    p=line.split()
    y=int(p[0]); g=p[1:]
    assert len(g)==8,(y,g)
    for t in g: assert len(t)==4,(y,t)
    assert y not in rows,y
    rows[y]=g
ys=sorted(rows); assert ys==list(range(y0,y1+1)),(ys[0],ys[-1],len(ys))
with open(dst,'w') as f:
    f.write("Society,Year,Node,Coherence,Capacity,Stress,Abstraction\n")
    for y in ys:
        for n,t in zip(nodes,rows[y]):
            f.write("Iran,%d,%s,%s\n"%(y,n,",".join(v(c) for c in t)))
print(dst,len(ys)*8)
