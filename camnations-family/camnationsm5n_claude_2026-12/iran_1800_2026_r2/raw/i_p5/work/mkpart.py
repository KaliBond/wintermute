import sys
# usage: mkpart.py grid_chunk out_csv start end
NODES=["Helm","Shield","Lore","Stewards","Craft","Hands","Archive","Flow"]
def val(ch):
    if ch=='X': return '10'
    if ch=='N': return 'NA'
    assert ch in '123456789', ch
    return ch
src,out,s,e=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4])
rows={}
for line in open(src):
    line=line.split('#')[0].split()
    if not line: continue
    y=int(line[0]); g=line[1:]
    assert len(g)==8 and all(len(x)==4 for x in g),(y,g)
    rows[y]=g
assert sorted(rows)==list(range(s,e+1)), (s,e,sorted(rows))
with open(out,'w') as f:
    f.write("Society,Year,Node,Coherence,Capacity,Stress,Abstraction\n")
    for y in range(s,e+1):
        for n,g in zip(NODES,rows[y]):
            f.write("Iran,%d,%s,%s\n"%(y,n,",".join(val(c) for c in g)))
print(out, (e-s+1)*8, "rows")
