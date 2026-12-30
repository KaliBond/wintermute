import sys, re
nodes = {"H":"Helm","Sh":"Shield","L":"Lore","St":"Stewards","Cr":"Craft","Ha":"Hands","Ar":"Archive","F":"Flow"}
order = ["H","Sh","L","St","Cr","Ha","Ar","F"]
def parse(files):
    rows = {}
    for fn in files:
        for line in open(fn):
            line=line.strip()
            if not line: continue
            y, rest = line.split(":",1)
            y=int(y)
            parts=[p.strip() for p in rest.split(";")]
            assert len(parts)==8, (y,parts)
            d={}
            for p in parts:
                t=p.split()
                assert len(t)==5,(y,p)
                assert t[0] in nodes,(y,p)
                for v in t[1:]:
                    assert v=="NA" or (v.isdigit() and 1<=int(v)<=10),(y,p)
                d[t[0]]=t[1:]
            assert [k for k in d]==order,(y,list(d))
            assert y not in rows
            rows[y]=d
    return rows
if __name__=="__main__":
    out=sys.argv[1]; y0=int(sys.argv[2]); y1=int(sys.argv[3]); files=sys.argv[4:]
    rows=parse(files)
    with open(out,"w") as f:
        f.write("Society,Year,Node,Coherence,Capacity,Stress,Abstraction\n")
        for y in range(y0,y1+1):
            d=rows[y]
            for k in order:
                f.write(",".join(["North Korea",str(y),nodes[k]]+d[k])+"\n")
