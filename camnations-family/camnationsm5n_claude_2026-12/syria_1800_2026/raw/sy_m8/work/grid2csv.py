import sys, glob, re
W='/mnt/project-files/syria_1800_2026/raw/sy_m8/work/'
OUT='/mnt/project-files/syria_1800_2026/raw/sy_m8/'
NODES=['Helm','Shield','Lore','Stewards','Craft','Hands','Archive','Flow']
ABBR=['H','Sh','L','St','Cr','Ha','Ar','F']
HDR='Society,Year,Node,Coherence,Capacity,Stress,Abstraction'
def load():
    g={}
    for f in sorted(glob.glob(W+'grid_*.txt')):
        for line in open(f):
            line=line.strip()
            if not line or line.startswith('#'): continue
            y,rest=line.split(':',1)
            y=int(y)
            parts=[p.strip() for p in rest.split(';')]
            assert len(parts)==8,(y,len(parts))
            rows=[]
            for ab,p in zip(ABBR,parts):
                t=p.split()
                assert t[0]==ab,(y,t)
                v=t[1:]
                assert len(v)==4,(y,t)
                for x in v:
                    assert x=='NA' or (x.isdigit() and 1<=int(x)<=10),(y,t)
                rows.append(v)
            assert y not in g,y
            g[y]=rows
    return g
def write(a,b,name=None):
    g=load()
    name=name or f'part_{a}_{b}.csv'
    with open(OUT+name,'w') as f:
        f.write(HDR+'\n')
        for y in range(a,b+1):
            for n,v in zip(NODES,g[y]):
                f.write(','.join(['Syria',str(y),n]+v)+'\n')
    print('wrote',name, (b-a+1)*8,'rows')
if __name__=='__main__':
    write(int(sys.argv[1]),int(sys.argv[2]))
