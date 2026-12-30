import csv, math, statistics, sys, os
from decimal import Decimal, ROUND_HALF_UP
base='/mnt/project-files/scoring/sweden_1880_2026'
SC=['s_q4','s_m8','s_t2','s_h6','s_b9']
NODES=['Helm','Shield','Lore','Stewards','Craft','Hands','Archive','Flow']
DIMS=['Coherence','Capacity','Stress','Abstraction']
BATCHES=[(1880,1904),(1904,1929),(1929,1954),(1954,1979),(1979,2004),(2000,2026)]
RERUN=dict(zip(SC,['r_k3','r_p7','r_w5','r_d2','r_z8']))
def path(s,lo,hi):
    return f'{base}/raw_rerun/{RERUN[s]}/2000_2026.csv' if lo==2000 else f'{base}/raw/{s}/{lo}_{hi}.csv'
def r(x,n):
    q=Decimal(1).scaleb(-n)
    return float(Decimal(repr(x)).quantize(q,rounding=ROUND_HALF_UP))
def val(s):
    s=s.strip(); return None if s=='NA' else int(s)
data={}; seam=[]
for s in SC:
    d={}
    for lo,hi in BATCHES:  # later batch overwrites -> keep LATER occurrence
        for row in csv.DictReader(open(path(s,lo,hi))):
            k=(int(row['Year']),row['Node'].strip())
            v=[val(row[x]) for x in DIMS]
            if k in d:
                for a,b,dim in zip(d[k],v,DIMS):
                    if a is not None and b is not None: seam.append((s,k[0],k[1],dim,abs(a-b)))
            d[k]=v
    data[s]=d
years=list(range(1880,2027))
for s in SC:
    assert set(data[s])=={(y,n) for y in years for n in NODES}, s
b1=[];b2=[];means={}
for y in years:
    for n in NODES:
        m=[];sd=[];neff=[];nacount=0
        for i,dim in enumerate(DIMS):
            vals=[data[s][(y,n)][i] for s in SC if data[s][(y,n)][i] is not None]
            nacount+=5-len(vals); neff.append(len(vals))
            if len(vals)>=3: m.append(r(statistics.mean(vals),1)); sd.append(r(statistics.stdev(vals),2))
            else: m.append(None); sd.append(None)
        means[(y,n)]=m
        Vs=[]
        for s in SC:
            c,k,st,a=data[s][(y,n)]
            if None not in (c,k,st,a): Vs.append(c+k-st+0.5*a)
        if len(Vs)>=3: vmin,vmax=min(Vs),max(Vs); vr=vmax-vmin
        else: vmin=vmax=vr=None
        nv=None if None in m else r(m[0]+m[1]-m[2]+0.5*m[3],1)
        b1.append([y,n]+m+[nv]); b2.append([y,n]+sd+[vr,vmin,vmax,min(neff),r(nacount/20,2)])
# bonds
bond={}
for y in years:
    for n in NODES:
        ci,ki,si,ai=means[(y,n)]
        if None in (ci,si,ai): bond[(y,n)]=(None,0); continue
        Bs=[]
        for j in NODES:
            if j==n: continue
            cj,kj,sj,aj=means[(y,j)]
            if None in (cj,sj,aj): continue
            Bs.append((0.6*ci*cj+0.4*ai*aj)*math.exp(-(si+sj)/20))
        bond[(y,n)]=(r(statistics.mean(Bs),3) if len(Bs)>=4 else None, len(Bs))
f=lambda x:'NA' if x is None else (str(int(x)) if isinstance(x,float) and x.is_integer() and False else str(x))
out1=['Society,Year,Node,Coherence,Capacity,Stress,Abstraction,Node Value,Bond Strength']
out2=['Society,Year,Node,C_sd,K_sd,S_sd,A_sd,V_range,V_min,V_max,n_eff,NA_rate,bond_n']
for a,b in zip(b1,b2):
    y,n=a[0],a[1]; bs,bn=bond[(y,n)]
    out1.append(','.join(['Sweden',str(y),n]+[f(x) for x in a[2:]]+[f(bs)]))
    out2.append(','.join(['Sweden',str(y),n]+[f(x) for x in b[2:]]+[str(bn)]))
sd_=[x[4] for x in seam]
seamline=f"SEAM: n_overlap_cells={len(sd_)}, mean_abs_diff={r(statistics.mean(sd_),2):.2f}, max_abs_diff={max(sd_):.2f}"
os.makedirs(f'{base}/aggregated_v2',exist_ok=True)
open(f'{base}/aggregated_v2/sweden_1880_2026_v2_block1_ensemble.csv','w').write('\n'.join(out1)+'\n')
open(f'{base}/aggregated_v2/sweden_1880_2026_v2_block2_envelope.csv','w').write('\n'.join(out2)+'\n')
open(f'{base}/aggregated_v2/sweden_1880_2026_v2_seam.txt','w').write(seamline+'\n')
with open(f'{base}/aggregated_v2/seam_cells.csv','w') as fh:
    fh.write('scorer,Year,Node,Dimension,abs_diff\n')
    for x in seam: fh.write(','.join(map(str,x))+'\n')
# verification
v=list(csv.DictReader(open(f'{base}/aggregated_v2/sweden_1880_2026_v2_block2_envelope.csv')))
assert len(set(x['V_range'] for x in v))>1
for x in v: assert (int(x['n_eff'])<5)==(float(x['NA_rate'])>0)
assert len(out1)==len(out2)==147*8+1
print(seamline, len(out1)-1)
