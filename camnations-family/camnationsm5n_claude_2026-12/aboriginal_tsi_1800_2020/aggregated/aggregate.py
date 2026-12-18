# Steps A-F of the camnationsm5n aggregation prompt, as a script (adapted from the Italy 1861-2026 script).
# Each scorer scored 1800-2020 (five-yearly points) in one continuous context, so there are no overlap years (Step A has nothing to de-duplicate).
import csv, math, statistics, os
from decimal import Decimal, ROUND_HALF_UP
base='/mnt/project-files/scoring/aboriginal_tsi_1800_2020'
SC=['a_c7','a_f2','a_j9','a_n4','a_t5']
NODES=['Helm','Shield','Lore','Stewards','Craft','Hands','Archive','Flow']
DIMS=['Coherence','Capacity','Stress','Abstraction']
def r(x,n): return float(Decimal(repr(x)).quantize(Decimal(1).scaleb(-n),rounding=ROUND_HALF_UP))
def val(s): s=s.strip(); return None if s=='NA' else int(s)
SOC='Aboriginal and Torres Strait Islander peoples of Australia'
data={}
for s in SC:
    d={}
    for row in csv.DictReader(open(f'{base}/raw/{s}/1800_2020.csv')):
        k=(int(row['Year']),row['Node'].strip()); assert k not in d,(s,k)
        d[k]=[val(row[x]) for x in DIMS]
    data[s]=d
years=list(range(1800,2021,5))
for s in SC: assert set(data[s])=={(y,n) for y in years for n in NODES}, s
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
        vmin,vmax,vr=(min(Vs),max(Vs),max(Vs)-min(Vs)) if len(Vs)>=3 else (None,None,None)
        nv=None if None in m else r(m[0]+m[1]-m[2]+0.5*m[3],1)
        b1.append([y,n]+m+[nv]); b2.append([y,n]+sd+[vr,vmin,vmax,min(neff),r(nacount/20,2)])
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
f=lambda x:'NA' if x is None else str(x)
out1=['Society,Year,Node,Coherence,Capacity,Stress,Abstraction,Node Value,Bond Strength']
out2=['Society,Year,Node,C_sd,K_sd,S_sd,A_sd,V_range,V_min,V_max,n_eff,NA_rate,bond_n']
for a,b in zip(b1,b2):
    y,n=a[0],a[1]; bs,bn=bond[(y,n)]
    out1.append(','.join([SOC,str(y),n]+[f(x) for x in a[2:]]+[f(bs)]))
    out2.append(','.join([SOC,str(y),n]+[f(x) for x in b[2:]]+[str(bn)]))
seamline="SEAM: n_overlap_cells=0 (each scorer ran 1800-2020 (five-yearly points) in one continuous context; no batch overlap). See seam_check.txt for the boundary step test."
o=f'{base}/aggregated'
open(f'{o}/aboriginal_tsi_1800_2020_block1_ensemble.csv','w').write('\n'.join(out1)+'\n')
open(f'{o}/aboriginal_tsi_1800_2020_block2_envelope.csv','w').write('\n'.join(out2)+'\n')
open(f'{o}/aboriginal_tsi_1800_2020_seam.txt','w').write(seamline+'\n')
v=list(csv.DictReader(open(f'{o}/aboriginal_tsi_1800_2020_block2_envelope.csv')))
assert len(set(x['V_range'] for x in v))>1
for x in v: assert (int(x['n_eff'])<5)==(float(x['NA_rate'])>0)
assert len(out1)==len(out2)==45*8+1
print(seamline, len(out1)-1)
