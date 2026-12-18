# camnationsm5n aggregation steps A-F (adapted from the Iceland/Denmark aggregate.py) for a quarterly run.
# Five scorers, each covering 1990Q1-2026Q4 in five batches that overlap by one quarter.
import csv, math, statistics, os, sys
from decimal import Decimal, ROUND_HALF_UP
base=sys.argv[1] if len(sys.argv)>1 else '.'
SC=['u_a3','u_h7','u_p2','u_w5','u_z8']
BATCHES=['1990Q1_1997Q4','1997Q4_2004Q4','2004Q4_2012Q4','2012Q4_2019Q4','2019Q4_2026Q4']
NODES=['Helm','Shield','Lore','Stewards','Craft','Hands','Archive','Flow']
DIMS=['Coherence','Capacity','Stress','Abstraction']
def r(x,n): return float(Decimal(repr(x)).quantize(Decimal(1).scaleb(-n),rounding=ROUND_HALF_UP))
def val(s): s=s.strip(); return None if s=='NA' else int(s)
Q=[f'{y}Q{q}' for y in range(1990,2027) for q in range(1,5)]
data={}; seam=[]
for s in SC:
    d={}
    for b in BATCHES:
        for row in csv.DictReader(open(f'{base}/raw/{s}/{b}.csv')):
            k=(row['Year'].strip(),row['Node'].strip()); v=[val(row[x]) for x in DIMS]
            if k in d:  # Step A: overlap quarter; keep the later batch, record the difference
                for old,new,dim in zip(d[k],v,DIMS):
                    if old is not None and new is not None: seam.append((s,k[0],k[1],dim,abs(old-new),old,new))
            d[k]=v
    assert set(d)=={(q,n) for q in Q for n in NODES}, s
    data[s]=d
b1=[];b2=[];means={}
for q in Q:
    for n in NODES:
        m=[];sd=[];neff=[];nacount=0
        for i,dim in enumerate(DIMS):
            vals=[data[s][(q,n)][i] for s in SC if data[s][(q,n)][i] is not None]
            nacount+=5-len(vals); neff.append(len(vals))
            if len(vals)>=3: m.append(r(statistics.mean(vals),1)); sd.append(r(statistics.stdev(vals),2))
            else: m.append(None); sd.append(None)
        means[(q,n)]=m
        Vs=[]
        for s in SC:
            c,k,st,a=data[s][(q,n)]
            if None not in (c,k,st,a): Vs.append(c+k-st+0.5*a)
        vmin,vmax,vr=(min(Vs),max(Vs),max(Vs)-min(Vs)) if len(Vs)>=3 else (None,None,None)
        nv=None if None in m else r(m[0]+m[1]-m[2]+0.5*m[3],1)
        b1.append([q,n]+m+[nv]); b2.append([q,n]+sd+[vr,vmin,vmax,min(neff),r(nacount/20,2)])
bond={}
for q in Q:
    for n in NODES:
        ci,ki,si,ai=means[(q,n)]
        if None in (ci,si,ai): bond[(q,n)]=(None,0); continue
        Bs=[]
        for j in NODES:
            if j==n: continue
            cj,kj,sj,aj=means[(q,j)]
            if None in (cj,sj,aj): continue
            Bs.append((0.6*ci*cj+0.4*ai*aj)*math.exp(-(si+sj)/20))
        bond[(q,n)]=(r(statistics.mean(Bs),3) if len(Bs)>=4 else None, len(Bs))
f=lambda x:'NA' if x is None else str(x)
out1=['Society,Year,Node,Coherence,Capacity,Stress,Abstraction,Node Value,Bond Strength']
out2=['Society,Year,Node,C_sd,K_sd,S_sd,A_sd,V_range,V_min,V_max,n_eff,NA_rate,bond_n']
for a,b in zip(b1,b2):
    q,n=a[0],a[1]; bs,bn=bond[(q,n)]
    out1.append(','.join(['Ukraine',q,n]+[f(x) for x in a[2:]]+[f(bs)]))
    out2.append(','.join(['Ukraine',q,n]+[f(x) for x in b[2:]]+[str(bn)]))
diffs=[x[4] for x in seam]
seamline=f"SEAM: n_overlap_cells={len(diffs)}, mean_abs_diff={statistics.mean(diffs):.2f}, max_abs_diff={max(diffs)}"
o=f'{base}/aggregated'
open(f'{o}/ukraine_1990Q1_2026Q4_block1_ensemble.csv','w').write('\n'.join(out1)+'\n')
open(f'{o}/ukraine_1990Q1_2026Q4_block2_envelope.csv','w').write('\n'.join(out2)+'\n')
# README as notes below the envelope data, in the form scripts/add_envelope_notes.py writes:
# a '#' break row, then one row per notes line, first field starting with '#', other fields empty
import io
def readme_notes(path, width=13):
    rel='camnations-family/camnationsm5n_claude_2026-12/ukraine_1990Q1_2026Q4/README.md'
    lines=[f'# NOTES, NOT DATA. The rows from here down are the README for this run, copied from {rel}.',
           '# Every notes row starts with #. To load only the data, skip rows whose first field starts with #.', '#']
    lines+=[('# '+ln) if ln.strip() else '#' for ln in open(path,encoding='utf-8').read().rstrip('\n').split('\n')]
    buf=io.StringIO(); w=csv.writer(buf,lineterminator='\n')
    for ln in ['#']+lines: w.writerow([ln]+['']*(width-1))
    return buf.getvalue()
open(f'{o}/ukraine_1990Q1_2026Q4_block2_envelope.csv','a').write(readme_notes(f'{base}/README.md'))
with open(f'{o}/ukraine_1990Q1_2026Q4_seam.txt','w') as fh:
    fh.write(seamline+'\n\nOverlap quarters (scored at the end of one batch and again at the start of the next, same scorer): 1997Q4, 2004Q4, 2012Q4, 2019Q4\n')
    for oq in ['1997Q4','2004Q4','2012Q4','2019Q4']:
        dd=[x for x in seam if x[1]==oq]
        fh.write(f'  {oq}: cells={len(dd)} mean_abs_diff={statistics.mean(x[4] for x in dd):.2f} max={max(x[4] for x in dd)} cells_differing={sum(1 for x in dd if x[4]>0)}\n')
        for s in SC:
            ds=[x[4] for x in dd if x[0]==s]; fh.write(f'      {s}: mean_abs_diff={statistics.mean(ds):.2f}\n')
v=[x for x in csv.DictReader(open(f'{o}/ukraine_1990Q1_2026Q4_block2_envelope.csv')) if not x['Society'].startswith('#')]
assert len(v)==148*8
assert len(set(x['V_range'] for x in v))>1
for x in v: assert (int(x['n_eff'])<5)==(float(x['NA_rate'])>0)
assert len(out1)==len(out2)==148*8+1
print(seamline, len(out1)-1)
