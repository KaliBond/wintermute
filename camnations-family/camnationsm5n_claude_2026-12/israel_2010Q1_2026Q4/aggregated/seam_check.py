# Step check for the single-pass Israel run, with the joins of the batched run it replaced (2015Q4, 2021Q4) as comparison points.
import csv, statistics as st, sys, os
base=sys.argv[1] if len(sys.argv)>1 else '.'
SC=['y_c1','y_f4','y_m7','y_r8','y_w2']
Q=[f'{y}Q{q}' for y in range(2010,2027) for q in range(1,5)]
def load(p): return list(csv.DictReader(open(p)))
b1=load(f'{base}/aggregated/israel_2010Q1_2026Q4_block1_ensemble.csv')
b2=[x for x in load(f'{base}/aggregated/israel_2010Q1_2026Q4_block2_envelope.csv') if not x['Society'].startswith('#')]
sysv={q:st.mean(float(x['Node Value']) for x in b1 if x['Year']==q) for q in Q}
def V(row): c,k,t,a=(int(row[d]) for d in ['Coherence','Capacity','Stress','Abstraction']); return c+k-t+0.5*a
P={}
for s in SC:
    d={}
    for row in csv.DictReader(open(f'{base}/raw/{s}/2010Q1_2026Q4.csv')): d.setdefault(row['Year'],[]).append(V(row))
    P[s]={q:st.mean(v) for q,v in d.items()}
steps={Q[i]:sysv[Q[i]]-sysv[Q[i-1]] for i in range(1,len(Q))}
absall=sorted((abs(v) for v in steps.values()),reverse=True)
rank=lambda q: absall.index(abs(steps[q]))+1
old=f'{base}/superseded_batched_run/aggregated/israel_2010Q1_2026Q4_block1_ensemble.csv'
oldv=None
if os.path.exists(old):
    ob=load(old); oldv={q:st.mean(float(x['Node Value']) for x in ob if x['Year']==q) for q in Q}
    osteps={Q[i]:oldv[Q[i]]-oldv[Q[i-1]] for i in range(1,len(Q))}
L=[]
L.append('Step check, Israel 2010Q1-2026Q4, quarterly, single pass: each scorer scored all 68 quarters in one go, so there are no batch joins.')
L.append(f'Ensemble system mean V: median |quarter step| {st.median(absall):.2f}, 90th pct {absall[int(.1*len(absall))]:.2f}, max {absall[0]:.2f} (n={len(absall)} steps)')
L.append('')
L.append('1. The old batch joins of the superseded run, as comparison points (no join here):')
for oq in ['2015Q4','2021Q4']:
    pq=Q[Q.index(oq)-1]; nq=Q[Q.index(oq)+1]
    t=f'  {pq}->{oq}: single-pass step {steps[oq]:+.2f} (rank {rank(oq)} of {len(absall)}); next {steps[nq]:+.2f}'
    if oldv: t+=f'.  Batched run: step {osteps[oq]:+.2f}, next {osteps[nq]:+.2f}'
    L.append(t)
    L.append('      scorers '+' '.join(f'{s} {P[s][oq]-P[s][pq]:+.2f}' for s in SC))
L.append('')
L.append('2. Major event quarters:')
for q in ['2014Q3','2020Q2','2023Q1','2023Q4','2024Q4','2026Q1','2026Q2']:
    L.append(f'  {Q[Q.index(q)-1]}->{q}: ensemble {steps[q]:+.2f} (rank {rank(q)}); scorers '+' '.join(f'{s} {P[s][q]-P[s][Q[Q.index(q)-1]]:+.2f}' for s in SC))
L.append('')
L.append('3. Largest ensemble quarter steps:')
for q,v in sorted(steps.items(),key=lambda kv:-abs(kv[1]))[:15]:
    L.append(f'  {Q[Q.index(q)-1]}->{q}: {v:+.2f}')
yr={y:st.mean(sysv[f'{y}Q{i}'] for i in range(1,5)) for y in range(2010,2027)}
L.append('')
L.append('4. Annual mean of quarters: '+' '.join(f'{y}:{v:.1f}' for y,v in yr.items()))
if oldv:
    oyr={y:st.mean(oldv[f'{y}Q{i}'] for i in range(1,5)) for y in range(2010,2027)}
    L.append('   Batched run:            '+' '.join(f'{y}:{v:.1f}' for y,v in oyr.items()))
    L.append('   Difference (single minus batched): '+' '.join(f'{y}:{yr[y]-oyr[y]:+.1f}' for y in yr))
    def mean_span(d,a,b): return st.mean(d[q] for q in Q[Q.index(a):Q.index(b)+1])
    for lab,a,b in [('2010Q1-2015Q3','2010Q1','2015Q3'),('2015Q4-2021Q3','2015Q4','2021Q3'),('2021Q4-2026Q4','2021Q4','2026Q4')]:
        L.append(f'   Mean over {lab} (old batch spans): single {mean_span(sysv,a,b):.2f}, batched {mean_span(oldv,a,b):.2f}')
    xs=[sysv[q] for q in Q]; ys=[oldv[q] for q in Q]
    L.append(f'   Correlation of quarterly system V, single vs batched: {st.correlation(xs,ys):.2f}')
open(f'{base}/aggregated/seam_check.txt','w').write('\n'.join(L)+'\n')
print('\n'.join(L)); print()
print('min',min(sysv,key=sysv.get),round(min(sysv.values()),2),'max',max(sysv,key=sysv.get),round(max(sysv.values()),2))
print('mean V_range',round(st.mean(float(x['V_range']) for x in b2),2))
nr={}
for x in b2: nr.setdefault(x['Node'],[]).append(float(x['V_range']))
print('node mean V_range:',sorted(((k,round(st.mean(v),2)) for k,v in nr.items()),key=lambda kv:-kv[1]))
for s in SC: print(s,'mean V',round(st.mean(P[s][q] for q in Q),2))
w=sorted(b2,key=lambda x:-float(x['V_range']))[:10]
print('widest cells:',' | '.join(f"{x['Year']} {x['Node']} {x['V_min']}..{x['V_max']}" for x in w))
nm={}
for x in b1: nm.setdefault(x['Node'],[]).append(float(x['Node Value']))
print('node mean V:',{k:round(st.mean(v),1) for k,v in nm.items()})
neg=[(x['Year'],x['Node'],x['Node Value']) for x in b1 if float(x['Node Value'])<0]
print('negative node values:',len(neg), neg[:12])
