# Step check for the UAE 2010Q1-2026Q4 single-pass re-score. Each of the five scorers covered all
# 68 quarters in one continuous pass, so there are no batch joins. The check lists the largest
# quarter steps, the steps at the two quarters where the superseded batched run had its joins
# (2015Q3, 2021Q2) and at each calendar-year turn, and, if the batched run's Block 1 is given,
# compares the two runs quarter by quarter.
# Usage: python aggregated/seam_check.py [run_folder] [batched_block1_csv]
import csv, statistics as st, sys, os
base=sys.argv[1] if len(sys.argv)>1 else '.'
old_b1=sys.argv[2] if len(sys.argv)>2 else None
SC=['f_a2','f_d9','f_m4','f_p7','f_t1']
Q=[f'{y}Q{q}' for y in range(2010,2027) for q in range(1,5)]
def sysmean(path):
    rows=[x for x in csv.DictReader(open(path)) if not x['Society'].startswith('#')]
    return {q:st.mean(float(x['Node Value']) for x in rows if x['Year']==q) for q in Q}, rows
sysv,b1=sysmean(f'{base}/aggregated/uae_2010Q1_2026Q4_block1_ensemble.csv')
b2=[x for x in csv.DictReader(open(f'{base}/aggregated/uae_2010Q1_2026Q4_block2_envelope.csv')) if not x['Society'].startswith('#')]
def V(row): c,k,t,a=(int(row[d]) for d in ['Coherence','Capacity','Stress','Abstraction']); return c+k-t+0.5*a
P={}
for s in SC:
    d={}
    for row in csv.DictReader(open(f'{base}/raw/{s}/2010Q1_2026Q4.csv')): d.setdefault(row['Year'],[]).append(V(row))
    P[s]={q:st.mean(v) for q,v in d.items()}
steps={Q[i]:sysv[Q[i]]-sysv[Q[i-1]] for i in range(1,len(Q))}
absall=sorted((abs(v) for v in steps.values()),reverse=True)
rank=lambda q: absall.index(abs(steps[q]))+1
prev=lambda q: Q[Q.index(q)-1]
L=[]
L.append('Step check, UAE 2010Q1-2026Q4, quarterly, single-pass re-score. Each scorer covered all 68 quarters in one continuous pass: there are no batch joins.')
L.append(f'Ensemble system mean V: median |quarter step| {st.median(absall):.2f}, 90th pct {absall[int(.1*len(absall))]:.2f}, max {absall[0]:.2f} (n={len(absall)} steps)')
L.append('')
L.append("1. Former join quarters of the superseded batched run (2015Q3, 2021Q2). Ensemble step and each scorer's own step:")
for q in ['2015Q3','2021Q2']:
    nq=Q[Q.index(q)+1]
    L.append(f'  {prev(q)}->{q}: ensemble {steps[q]:+.2f} (rank {rank(q)} of {len(absall)}); next step {q}->{nq} {steps[nq]:+.2f}')
    L.append('      scorers: '+' '.join(f'{s} {P[s][q]-P[s][prev(q)]:+.2f}' for s in SC))
L.append('')
L.append('2. Calendar-year turns (Q4 to Q1):')
for y in range(2011,2027):
    q=f'{y}Q1'; L.append(f'  {y-1}Q4->{q}: ensemble {steps[q]:+.2f} (rank {rank(q)})')
L.append('')
L.append('3. Largest ensemble quarter steps, with how many of the five scorers moved the same way:')
for q,v in sorted(steps.items(),key=lambda kv:-abs(kv[1]))[:15]:
    same=sum(1 for s in SC if (P[s][q]-P[s][prev(q)])*v>0)
    L.append(f'  {prev(q)}->{q}: {v:+.2f} ({same}/5 same direction)')
if old_b1 and os.path.exists(old_b1):
    oldv,_=sysmean(old_b1)
    d=[sysv[q]-oldv[q] for q in Q]
    L.append('')
    L.append('4. Against the superseded batched run (system mean V, this run minus batched):')
    L.append(f'  correlation {st.correlation([sysv[q] for q in Q],[oldv[q] for q in Q]):.3f}; mean diff {st.mean(d):+.2f}; mean |diff| {st.mean(abs(x) for x in d):.2f}; max |diff| {max(abs(x) for x in d):.2f} at {Q[max(range(len(d)),key=lambda i:abs(d[i]))]}')
    for n,(a,b) in enumerate([('2010Q1','2015Q2'),('2015Q3','2021Q1'),('2021Q2','2026Q4')],1):
        qq=Q[Q.index(a):Q.index(b)+1]
        L.append(f'  {a}-{b} (old batch {n}): mean diff {st.mean(sysv[q]-oldv[q] for q in qq):+.2f}')
    for q in ['2015Q3','2021Q2','2020Q1','2026Q1']:
        L.append(f'  step {prev(q)}->{q}: batched {oldv[q]-oldv[prev(q)]:+.2f}, single-pass {steps[q]:+.2f}')
open(f'{base}/aggregated/seam_check.txt','w').write('\n'.join(L)+'\n')
print('\n'.join(L))
print()
yr={y:st.mean(sysv[f'{y}Q{i}'] for i in range(1,5)) for y in range(2010,2027)}
print('annual mean of quarters:',' '.join(f'{y}:{v:.1f}' for y,v in yr.items()))
print('decade means:',' '.join(f'{d}s:{st.mean(yr[y] for y in range(d,min(d+10,2027))):.1f}' for d in (2010,2020)))
print('min',min(sysv,key=sysv.get),round(min(sysv.values()),2),'max',max(sysv,key=sysv.get),round(max(sysv.values()),2))
print('mean V_range',round(st.mean(float(x['V_range']) for x in b2),2))
for s in SC: print(s,'mean V',round(st.mean(P[s][q] for q in Q),2))
w=sorted(b2,key=lambda x:-float(x['V_range']))[:10]
print('widest cells:',' | '.join(f"{x['Year']} {x['Node']} {x['V_min']}..{x['V_max']}" for x in w))
qr={q:st.mean(float(x['V_range']) for x in b2 if x['Year']==q) for q in Q}
print('widest quarters:',sorted(qr,key=qr.get,reverse=True)[:8])
nr={}
for x in b2: nr.setdefault(x['Node'],[]).append(float(x['V_range']))
print('mean V_range by node:',{k:round(st.mean(v),2) for k,v in nr.items()})
for dd in ['C_sd','K_sd','S_sd','A_sd']: print(dd, round(st.mean(float(x[dd]) for x in b2),2))
nm={}
for x in b1: nm.setdefault(x['Node'],[]).append(float(x['Node Value']))
print('node mean V:',{k:round(st.mean(v),1) for k,v in nm.items()})
mn=min(b1,key=lambda x:float(x['Node Value'])); mx=max(b1,key=lambda x:float(x['Node Value']))
print('node V min',mn['Year'],mn['Node'],mn['Node Value'],'max',mx['Year'],mx['Node'],mx['Node Value'])
print('negative node values:',sum(1 for x in b1 if float(x['Node Value'])<0))
g={(x['Year'],x['Node']):x for x in b1}
for q in ['2015Q2','2015Q3','2019Q4','2020Q1','2020Q2','2025Q4','2026Q1','2026Q4']:
    print(q,' '.join(f"{n[:4]}:{g[(q,n)]['Node Value']}" for n in ['Helm','Shield','Lore','Stewards','Craft','Hands','Archive','Flow']))
