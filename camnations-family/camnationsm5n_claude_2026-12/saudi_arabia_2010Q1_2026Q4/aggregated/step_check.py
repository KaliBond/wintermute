# Step check for the single-pass re-score (no batch joins), with comparison against the superseded batched run.
import csv, statistics as st, sys
base=sys.argv[1] if len(sys.argv)>1 else '.'
SC=['s_b4','s_e2','s_k6','s_r1','s_y9']
NODES=['Helm','Shield','Lore','Stewards','Craft','Hands','Archive','Flow']
Q=[f'{y}Q{q}' for y in range(2010,2027) for q in range(1,5)]
def load(p):
    b1=list(csv.DictReader(open(p+'_block1_ensemble.csv')))
    b2=[x for x in csv.DictReader(open(p+'_block2_envelope.csv')) if not x['Society'].startswith('#')]
    return b1,b2
b1,b2=load(f'{base}/aggregated/saudi_arabia_2010Q1_2026Q4')
o1,o2=load(f'{base}/superseded_batched/aggregated/saudi_arabia_2010Q1_2026Q4')
sysv=lambda b:{q:st.mean(float(x['Node Value']) for x in b if x['Year']==q) for q in Q}
S,O=sysv(b1),sysv(o1)
def V(row): c,k,t,a=(int(row[d]) for d in ['Coherence','Capacity','Stress','Abstraction']); return c+k-t+0.5*a
P={}
for s in SC:
    d={}
    for row in csv.DictReader(open(f'{base}/raw/{s}/2010Q1_2026Q4.csv')): d.setdefault(row['Year'],[]).append(V(row))
    P[s]={q:st.mean(v) for q,v in d.items()}
steps={Q[i]:S[Q[i]]-S[Q[i-1]] for i in range(1,len(Q))}
osteps={Q[i]:O[Q[i]]-O[Q[i-1]] for i in range(1,len(Q))}
absall=sorted((abs(v) for v in steps.values()),reverse=True)
rank=lambda q: absall.index(abs(steps[q]))+1
L=['Step check, Saudi Arabia 2010Q1-2026Q4, quarterly, single-pass re-score. Each of the five scorers scored all 68 quarters in one pass, so the run has no batch joins.',
   f'Ensemble system mean V: median |quarter step| {st.median(absall):.2f}, 90th pct {absall[int(.1*len(absall))]:.2f}, max {absall[0]:.2f} (n={len(absall)} steps)','',
   '1. The two quarters where the superseded batched run had joins (single-pass step vs batched step):']
for q in ['2015Q4','2021Q2']:
    nq=Q[Q.index(q)+1]; pq=Q[Q.index(q)-1]
    L.append(f'  {pq}->{q}: single-pass {steps[q]:+.2f} (rank {rank(q)} of {len(absall)}), batched {osteps[q]:+.2f}; next step {q}->{nq} single-pass {steps[nq]:+.2f}, batched {osteps[nq]:+.2f}')
    L.append('      step by scorer (single-pass): '+' '.join(f'{s} {P[s][q]-P[s][pq]:+.2f}' for s in SC))
L+=['','2. Largest ensemble quarter steps (single-pass):']
for q,v in sorted(steps.items(),key=lambda kv:-abs(kv[1]))[:15]:
    pq=Q[Q.index(q)-1]; agree=sum(1 for s in SC if (P[s][q]-P[s][pq])*v>0)
    L.append(f'  {pq}->{q}: {v:+.2f} (scorers moving the same way: {agree} of 5)')
L+=['','3. Level against the batched run (single-pass minus batched, system mean V):']
for a,b in [('2010Q1','2015Q3'),('2015Q4','2021Q1'),('2021Q2','2026Q4')]:
    qs=Q[Q.index(a):Q.index(b)+1]
    L.append(f'  {a}-{b}: {st.mean(S[q]-O[q] for q in qs):+.2f}')
c=st.correlation([S[q] for q in Q],[O[q] for q in Q])
L.append(f'  correlation of the two quarterly series: {c:.2f}')
open(f'{base}/aggregated/step_check.txt','w').write('\n'.join(L)+'\n')
print('\n'.join(L)); print()
yr=lambda D:{y:st.mean(D[f'{y}Q{i}'] for i in range(1,5)) for y in range(2010,2027)}
print('annual single:',' '.join(f'{y}:{v:.1f}' for y,v in yr(S).items()))
print('annual batch :',' '.join(f'{y}:{v:.1f}' for y,v in yr(O).items()))
print('min',min(S,key=S.get),round(min(S.values()),2),'max',max(S,key=S.get),round(max(S.values()),2))
print('mean V_range',round(st.mean(float(x['V_range']) for x in b2),2),'batched',round(st.mean(float(x['V_range']) for x in o2),2))
for s in SC: print(s,'mean V',round(st.mean(P[s].values()),2))
nd={}
for x in b2: nd.setdefault(x['Node'],[]).append(float(x['V_range']))
print('node mean V_range:',{k:round(st.mean(v),2) for k,v in sorted(nd.items(),key=lambda kv:-st.mean(kv[1]))})
for dim in ['C_sd','K_sd','S_sd','A_sd']:
    print(dim,{k:round(st.mean(float(x[dim]) for x in b2 if x['Node']==k),2) for k in nd})
nm={};om={}
for x in b1: nm.setdefault(x['Node'],[]).append(float(x['Node Value']))
for x in o1: om.setdefault(x['Node'],[]).append(float(x['Node Value']))
print('node mean V single:',{k:round(st.mean(v),1) for k,v in nm.items()})
print('node mean V batch :',{k:round(st.mean(v),1) for k,v in om.items()})
print('negative node values:',sum(1 for x in b1 if float(x['Node Value'])<0))
w=sorted(b2,key=lambda x:-float(x['V_range']))[:8]
print('widest cells:',' | '.join(f"{x['Year']} {x['Node']} {x['V_min']}..{x['V_max']}" for x in w))
