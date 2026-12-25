# Step check for the single-pass Iran 2010Q1-2026Q4 run. No batch joins exist in this run, so this looks
# for genuine step changes, compares 2021Q4 (the old batch join) with the superseded batched run, and
# compares Q4 values with the yearly r2 series when its file is given.
import csv, statistics as st, sys, os
base=sys.argv[1] if len(sys.argv)>1 else '.'
old=sys.argv[2] if len(sys.argv)>2 else None   # superseded batched Block 1, optional
r2=sys.argv[3] if len(sys.argv)>3 else None    # Iran_ENS_1800_2026_claude_m5n_r2.csv, optional
SC=['s_c2','s_g8','s_k5','s_r1','s_v6']
NODES=['Helm','Shield','Lore','Stewards','Craft','Hands','Archive','Flow']
Q=[f'{y}Q{q}' for y in range(2010,2027) for q in range(1,5)]
nb=lambda rows:[x for x in rows if not x['Society'].startswith('#')]
b1=nb(list(csv.DictReader(open(f'{base}/aggregated/iran_2010Q1_2026Q4_block1_ensemble.csv'))))
b2=nb(list(csv.DictReader(open(f'{base}/aggregated/iran_2010Q1_2026Q4_block2_envelope.csv'))))
sysv={q:st.mean(float(x['Node Value']) for x in b1 if x['Year']==q) for q in Q}
def V(r): c,k,t,a=(int(r[d]) for d in ['Coherence','Capacity','Stress','Abstraction']); return c+k-t+0.5*a
P={}
for s in SC:
    d={}
    for r in csv.DictReader(open(f'{base}/raw/{s}/2010Q1_2026Q4.csv')): d.setdefault(r['Year'],[]).append(V(r))
    P[s]={q:st.mean(v) for q,v in d.items()}
steps={Q[i]:sysv[Q[i]]-sysv[Q[i-1]] for i in range(1,len(Q))}
absall=sorted((abs(v) for v in steps.values()),reverse=True)
rank=lambda q: absall.index(abs(steps[q]))+1
L=['Step check, Iran 2010Q1-2026Q4, quarterly, single-pass re-score. Each of the five scorers scored all 68 quarters in one pass, so the run has no batch joins.',
   f'Ensemble system mean V: median |quarter step| {st.median(absall):.2f}, 90th pct {absall[int(.1*len(absall))]:.2f}, max {absall[0]:.2f} (n={len(absall)} steps)','']
L.append('1. The old batch joins (2016Q4 and 2021Q4 in the superseded batched run): steps here, ensemble and by scorer')
for q in ['2016Q4','2021Q4','2022Q1']:
    p=Q[Q.index(q)-1]
    L.append(f'  {p}->{q}: ensemble {steps[q]:+.2f} (rank {rank(q)} of {len(absall)}); scorers '+' '.join(f'{s} {P[s][q]-P[s][p]:+.2f}' for s in SC))
if old and os.path.exists(old):
    ob=nb(list(csv.DictReader(open(old)))); ov={q:st.mean(float(x['Node Value']) for x in ob if x['Year']==q) for q in Q}
    L.append('  Batched run for comparison: '+', '.join(f'{Q[Q.index(q)-1]}->{q} {ov[q]-ov[Q[Q.index(q)-1]]:+.2f}' for q in ['2016Q4','2021Q4','2022Q1']))
    L.append(f'  System V, single pass vs batched: correlation {st.correlation([sysv[q] for q in Q],[ov[q] for q in Q]):.2f}; mean {st.mean(sysv.values()):.2f} vs {st.mean(ov.values()):.2f}')
    for per,qs in [('2010Q1-2016Q3',Q[:27]),('2016Q4-2021Q3',Q[27:47]),('2021Q4-2022Q2',Q[47:50]),('2022Q3-2026Q4',Q[50:])]:
        L.append(f'    {per}: single pass {st.mean(sysv[q] for q in qs):.2f}, batched {st.mean(ov[q] for q in qs):.2f}, difference {st.mean(sysv[q]-ov[q] for q in qs):+.2f}')
L.append('')
L.append('2. Largest ensemble quarter steps (with how many of the five scorers move the same way):')
for q,v in sorted(steps.items(),key=lambda kv:-abs(kv[1]))[:15]:
    p=Q[Q.index(q)-1]; same=sum(1 for s in SC if (P[s][q]-P[s][p])*v>0)
    L.append(f'  {p}->{q}: {v:+.2f} ({same}/5 same direction)')
if r2 and os.path.exists(r2):
    y=nb(list(csv.DictReader(open(r2))))
    Qs={yr:sysv[f'{yr}Q4'] for yr in range(2010,2027)}; Ys={yr:st.mean(float(x['Node Value']) for x in y if x['Year']==str(yr)) for yr in range(2010,2027)}
    L.append(''); L.append('3. Q4 values against the yearly r2 series (system mean V):')
    L.append('  '+' '.join(f'{yr}:{Qs[yr]:.2f}/{Ys[yr]:.2f}' for yr in Qs))
    L.append(f'  correlation {st.correlation(list(Qs.values()),list(Ys.values())):.2f}; mean {st.mean(Qs.values()):.2f} vs {st.mean(Ys.values()):.2f}; mean abs gap {st.mean(abs(Qs[k]-Ys[k]) for k in Qs):.2f}')
    nq={(x['Year'][:4],x['Node']):float(x['Node Value']) for x in b1 if x['Year'].endswith('Q4')}
    ny={(x['Year'],x['Node']):float(x['Node Value']) for x in y if 2010<=int(x['Year'])<=2026}
    k=sorted(nq); L.append(f'  node-year correlation {st.correlation([nq[i] for i in k],[ny[i] for i in k]):.2f}')
    L.append('  node means here/r2: '+' '.join(f"{n} {st.mean(nq[i] for i in k if i[1]==n):.1f}/{st.mean(ny[i] for i in k if i[1]==n):.1f}" for n in NODES))
L.append('')
yr={y:st.mean(sysv[f'{y}Q{i}'] for i in range(1,5)) for y in range(2010,2027)}
L.append('4. Summary')
L.append('  annual mean of quarters: '+' '.join(f'{y}:{v:.1f}' for y,v in yr.items()))
L.append(f'  min {min(sysv,key=sysv.get)} {min(sysv.values()):.2f}; max {max(sysv,key=sysv.get)} {max(sysv.values()):.2f}')
L.append(f"  mean V_range {st.mean(float(x['V_range']) for x in b2):.2f}; per-scorer mean V "+' '.join(f'{s} {st.mean(P[s].values()):.2f}' for s in SC))
ns={}
for x in b2: ns.setdefault(x['Node'],[]).append(float(x['V_range']))
L.append('  node mean V_range: '+' '.join(f'{k} {st.mean(v):.2f}' for k,v in sorted(ns.items(),key=lambda kv:-st.mean(kv[1]))))
w=sorted(b2,key=lambda x:-float(x['V_range']))[:10]
L.append('  widest cells: '+' | '.join(f"{x['Year']} {x['Node']} {x['V_min']}..{x['V_max']}" for x in w))
qr={q:st.mean(float(x['V_range']) for x in b2 if x['Year']==q) for q in Q}
L.append('  widest quarters: '+' '.join(sorted(qr,key=qr.get,reverse=True)[:8]))
nm={}
for x in b1: nm.setdefault(x['Node'],[]).append(float(x['Node Value']))
L.append('  node mean V: '+' '.join(f'{k} {st.mean(v):.1f}' for k,v in nm.items()))
neg=[(x['Year'],x['Node'],x['Node Value']) for x in b1 if float(x['Node Value'])<0]
L.append(f'  negative node values: {len(neg)}: '+'; '.join(f'{a} {b} {c}' for a,b,c in neg))
open(f'{base}/aggregated/step_check.txt','w').write('\n'.join(L)+'\n')
print('\n'.join(L))
