import csv, statistics as st, sys
base=sys.argv[1] if len(sys.argv)>1 else '.'
SC=['u_a3','u_h7','u_p2','u_w5','u_z8']
BATCHES=['1990Q1_1997Q4','1997Q4_2004Q4','2004Q4_2012Q4','2012Q4_2019Q4','2019Q4_2026Q4']
Q=[f'{y}Q{q}' for y in range(1990,2027) for q in range(1,5)]
b1=list(csv.DictReader(open(f'{base}/aggregated/ukraine_1990Q1_2026Q4_block1_ensemble.csv')))
b2=[x for x in csv.DictReader(open(f'{base}/aggregated/ukraine_1990Q1_2026Q4_block2_envelope.csv')) if not x['Society'].startswith('#')]
sysv={q:st.mean(float(x['Node Value']) for x in b1 if x['Year']==q) for q in Q}
def V(row): c,k,t,a=(int(row[d]) for d in ['Coherence','Capacity','Stress','Abstraction']); return c+k-t+0.5*a
# per scorer, per batch, system V by quarter
P={}
for s in SC:
    for b in BATCHES:
        d={}
        for row in csv.DictReader(open(f'{base}/raw/{s}/{b}.csv')): d.setdefault(row['Year'],[]).append(V(row))
        P[(s,b)]={q:st.mean(v) for q,v in d.items()}
def kept(s,q):  # later batch wins at overlap
    for b in reversed(BATCHES):
        if q in P[(s,b)]: return P[(s,b)][q]
steps={Q[i]:sysv[Q[i]]-sysv[Q[i-1]] for i in range(1,len(Q))}
absall=sorted((abs(v) for v in steps.values()),reverse=True)
rank=lambda q: absall.index(abs(steps[q]))+1
L=[]
L.append('Seam check, Ukraine 1990Q1-2026Q4, quarterly. Each scorer ran five batches; each batch after the first opens on the last quarter of the batch before (overlap 1 quarter). The later batch is kept at the overlap.')
L.append(f'Ensemble system mean V: median |quarter step| {st.median(absall):.2f}, 90th pct {absall[int(.1*len(absall))]:.2f}, max {absall[0]:.2f} (n={len(absall)} steps)')
L.append('')
L.append('1. Batch joins. Step into the overlap quarter (earlier batch\'s previous quarter -> later batch\'s overlap quarter), and the same-scorer level shift at the overlap quarter (later batch minus earlier batch, system V):')
for i,b in enumerate(BATCHES[1:],1):
    oq=b.split('_')[0]; pq=Q[Q.index(oq)-1]; nq=Q[Q.index(oq)+1]; eb=BATCHES[i-1]
    shifts=[P[(s,b)][oq]-P[(s,eb)][oq] for s in SC]
    L.append(f'  {pq}->{oq}: ensemble step {steps[oq]:+.2f} (rank {rank(oq)} of {len(absall)}); next step {oq}->{nq} {steps[nq]:+.2f}')
    L.append('      level shift at '+oq+' by scorer: '+' '.join(f'{s} {x:+.2f}' for s,x in zip(SC,shifts))+f'; mean {st.mean(shifts):+.2f}')
L.append('')
L.append('2. The year 2000 (no batch join here; 2000 sits inside batch 1997Q4-2004Q4 for every scorer):')
for q in ['1999Q4','2000Q1','2000Q2']:
    L.append(f'  {Q[Q.index(q)-1]}->{q}: ensemble {steps[q]:+.2f} (rank {rank(q)}); scorers '+' '.join(f'{s} {kept(s,q)-kept(s,Q[Q.index(q)-1]):+.2f}' for s in SC))
ann=lambda y: sysv[f'{y}Q4']
L.append(f'  Annual (Q4 to Q4): 1998->1999 {ann(1999)-ann(1998):+.2f}, 1999->2000 {ann(2000)-ann(1999):+.2f}, 2000->2001 {ann(2001)-ann(2000):+.2f}')
L.append('')
L.append('3. Largest ensemble quarter steps:')
for q,v in sorted(steps.items(),key=lambda kv:-abs(kv[1]))[:15]:
    L.append(f'  {Q[Q.index(q)-1]}->{q}: {v:+.2f}')
open(f'{base}/aggregated/seam_check.txt','w').write('\n'.join(L)+'\n')
print('\n'.join(L))
print()
yr={y:st.mean(sysv[f'{y}Q{i}'] for i in range(1,5)) for y in range(1990,2027)}
print('annual mean of quarters:',' '.join(f'{y}:{v:.1f}' for y,v in yr.items()))
print('decade means:',' '.join(f'{d}s:{st.mean(yr[y] for y in range(d,min(d+10,2027))):.1f}' for d in range(1990,2030,10)))
print('min',min(sysv,key=sysv.get),round(min(sysv.values()),2),'max',max(sysv,key=sysv.get),round(max(sysv.values()),2))
print('mean V_range',round(st.mean(float(x['V_range']) for x in b2),2))
for s in SC: print(s,'mean V',round(st.mean(kept(s,q) for q in Q),2))
# widest cells and quarters
w=sorted(b2,key=lambda x:-float(x['V_range']))[:10]
print('widest cells:',' | '.join(f"{x['Year']} {x['Node']} {x['V_min']}..{x['V_max']}" for x in w))
qr={q:st.mean(float(x['V_range']) for x in b2 if x['Year']==q) for q in Q}
print('widest quarters:',sorted(qr,key=qr.get,reverse=True)[:8])
nm={}
for x in b1: nm.setdefault(x['Node'],[]).append(float(x['Node Value']))
print('node mean V:',{k:round(st.mean(v),1) for k,v in nm.items()})
neg=[(x['Year'],x['Node'],x['Node Value']) for x in b1 if float(x['Node Value'])<0]
print('negative node values:',len(neg), neg[:12])
