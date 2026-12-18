import csv, statistics as st
base='/mnt/project-files/scoring/vietnam_1800_2026'
SC=['v_b2','v_d8','v_k4','v_q6','v_x1']; B=[1825,1850,1875,1900,1925,1950,1975,2000]
b1=list(csv.DictReader(open(f'{base}/aggregated/vietnam_1800_2026_block1_ensemble.csv')))
sysv={}
for y in range(1800,2027):
    sysv[y]=st.mean(float(x['Node Value']) for x in b1 if int(x['Year'])==y)
def per(s):
    d={}
    for row in csv.DictReader(open(f'{base}/raw/{s}/1800_2026.csv')):
        v=[row[k] for k in ['Coherence','Capacity','Stress','Abstraction']]
        if 'NA' in v: continue
        c,k,t,a=map(int,v); d.setdefault(int(row['Year']),[]).append(c+k-t+0.5*a)
    return {y:st.mean(v) for y,v in d.items()}
P={s:per(s) for s in SC}
steps={y:sysv[y]-sysv[y-1] for y in range(1801,2027)}
absall=sorted(abs(v) for v in steps.values())
L=[]
L.append('Seam check, Vietnam 1800-2026. Each scorer scored all years in one continuous context, writing nine part files.')
L.append('Part boundaries (first year of a new part file): '+', '.join(map(str,B)))
L.append(f'Ensemble system mean V: median |year step| {st.median(absall):.2f}, 90th pct {absall[int(.9*len(absall))]:.2f}, max {absall[-1]:.2f}')
L.append('Boundary steps, ensemble and per scorer (system mean V, t minus t-1):')
for y in B:
    L.append(f'  {y-1}->{y}: ensemble {steps[y]:+.2f}; scorers '+' '.join(f'{s} {P[s][y]-P[s][y-1]:+.2f}' for s in SC)+f'; rank of |step| among 226 = {sorted(absall,reverse=True).index(abs(steps[y]))+1}')
L.append('Largest ensemble steps:')
for y,v in sorted(steps.items(),key=lambda kv:-abs(kv[1]))[:12]:
    L.append(f'  {y-1}->{y}: {v:+.2f}')
open(f'{base}/aggregated/seam_check.txt','w').write('\n'.join(L)+'\n')
print('\n'.join(L))
print('decade means:',' '.join(f'{d}:{st.mean(sysv[y] for y in range(max(d,1800),min(d+10,2027))):.1f}' for d in range(1800,2030,10)))
print('min',min(sysv,key=sysv.get),round(min(sysv.values()),2),'max',max(sysv,key=sysv.get),round(max(sysv.values()),2))
print(' '.join(f'{y}:{sysv[y]:.1f}' for y in range(1800,2027)))
