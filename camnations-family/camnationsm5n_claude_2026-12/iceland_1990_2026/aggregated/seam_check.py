import csv, statistics as st
base='/mnt/project-files/scoring/iceland_1990_2026'
SC=['i_k4','i_r8','i_b2','i_t9','i_m6']; B=[2009]
b1=list(csv.DictReader(open(f'{base}/aggregated/iceland_1990_2026_block1_ensemble.csv')))
sysv={}
for y in range(1990,2027):
    sysv[y]=st.mean(float(x['Node Value']) for x in b1 if int(x['Year'])==y)
def per(s):
    d={}
    for row in csv.DictReader(open(f'{base}/raw/{s}/1990_2026.csv')):
        v=[row[k] for k in ['Coherence','Capacity','Stress','Abstraction']]
        if 'NA' in v: continue
        c,k,t,a=map(int,v); d.setdefault(int(row['Year']),[]).append(c+k-t+0.5*a)
    return {y:st.mean(v) for y,v in d.items()}
P={s:per(s) for s in SC}
steps={y:sysv[y]-sysv[y-1] for y in range(1991,2027)}
absall=sorted(abs(v) for v in steps.values())
L=[]
L.append('Seam check, Iceland 1990-2026. Each scorer scored all years in one continuous context into one file (some may have saved it in two steps, 1990-2008 then 2009-2026).')
L.append('Possible write break tested (first year of a second write): '+', '.join(map(str,B)))
L.append(f'Ensemble system mean V: median |year step| {st.median(absall):.2f}, 90th pct {absall[int(.9*len(absall))]:.2f}, max {absall[-1]:.2f}')
L.append('Boundary steps, ensemble and per scorer (system mean V, t minus t-1):')
for y in B:
    L.append(f'  {y-1}->{y}: ensemble {steps[y]:+.2f}; scorers '+' '.join(f'{s} {P[s][y]-P[s][y-1]:+.2f}' for s in SC)+f'; rank of |step| among 36 = {sorted(absall,reverse=True).index(abs(steps[y]))+1}')
L.append('Largest ensemble steps:')
for y,v in sorted(steps.items(),key=lambda kv:-abs(kv[1]))[:12]:
    L.append(f'  {y-1}->{y}: {v:+.2f}')
open(f'{base}/aggregated/seam_check.txt','w').write('\n'.join(L)+'\n')
print('\n'.join(L))
print('decade means:',' '.join(f'{d}:{st.mean(sysv[y] for y in range(d,min(d+10,2027))):.1f}' for d in range(1990,2030,10)))
print('min',min(sysv,key=sysv.get),round(min(sysv.values()),2),'max',max(sysv,key=sysv.get),round(max(sysv.values()),2))
print(' '.join(f'{y}:{sysv[y]:.1f}' for y in range(1990,2027)))
