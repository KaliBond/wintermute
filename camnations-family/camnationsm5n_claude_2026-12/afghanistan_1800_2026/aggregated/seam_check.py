import csv, statistics as st
base='/mnt/project-files/scoring/afghanistan_1800_2026'
SC=['a_c3','a_h7','a_m1','a_r5','a_w9']; B=[1825,1850,1875,1900,1925,1950,1975,2000]
b1=list(csv.DictReader(open(f'{base}/aggregated/afghanistan_1800_2026_block1_ensemble.csv')))
sysv={}
for y in range(1800,2027):
    sysv[y]=st.mean(float(x['Node Value']) for x in b1 if int(x['Year'])==y and x['Node Value']!='NA')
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
N=len(absall)
L=[]
L.append('Seam check, Afghanistan 1800-2026. Each scorer scored all years in one continuous context, writing nine part files.')
L.append('System mean V = mean of the non-NA ensemble Node Values for the year (6 nodes in 1820-1825, 7 in 1819; Craft and/or Archive NA there).')
L.append('Part boundaries (first year of a new part file): '+', '.join(map(str,B)))
L.append(f'Ensemble system mean V: median |year step| {st.median(absall):.2f}, 90th pct {absall[int(.9*N)]:.2f}, max {absall[-1]:.2f}')
L.append(f'Boundary steps, ensemble and per scorer (system mean V, t minus t-1; per-scorer means use that scorer\'s non-NA nodes):')
for y in B:
    L.append(f'  {y-1}->{y}: ensemble {steps[y]:+.2f}; scorers '+' '.join(f'{s} {P[s][y]-P[s][y-1]:+.2f}' for s in SC)+f'; rank of |step| among {N} = {sorted(absall,reverse=True).index(abs(steps[y]))+1}')
L.append('Largest ensemble steps:')
for y,v in sorted(steps.items(),key=lambda kv:-abs(kv[1]))[:15]:
    L.append(f'  {y-1}->{y}: {v:+.2f}')
open(f'{base}/aggregated/seam_check.txt','w').write('\n'.join(L)+'\n')
print('\n'.join(L))
