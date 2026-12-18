import csv, statistics as st
base='/mnt/project-files/scoring/aboriginal_tsi_1800_2020'
SC=['a_c7','a_f2','a_j9','a_n4','a_t5']; B=[1865,1945]; Y=list(range(1800,2021,5))
NODES=['Helm','Shield','Lore','Stewards','Craft','Hands','Archive','Flow']
b1=list(csv.DictReader(open(f'{base}/aggregated/aboriginal_tsi_1800_2020_block1_ensemble.csv')))
sysv={y:st.mean(float(x['Node Value']) for x in b1 if int(x['Year'])==y) for y in Y}
def per(s):
    d={}
    for row in csv.DictReader(open(f'{base}/raw/{s}/1800_2020.csv')):
        v=[row[k] for k in ['Coherence','Capacity','Stress','Abstraction']]
        if 'NA' in v: continue
        c,k,t,a=map(int,v); d.setdefault(int(row['Year']),[]).append(c+k-t+0.5*a)
    return {y:st.mean(v) for y,v in d.items()}
P={s:per(s) for s in SC}
steps={y:sysv[y]-sysv[y-5] for y in Y[1:]}
absall=sorted(abs(v) for v in steps.values()); n=len(absall)
L=['Seam check, Aboriginal and Torres Strait Islander peoples of Australia, 1800-2020 at five-year points. Each scorer scored all 45 points in one continuous context, writing three part files.',
   'Part boundaries (first point of a new part file): '+', '.join(map(str,B)),
   f'Ensemble system mean V: median |five-year step| {st.median(absall):.2f}, 90th pct {absall[int(.9*n)]:.2f}, max {absall[-1]:.2f}',
   'Boundary steps, ensemble and per scorer (system mean V, t minus t-5):']
for y in B:
    L.append(f'  {y-5}->{y}: ensemble {steps[y]:+.2f}; scorers '+' '.join(f'{s} {P[s][y]-P[s][y-5]:+.2f}' for s in SC)+f'; rank of |step| among {n} = {sorted(absall,reverse=True).index(abs(steps[y]))+1}')
L.append('Largest ensemble steps:')
for y,v in sorted(steps.items(),key=lambda kv:-abs(kv[1]))[:12]: L.append(f'  {y-5}->{y}: {v:+.2f}')
open(f'{base}/aggregated/seam_check.txt','w').write('\n'.join(L)+'\n')
print('\n'.join(L))
print('SYS', ' '.join(f'{y}:{sysv[y]:.2f}' for y in Y))
