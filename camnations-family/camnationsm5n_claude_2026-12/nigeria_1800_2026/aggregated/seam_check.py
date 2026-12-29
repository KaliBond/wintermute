# Seam check for Nigeria 1800-2026 (the Australia script, adapted). The ensemble has NA for Archive 1800-1803,
# so each year step is computed on the nodes present in both years (7 nodes for steps touching 1800-1804).
import csv, statistics as st, itertools
base='/mnt/project-files/nigeria_1800_2026'
SC=['ng_b3','ng_f8','ng_j2','ng_m6','ng_t4']; B=[1812,1844,1872,1890,1921,1935,1956,1988,2006]
EXTRA=[1804,1808,1817,1824,1836,1851,1861,1886,1897,1900,1903,1914,1929,1930,1939,1945,1960,1966,1967,1968,1970,1971,1975,1979,1983,1984,1993,1999,2000,2001,2009,2014,2015,2016,2020,2023,2026]
b1=list(csv.DictReader(open(f'{base}/aggregated/nigeria_1800_2026_block1_ensemble.csv')))
E={}
for x in b1:
    if x['Node Value']!='NA': E.setdefault(int(x['Year']),{})[x['Node']]=float(x['Node Value'])
def per(s):
    d={}
    for row in csv.DictReader(open(f'{base}/raw/{s}/1800_2026.csv')):
        v=[row[k] for k in ['Coherence','Capacity','Stress','Abstraction']]
        if 'NA' in v: continue
        c,k,t,a=map(int,v); d.setdefault(int(row['Year']),{})[row['Node']]=c+k-t+0.5*a
    return d
P={s:per(s) for s in SC}
def step(d,y):
    com=set(d[y])&set(d[y-1]); return st.mean(d[y][n] for n in com)-st.mean(d[y-1][n] for n in com)
sysv={y:st.mean(E[y].values()) for y in range(1800,2027)}
steps={y:step(E,y) for y in range(1801,2027)}
absall=sorted((abs(v) for v in steps.values()),reverse=True)
def line(y): return f'  {y-1}->{y}: ensemble {steps[y]:+.2f}; scorers '+' '.join(f'{s} {step(P[s],y):+.2f}' for s in SC)+f'; rank of |step| among 226 = {absall.index(abs(steps[y]))+1}'
L=['Seam check, Nigeria 1800-2026. Each scorer scored all years in one continuous context, writing ten part files.',
   'Part boundaries (first year of a new part file): '+', '.join(map(str,B))+'. No boundary was placed at 2000.',
   'Steps are system mean Node Value, t minus t-1, over the nodes present in both years (Archive is NA in the ensemble for 1800-1803).',
   f'Ensemble: median |year step| {st.median(absall):.2f}, 90th pct {sorted(absall)[int(.9*len(absall))]:.2f}, max {absall[0]:.2f}',
   'Part-boundary steps, ensemble and per scorer:']
L+= [line(y) for y in B]
L.append('Other years tested (2000 and 2001 inside one part; 1900 protectorates, 1914 amalgamation, 1960 independence, 1967-1970 civil war; the rest are other breaks):')
L+= [line(y) for y in EXTRA]
L.append('Largest ensemble steps:')
L+= [f'  {y-1}->{y}: {v:+.2f}' for y,v in sorted(steps.items(),key=lambda kv:-abs(kv[1]))[:15]]
open(f'{base}/aggregated/seam_check.txt','w').write('\n'.join(L)+'\n')
print('\n'.join(L))
print('decade means:',' '.join(f'{d}:{st.mean(sysv[y] for y in range(d,min(d+10,2027))):.1f}' for d in range(1800,2030,10)))
print('min',[(y,round(sysv[y],1)) for y in sorted(sysv,key=sysv.get)[:8]],'max',[(y,round(sysv[y],1)) for y in sorted(sysv,key=sysv.get)[-8:]])
print(' '.join(f'{y}:{sysv[y]:.1f}' for y in range(1800,2027)))
ys=range(1805,2027)
sv={s:{y:st.mean(P[s][y].values()) for y in range(1800,2027)} for s in SC}
for a,b in itertools.combinations(SC,2): print(a,b,round(st.correlation([sv[a][y] for y in ys],[sv[b][y] for y in ys]),3),end='; ')
print()
for s in SC: print(s,'meanV',round(st.mean(sv[s].values()),2))
print('mean over run',round(st.mean(sysv.values()),2))
