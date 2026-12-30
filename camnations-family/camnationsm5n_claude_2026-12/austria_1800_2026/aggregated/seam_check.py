import csv, statistics as st, itertools
base='/mnt/project-files/austria_1800_2026'
SC=['a_b2','a_d7','a_h4','a_m9','a_s6']; B=[1828,1853,1880,1904,1926,1960,1985,2012]
EXTRA=[1867,1918,1919,1934,1938,1945,1946,1955,1995,2000,2001]
b1=list(csv.DictReader(open(f'{base}/aggregated/austria_1800_2026_block1_ensemble.csv')))
sysv={y:st.mean(float(x['Node Value']) for x in b1 if int(x['Year'])==y) for y in range(1800,2027)}
def per(s):
    d={}
    for row in csv.DictReader(open(f'{base}/raw/{s}/1800_2026.csv')):
        v=[row[k] for k in ['Coherence','Capacity','Stress','Abstraction']]
        if 'NA' in v: continue
        c,k,t,a=map(int,v); d.setdefault(int(row['Year']),[]).append(c+k-t+0.5*a)
    return {y:st.mean(v) for y,v in d.items()}
P={s:per(s) for s in SC}
steps={y:sysv[y]-sysv[y-1] for y in range(1801,2027)}
absall=sorted((abs(v) for v in steps.values()),reverse=True)
def line(y): return f'  {y-1}->{y}: ensemble {steps[y]:+.2f}; scorers '+' '.join(f'{s} {P[s][y]-P[s][y-1]:+.2f}' for s in SC)+f'; rank of |step| among 226 = {absall.index(abs(steps[y]))+1}'
L=['Seam check, Austria 1800-2026. Each scorer scored all years in one continuous context, writing nine part files.',
   'Part boundaries (first year of a new part file): '+', '.join(map(str,B))+'. No boundary was placed at 2000.',
   f'Ensemble system mean V: median |year step| {st.median(absall):.2f}, 90th pct {sorted(absall)[int(.9*len(absall))]:.2f}, max {absall[0]:.2f}',
   'Part-boundary steps, ensemble and per scorer (system mean V, t minus t-1):']
L+= [line(y) for y in B]
L.append('Other years tested (2000 and 2001 inside one part; 1918, 1919, 1938, 1945 and 1955 are changes in what is scored; 1867, 1934, 1946 and 1995 are other breaks):')
L+= [line(y) for y in EXTRA]
L.append('Largest ensemble steps:')
L+= [f'  {y-1}->{y}: {v:+.2f}' for y,v in sorted(steps.items(),key=lambda kv:-abs(kv[1]))[:15]]
open(f'{base}/aggregated/seam_check.txt','w').write('\n'.join(L)+'\n')
print('\n'.join(L))
print('decade means:',' '.join(f'{d}:{st.mean(sysv[y] for y in range(d,min(d+10,2027))):.1f}' for d in range(1800,2030,10)))
print('min',sorted(sysv,key=sysv.get)[:6],'max',sorted(sysv,key=sysv.get)[-6:])
print(' '.join(f'{y}:{sysv[y]:.1f}' for y in range(1800,2027)))
ys=range(1800,2027)
for a,b in itertools.combinations(SC,2): print(a,b,round(st.correlation([P[a][y] for y in ys],[P[b][y] for y in ys]),3),end='; ')
print()
for s in SC: print(s,'meanV',round(st.mean(P[s].values()),2))
