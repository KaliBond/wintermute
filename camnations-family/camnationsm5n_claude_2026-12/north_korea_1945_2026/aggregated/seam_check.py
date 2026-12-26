import csv, statistics as st, itertools
base='/mnt/project-files/north_korea_1945_2026'
SC=['k_b4','k_e7','k_h2','k_n9','k_s3']; B=[1957,1975,1987,2004,2015]
EXTRA=[1946,1948,1950,1951,1953,1954,1956,1958,1961,1967,1972,1980,1991,1992,1994,1995,1997,1998,2000,2001,2002,2006,2009,2011,2012,2013,2017,2018,2020,2024,2026]
b1=list(csv.DictReader(open(f'{base}/aggregated/north_korea_1945_2026_block1_ensemble.csv')))
sysv={y:st.mean(float(x['Node Value']) for x in b1 if int(x['Year'])==y) for y in range(1945,2027)}
def per(s):
    d={}
    for row in csv.DictReader(open(f'{base}/raw/{s}/1945_2026.csv')):
        v=[row[k] for k in ['Coherence','Capacity','Stress','Abstraction']]
        if 'NA' in v: continue
        c,k,t,a=map(int,v); d.setdefault(int(row['Year']),[]).append(c+k-t+0.5*a)
    return {y:st.mean(v) for y,v in d.items()}
P={s:per(s) for s in SC}
steps={y:sysv[y]-sysv[y-1] for y in range(1946,2027)}
absall=sorted((abs(v) for v in steps.values()),reverse=True)
def line(y): return f'  {y-1}->{y}: ensemble {steps[y]:+.2f}; scorers '+' '.join(f'{s} {P[s][y]-P[s][y-1]:+.2f}' for s in SC)+f'; rank of |step| among 81 = {absall.index(abs(steps[y]))+1}'
L=['Seam check, North Korea 1945-2026. Each scorer scored all years in one continuous context, writing six part files.',
   'Part boundaries (first year of a new part file): '+', '.join(map(str,B))+'. No boundary was placed at 2000.',
   f'Ensemble system mean V: median |year step| {st.median(absall):.2f}, 90th pct {sorted(absall)[int(.9*len(absall))]:.2f}, max {absall[0]:.2f}',
   'Part-boundary steps, ensemble and per scorer (system mean V, t minus t-1):']
L+= [line(y) for y in B]
L.append('Other years tested (2000 and 2001 inside one part; 1948 is the founding of the DPRK; the rest are other breaks):')
L+= [line(y) for y in EXTRA]
L.append('Largest ensemble steps:')
L+= [f'  {y-1}->{y}: {v:+.2f}' for y,v in sorted(steps.items(),key=lambda kv:-abs(kv[1]))[:15]]
open(f'{base}/aggregated/seam_check.txt','w').write('\n'.join(L)+'\n')
print('\n'.join(L))
print('decade means:',' '.join(f'{d}:{st.mean(sysv[y] for y in range(d,min(d+5,2027))):.1f}' for d in range(1945,2030,5)))
print('min',sorted(sysv,key=sysv.get)[:6],'max',sorted(sysv,key=sysv.get)[-6:])
print(' '.join(f'{y}:{sysv[y]:.1f}' for y in range(1945,2027)))
ys=range(1945,2027)
for a,b in itertools.combinations(SC,2): print(a,b,round(st.correlation([P[a][y] for y in ys],[P[b][y] for y in ys]),3),end='; ')
print()
for s in SC: print(s,'meanV',round(st.mean(P[s].values()),2))
