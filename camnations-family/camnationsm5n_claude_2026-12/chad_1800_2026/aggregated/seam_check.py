import csv, statistics as st, itertools
base='/mnt/project-files/chad_1800_2026'
SC=['td_a3','td_e8','td_j1','td_m6','td_w4']; B=[1830,1862,1883,1904,1927,1950,1972,1985,2012]
EXTRA=[1804,1808,1813,1820,1835,1838,1846,1858,1871,1874,1893,1897,1900,1901,1909,1911,1913,1917,1920,1929,1940,1946,1958,1960,1963,1965,1966,1968,1975,1979,1980,1982,1983,1987,1990,1994,1996,2000,2001,2003,2005,2006,2008,2010,2013,2015,2020,2021,2022,2024,2026]
b1=list(csv.DictReader(open(f'{base}/aggregated/chad_1800_2026_block1_ensemble.csv')))
# system mean over the nodes that have a value (Archive is NA in ten years of the 1820s-1830s)
sysv={y:st.mean(float(x['Node Value']) for x in b1 if int(x['Year'])==y and x['Node Value']!='NA') for y in range(1800,2027)}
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
L=['Seam check, Chad 1800-2026. Each scorer scored all years in one continuous context, writing ten part files.',
   'Part boundaries (first year of a new part file): '+', '.join(map(str,B))+'. No boundary was placed at 2000.',
   f'Ensemble system mean V: median |year step| {st.median(absall):.2f}, 90th pct {sorted(absall)[int(.9*len(absall))]:.2f}, max {absall[0]:.2f}',
   'Part-boundary steps, ensemble and per scorer (system mean V, t minus t-1):']
L+= [line(y) for y in B]
L.append('Other years tested (2000 and 2001 inside one part; 1893, 1900-1901 and 1960 are changes in the operative layer; the rest are other breaks):')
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
