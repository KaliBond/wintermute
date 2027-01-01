# Seam check for Cameroon 1800-2025 (the Malawi script, with names, years and the NA note changed).
import csv, statistics as st, itertools
base='/mnt/project-files/cameroon_1800_2025'
SC=['cm_a4','cm_d9','cm_h2','cm_k5','cm_w8']; B=[1830,1854,1877,1906,1929,1951,1968,1979,2012]
EXTRA=[1804,1809,1810,1835,1841,1842,1849,1856,1858,1884,1885,1889,1891,1899,1900,1901,1902,1911,1914,1915,1916,1917,1919,1922,1930,1931,1939,1940,1945,1946,1948,1955,1956,1958,1959,1960,1961,1962,1966,1971,1972,1977,1982,1983,1984,1986,1987,1988,1990,1991,1992,1993,1994,1996,1999,2000,2001,2002,2006,2008,2009,2014,2015,2016,2017,2018,2019,2020,2023,2024,2025]
b1=list(csv.DictReader(open(f'{base}/aggregated/cameroon_1800_2025_block1_ensemble.csv')))
YS=range(1800,2026)
nv={(int(x['Year']),x['Node']):(None if x['Node Value']=='NA' else float(x['Node Value'])) for x in b1}
NODES=['Helm','Shield','Lore','Stewards','Craft','Hands','Archive','Flow']
sysv={y:st.mean(nv[(y,n)] for n in NODES if nv[(y,n)] is not None) for y in YS}
nn={y:sum(nv[(y,n)] is not None for n in NODES) for y in YS}
FULL=[n for n in NODES if all(nv[(y,n)] is not None for y in YS)]
sys6={y:st.mean(nv[(y,n)] for n in FULL) for y in YS}
def per(s):
    d={}
    for row in csv.DictReader(open(f'{base}/raw/{s}/1800_2025.csv')):
        v=[row[k] for k in ['Coherence','Capacity','Stress','Abstraction']]
        if 'NA' in v: continue
        c,k,t,a=map(int,v); d.setdefault(int(row['Year']),[]).append(c+k-t+0.5*a)
    return {y:st.mean(v) for y,v in d.items()}
P={s:per(s) for s in SC}
steps={y:sysv[y]-sysv[y-1] for y in range(1801,2026)}
absall=sorted((abs(v) for v in steps.values()),reverse=True)
def line(y): return f'  {y-1}->{y}: ensemble {steps[y]:+.2f} (same-six-nodes {sys6[y]-sys6[y-1]:+.2f}); scorers '+' '.join(f'{s} {P[s][y]-P[s][y-1]:+.2f}' for s in SC)+f'; rank of |step| among 225 = {absall.index(abs(steps[y]))+1}'
L=['Seam check, Cameroon 1800-2025. Each scorer scored all years in one continuous context, writing ten part files.',
   'Part boundaries (first year of a new part file): '+', '.join(map(str,B))+'. No boundary was placed at 2000.',
   f'System mean V = mean of the non-NA ensemble Node Values for the year ({nn[1800]} nodes in 1800-1808, where Stewards and Archive are NA in the ensemble; {nn[1809]} from 1809). "same-six-nodes" uses only the nodes with values in every year ('+', '.join(FULL)+'), so it is free of that change in composition. Per-scorer means use that scorer\'s non-NA nodes, so a scorer\'s step can also reflect a change in its own node count in 1800-1845.',
   f'Ensemble system mean V: median |year step| {st.median(absall):.2f}, 90th pct {sorted(absall)[int(.9*len(absall))]:.2f}, max {absall[0]:.2f}',
   'Part-boundary steps, ensemble and per scorer (system mean V, t minus t-1):']
L+= [line(y) for y in B]
L.append('Other years tested (1809 is where the ensemble NA ends for Stewards and Archive; 1884 is the first German year, 1916 the Allied occupation and partition, 1922 the mandates, 1946 the trusteeship, 1960 independence, 1961 reunification, 1972 the unitary state; 2000 and 2001 sit inside one part; the rest are other breaks):')
L+= [line(y) for y in EXTRA]
L.append('Largest ensemble steps:')
L+= [f'  {y-1}->{y}: {v:+.2f}' for y,v in sorted(steps.items(),key=lambda kv:-abs(kv[1]))[:15]]
open(f'{base}/aggregated/seam_check.txt','w').write('\n'.join(L)+'\n')
print('\n'.join(L))
print('decade means:',' '.join(f'{d}:{st.mean(sysv[y] for y in range(d,min(d+10,2026))):.1f}' for d in range(1800,2030,10)))
print('min',sorted(sysv,key=sysv.get)[:8],'max',sorted(sysv,key=sysv.get)[-8:])
print(' '.join(f'{y}:{sysv[y]:.1f}' for y in YS))
for a,b in itertools.combinations(SC,2): print(a,b,round(st.correlation([P[a][y] for y in YS],[P[b][y] for y in YS]),3),end='; ')
print()
for s in SC: print(s,'meanV',round(st.mean(P[s].values()),2))
