# Seam check for Zimbabwe 1800-2025 (the South Africa script, with names and years changed and NA handled as in the Afghanistan run).
import csv, statistics as st, itertools
base='/mnt/project-files/zimbabwe_1800_2025'
SC=['zw_b4','zw_e7','zw_k2','zw_p9','zw_t3']; B=[1826,1852,1879,1905,1929,1947,1969,1990,2013]
EXTRA=[1815,1830,1834,1835,1838,1839,1840,1868,1870,1888,1890,1891,1893,1894,1896,1897,1898,1899,1923,1930,1931,1939,1946,1948,1953,1954,1959,1963,1964,1965,1966,1972,1973,1976,1978,1979,1980,1983,1987,1988,1992,1997,1998,1999,2000,2001,2002,2005,2007,2008,2009,2010,2017,2018,2019,2020,2023,2024,2025]
b1=list(csv.DictReader(open(f'{base}/aggregated/zimbabwe_1800_2025_block1_ensemble.csv')))
YS=range(1800,2026)
nv={(int(x['Year']),x['Node']):(None if x['Node Value']=='NA' else float(x['Node Value'])) for x in b1}
NODES=['Helm','Shield','Lore','Stewards','Craft','Hands','Archive','Flow']
sysv={y:st.mean(nv[(y,n)] for n in NODES if nv[(y,n)] is not None) for y in YS}
nn={y:sum(nv[(y,n)] is not None for n in NODES) for y in YS}
FULL=[n for n in NODES if all(nv[(y,n)] is not None for y in YS)]
sys5={y:st.mean(nv[(y,n)] for n in FULL) for y in YS}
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
def line(y): return f'  {y-1}->{y}: ensemble {steps[y]:+.2f} (same-six-nodes {sys5[y]-sys5[y-1]:+.2f}); scorers '+' '.join(f'{s} {P[s][y]-P[s][y-1]:+.2f}' for s in SC)+f'; rank of |step| among 225 = {absall.index(abs(steps[y]))+1}'
L=['Seam check, Zimbabwe 1800-2025. Each scorer scored all years in one continuous context, writing ten part files.',
   'Part boundaries (first year of a new part file): '+', '.join(map(str,B))+'. No boundary was placed at 2000.',
   f'System mean V = mean of the non-NA ensemble Node Values for the year ({nn[1800]} nodes in 1800-1814, where Stewards and Archive are NA in the ensemble; 7 in 1815-1829, Archive still NA; 8 from 1830). "same-six-nodes" uses only the nodes with values in every year ('+', '.join(FULL)+'), so it is free of that change in composition. Per-scorer means use that scorer\'s non-NA nodes.',
   f'Ensemble system mean V: median |year step| {st.median(absall):.2f}, 90th pct {sorted(absall)[int(.9*len(absall))]:.2f}, max {absall[0]:.2f}',
   'Part-boundary steps, ensemble and per scorer (system mean V, t minus t-1):']
L+= [line(y) for y in B]
L.append('Other years tested (1815 and 1830 are where the ensemble NA ends for Stewards and Archive, so the all-node mean changes composition there; 2000 and 2001 sit inside one part; 1838-40 Ndebele arrival, 1890 occupation, 1893 war, 1896-97 risings, 1923 self-government, 1953 and 1963-64 Federation, 1965 UDI, 1972 war escalation, 1979-80 settlement and independence, 1983-87 Gukurahundi, 2000 land reform, 2008-09 collapse and GNU, 2017 coup; the rest are other breaks):')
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
