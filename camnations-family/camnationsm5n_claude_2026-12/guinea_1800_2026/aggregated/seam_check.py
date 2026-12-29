# Seam check for Guinea 1800-2026 (the Kenya script, itself the South Africa script, with names and years changed and NA handled as in the Afghanistan run).
import csv, statistics as st, itertools
base='/mnt/project-files/guinea_1800_2026'
SC=['gn_a4','gn_d9','gn_h3','gn_p7','gn_w2']; B=[1830,1856,1879,1907,1933,1952,1973,1994,2016]
EXTRA=[1818,1849,1852,1864,1870,1882,1888,1891,1892,1895,1896,1898,1904,1912,1914,1918,1940,1943,1946,1947,1953,1957,1958,1959,1960,1970,1977,1984,1985,1986,1990,1993,1996,2000,2001,2007,2008,2009,2010,2014,2015,2020,2021,2022,2024,2025,2026]
b1=list(csv.DictReader(open(f'{base}/aggregated/guinea_1800_2026_block1_ensemble.csv')))
YS=range(1800,2027)
nv={(int(x['Year']),x['Node']):(None if x['Node Value']=='NA' else float(x['Node Value'])) for x in b1}
NODES=['Helm','Shield','Lore','Stewards','Craft','Hands','Archive','Flow']
sysv={y:st.mean(nv[(y,n)] for n in NODES if nv[(y,n)] is not None) for y in YS}
nn={y:sum(nv[(y,n)] is not None for n in NODES) for y in YS}
FULL=[n for n in NODES if all(nv[(y,n)] is not None for y in YS)]
sys5={y:st.mean(nv[(y,n)] for n in FULL) for y in YS}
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
def line(y): return f'  {y-1}->{y}: ensemble {steps[y]:+.2f} (same-five-nodes {sys5[y]-sys5[y-1]:+.2f}); scorers '+' '.join(f'{s} {P[s][y]-P[s][y-1]:+.2f}' for s in SC)+f'; rank of |step| among 226 = {absall.index(abs(steps[y]))+1}'
L=['Seam check, Guinea 1800-2026. Each scorer scored all years in one continuous context, writing ten part files.',
   'Part boundaries (first year of a new part file): '+', '.join(map(str,B))+'. No boundary was placed at 2000.',
   f'System mean V = mean of the non-NA ensemble Node Values for the year ({nn[1800]} nodes in 1800-1817, where Archive is NA in the ensemble; 8 from 1818). "same-five-nodes" uses only the nodes with values in every year ('+', '.join(FULL)+'), so it is free of that change in composition. Per-scorer means use that scorer\'s non-NA nodes.',
   f'Ensemble system mean V: median |year step| {st.median(absall):.2f}, 90th pct {sorted(absall)[int(.9*len(absall))]:.2f}, max {absall[0]:.2f}',
   'Part-boundary steps, ensemble and per scorer (system mean V, t minus t-1):']
L+= [line(y) for y in B]
L.append('Other years tested (1818 is where the ensemble NA ends; 2000 and 2001 inside one part; 1891 and 1958 are changes in what is scored; the rest are other breaks):')
L+= [line(y) for y in EXTRA]
L.append('Largest ensemble steps:')
L+= [f'  {y-1}->{y}: {v:+.2f}' for y,v in sorted(steps.items(),key=lambda kv:-abs(kv[1]))[:15]]
open(f'{base}/aggregated/seam_check.txt','w').write('\n'.join(L)+'\n')
print('\n'.join(L))
print('decade means:',' '.join(f'{d}:{st.mean(sysv[y] for y in range(d,min(d+10,2027))):.1f}' for d in range(1800,2030,10)))
print('min',sorted(sysv,key=sysv.get)[:8],'max',sorted(sysv,key=sysv.get)[-8:])
print(' '.join(f'{y}:{sysv[y]:.1f}' for y in YS))
for a,b in itertools.combinations(SC,2): print(a,b,round(st.correlation([P[a][y] for y in YS],[P[b][y] for y in YS]),3),end='; ')
print()
for s in SC: print(s,'meanV',round(st.mean(P[s].values()),2))
