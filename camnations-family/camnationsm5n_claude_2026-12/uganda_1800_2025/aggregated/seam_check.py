# Seam check for Uganda 1800-2025 (the Malawi script, with names, years and the NA description changed).
import csv, statistics as st, itertools
base='/mnt/project-files/uganda_1800_2025'
SC=['ug_a4','ug_d7','ug_h2','ug_k9','ug_s5']; B=[1830,1854,1878,1898,1924,1944,1965,1984,2009]
EXTRA=[1825,1832,1844,1856,1862,1869,1872,1877,1884,1886,1888,1889,1890,1892,1893,1894,1896,1897,1899,1900,1901,1902,1905,1907,1914,1918,1919,1921,1929,1930,1939,1945,1949,1953,1955,1961,1962,1963,1964,1966,1967,1969,1971,1972,1973,1977,1978,1979,1980,1981,1985,1986,1987,1991,1993,1995,1996,1999,2000,2001,2005,2006,2008,2011,2016,2020,2021,2023,2024,2025]
b1=list(csv.DictReader(open(f'{base}/aggregated/uganda_1800_2025_block1_ensemble.csv')))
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
L=['Seam check, Uganda 1800-2025. Each scorer scored all years in one continuous context, writing ten part files.',
   'Part boundaries (first year of a new part file): '+', '.join(map(str,B))+'. No boundary was placed at 2000.',
   f'System mean V = mean of the non-NA ensemble Node Values for the year ({nn[1800]} nodes in 1800-1824, where Archive and Flow are NA in the ensemble; {nn[1830]} in 1825-1855, where Archive is NA; 8 from 1856). "same-six-nodes" uses only the nodes with values in every year ('+', '.join(FULL)+'), so it is free of that change in composition. Per-scorer means use that scorer\'s non-NA nodes.',
   f'Ensemble system mean V: median |year step| {st.median(absall):.2f}, 90th pct {sorted(absall)[int(.9*len(absall))]:.2f}, max {absall[0]:.2f}',
   'Part-boundary steps, ensemble and per scorer (system mean V, t minus t-1):']
L+= [line(y) for y in B]
L.append('Other years tested (1825 and 1856 are where the ensemble NA ends for Flow and Archive; 1894 is the first protectorate year, 1962 independence, 1967 the republic, 1971 the Amin coup, 1986 the NRM; 2000 and 2001 sit inside one part; the rest are other breaks):')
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
