# Seam check for Tanzania 1800-2025 (the Malawi 1800-2025 script, with names, years and the NA composition changed).
import csv, statistics as st, itertools
base='/mnt/project-files/tanzania_1800_2025'
SC=['tz_d4','tz_h9','tz_k2','tz_q5','tz_w1']; B=[1837,1859,1882,1902,1927,1951,1971,1989,2012]
EXTRA=[1812,1825,1828,1832,1840,1856,1861,1862,1870,1873,1884,1885,1888,1889,1890,1891,1896,1898,1905,1906,1907,1914,1916,1917,1918,1919,1920,1925,1929,1930,1939,1945,1947,1954,1961,1963,1964,1965,1967,1972,1974,1975,1977,1978,1979,1985,1986,1992,1995,1998,1999,2000,2001,2005,2010,2015,2016,2020,2021,2024,2025]
b1=list(csv.DictReader(open(f'{base}/aggregated/tanzania_1800_2025_block1_ensemble.csv')))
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
def line(y): return f'  {y-1}->{y}: ensemble {steps[y]:+.2f} (same-five-nodes {sys5[y]-sys5[y-1]:+.2f}); scorers '+' '.join(f'{s} {P[s][y]-P[s][y-1]:+.2f}' for s in SC)+f'; rank of |step| among 225 = {absall.index(abs(steps[y]))+1}'
L=['Seam check, Tanzania 1800-2025. Each scorer scored all years in one continuous context, writing ten part files.',
   'Part boundaries (first year of a new part file): '+', '.join(map(str,B))+'. No boundary was placed at 2000.',
   f'System mean V = mean of the non-NA ensemble Node Values for the year ({nn[1800]} nodes in 1800-1811, where Stewards, Craft and Archive are NA in the ensemble; {nn[1812]} in 1812-1824, where Craft and Archive are NA; {nn[1825]} in 1825-1827, where Archive is NA; 8 from 1828). "same-five-nodes" uses only the nodes with values in every year ('+', '.join(FULL)+'), so it is free of that change in composition. Per-scorer means use that scorer\'s non-NA nodes.',
   f'Ensemble system mean V: median |year step| {st.median(absall):.2f}, 90th pct {sorted(absall)[int(.9*len(absall))]:.2f}, max {absall[0]:.2f}',
   'Part-boundary steps, ensemble and per scorer (system mean V, t minus t-1):']
L+= [line(y) for y in B]
L.append('Other years tested (1812, 1825 and 1828 are where the ensemble NA ends for Stewards, Craft and Archive; 1885 is the German company charter, 1891 direct German rule on the mainland, 1890 the Zanzibar protectorate, 1916-1920 the wartime change of ruler, 1961 Tanganyika independence, 1963 Zanzibar independence, 1964 the revolution and union, 1992 multiparty politics; 2000 and 2001 sit inside one part; the rest are other breaks):')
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
