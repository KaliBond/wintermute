import csv, statistics as st, itertools
base='/mnt/project-files/cambodia_1800_2026'
SC=['cb_a3','cb_e7','cb_j5','cb_q2','cb_v8']; B=[1823,1856,1879,1894,1921,1934,1962,1983,2010]
EXTRA=[1803,1806,1807,1811,1812,1813,1833,1834,1835,1836,1840,1841,1845,1847,1848,1860,1861,1863,1864,1884,1885,1886,1887,1897,1904,1907,1916,1927,1930,1941,1945,1946,1949,1953,1954,1955,1965,1967,1969,1970,1971,1973,1975,1976,1977,1978,1979,1980,1989,1991,1992,1993,1994,1997,1998,1999,2000,2001,2008,2013,2014,2017,2018,2020,2023,2024,2025,2026]
b1=list(csv.DictReader(open(f'{base}/aggregated/cambodia_1800_2026_block1_ensemble.csv')))
sysv={y:st.mean(float(x['Node Value']) for x in b1 if int(x['Year'])==y and x['Node Value']!='NA') for y in range(1800,2027)}
FIVE=['Helm','Shield','Lore','Hands','Flow']
sys5={y:st.mean(float(x['Node Value']) for x in b1 if int(x['Year'])==y and x['Node'] in FIVE) for y in range(1800,2027)}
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
L=['Seam check, Cambodia 1800-2026. Each scorer scored all years in one continuous context, writing ten part files.',
   'Part boundaries (first year of a new part file): '+', '.join(map(str,B))+'. No boundary was placed at 2000.',
   f'Ensemble system mean V: median |year step| {st.median(absall):.2f}, 90th pct {sorted(absall)[int(.9*len(absall))]:.2f}, max {absall[0]:.2f}',
   'Part-boundary steps, ensemble and per scorer (system mean V, t minus t-1):']
L+= [line(y) for y in B]
L.append('Other years tested (2000 and 2001 inside one part; 1863, 1953, 1970, 1975, 1979, 1989 and 1993 are changes of regime in what is scored; the rest are other breaks):')
L+= [line(y) for y in EXTRA]
L.append('System mean V uses the nodes that are not NA. Ensemble NA: Stewards 1800-1805, Craft 1800-1806 and 1836-1840, Archive 1800-1802, so steps at 1803, 1806, 1807, 1836 and 1841 partly reflect nodes entering or leaving the mean.')
L.append('Same steps on the five nodes never NA (Helm Shield Lore Hands Flow): '+', '.join(f'{y} {sys5[y]-sys5[y-1]:+.2f}' for y in [1803,1806,1807,1836,1841]+B+[2000]))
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
