# Seam check for the DRC 1800-2026 run (the South Africa script, made NA-aware).
# System mean V = mean of the ensemble Node Values present that year. The ensemble Archive node is NA for 1800-1871
# (three of five passes left it NA), so the series also reports a mean without Archive to test the 1872 entry.
import csv, statistics as st, itertools
base='/mnt/project-files/drc_1800_2026'
SC=['dc_b3','dc_f8','dc_j5','dc_m2','dc_t6']; B=[1825,1850,1868,1888,1912,1936,1951,1984,2014]
EXTRA=[1872,1879,1885,1891,1892,1894,1904,1908,1914,1921,1931,1940,1959,1960,1961,1964,1965,1967,1971,1974,1975,1977,1978,1990,1991,1993,1996,1997,1998,2000,2001,2003,2006,2012,2018,2019,2025,2026]
Y=range(1800,2027)
b1=list(csv.DictReader(open(f'{base}/aggregated/drc_1800_2026_block1_ensemble.csv')))
def sysmean(rows,skip=()):
    out={}
    for y in Y:
        v=[float(x['Node Value']) for x in rows if int(x['Year'])==y and x['Node Value']!='NA' and x['Node']not in skip]
        out[y]=st.mean(v)
    return out
sysv=sysmean(b1); sysx=sysmean(b1,skip=('Archive',))
def per(s,skip=()):
    d={}
    for row in csv.DictReader(open(f'{base}/raw/{s}/1800_2026.csv')):
        if row['Node'] in skip: continue
        v=[row[k] for k in ['Coherence','Capacity','Stress','Abstraction']]
        if 'NA' in v: continue
        c,k,t,a=map(int,v); d.setdefault(int(row['Year']),[]).append(c+k-t+0.5*a)
    return {y:st.mean(v) for y,v in d.items()}
P={s:per(s) for s in SC}; PX={s:per(s,('Archive',)) for s in SC}
steps={y:sysv[y]-sysv[y-1] for y in range(1801,2027)}
stepx={y:sysx[y]-sysx[y-1] for y in range(1801,2027)}
absall=sorted((abs(v) for v in steps.values()),reverse=True)
def line(y): return f'  {y-1}->{y}: ensemble {steps[y]:+.2f} (without Archive {stepx[y]:+.2f}); scorers '+' '.join(f'{s} {P[s][y]-P[s][y-1]:+.2f}' for s in SC)+f'; rank of |step| among 226 = {absall.index(abs(steps[y]))+1}'
L=['Seam check, Democratic Republic of the Congo 1800-2026. Each scorer scored all years in one continuous context, writing ten part files.',
   'Part boundaries (first year of a new part file): '+', '.join(map(str,B))+'. No boundary was placed at 2000.',
   'System mean V = mean of the ensemble Node Values present that year (7 nodes in 1800-1871, when ensemble Archive is NA; 8 from 1872).',
   f'Ensemble system mean V: median |year step| {st.median(absall):.2f}, 90th pct {sorted(absall)[int(.9*len(absall))]:.2f}, max {absall[0]:.2f}',
   'Part-boundary steps, ensemble and per scorer (system mean V, t minus t-1; per-scorer means use that scorer\'s non-NA nodes):']
L+= [line(y) for y in B]
L.append('Other years tested (1872 is where ensemble Archive enters; 2000 and 2001 sit inside one part; 1885, 1908 and 1960 are the definition changes; the rest are other breaks):')
L+= [line(y) for y in EXTRA]
L.append('Largest ensemble steps:')
L+= [f'  {y-1}->{y}: {v:+.2f}' for y,v in sorted(steps.items(),key=lambda kv:-abs(kv[1]))[:20]]
open(f'{base}/aggregated/seam_check.txt','w').write('\n'.join(L)+'\n')
print('\n'.join(L))
print('decade means:',' '.join(f'{d}:{st.mean(sysv[y] for y in range(d,min(d+10,2027))):.1f}' for d in range(1800,2030,10)))
print('decade means no Archive:',' '.join(f'{d}:{st.mean(sysx[y] for y in range(d,min(d+10,2027))):.1f}' for d in range(1800,2030,10)))
print('min',sorted(sysv,key=sysv.get)[:8],'max',sorted(sysv,key=sysv.get)[-8:])
print(' '.join(f'{y}:{sysv[y]:.1f}' for y in Y))
for a,b in itertools.combinations(SC,2): print(a,b,round(st.correlation([PX[a][y] for y in Y],[PX[b][y] for y in Y]),3),end='; ')
print()
for s in SC: print(s,'meanV (no Archive)',round(st.mean(PX[s].values()),2))
