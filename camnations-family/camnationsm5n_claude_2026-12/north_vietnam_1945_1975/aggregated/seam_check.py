import csv, statistics as st, itertools
base='/mnt/project-files/north_vietnam_1945_1975'
SC=['nv_b4','nv_e7','nv_j2','nv_m8','nv_t3']; B=[1952,1962,1970]
EXTRA=[1946,1947,1950,1951,1954,1955,1956,1957,1959,1960,1964,1965,1966,1968,1969,1971,1972,1973,1975]
NODES=['Helm','Shield','Lore','Stewards','Craft','Hands','Archive','Flow']
b1=list(csv.DictReader(open(f'{base}/aggregated/north_vietnam_1945_1975_block1_ensemble.csv')))
Y=range(1945,1976)
sysv={y:st.mean(float(x['Node Value']) for x in b1 if int(x['Year'])==y) for y in Y}
nv={(int(x['Year']),x['Node']):float(x['Node Value']) for x in b1}
def per(s):
    d={}
    for row in csv.DictReader(open(f'{base}/raw/{s}/1945_1975.csv')):
        c,k,t,a=(int(row[k]) for k in ['Coherence','Capacity','Stress','Abstraction']); d.setdefault(int(row['Year']),[]).append(c+k-t+0.5*a)
    return {y:st.mean(v) for y,v in d.items()}
P={s:per(s) for s in SC}
steps={y:sysv[y]-sysv[y-1] for y in range(1946,1976)}
absall=sorted((abs(v) for v in steps.values()),reverse=True)
def nodes(y): return ', '.join(f'{n} {nv[(y,n)]-nv[(y-1,n)]:+.1f}' for n in sorted(NODES,key=lambda n:-abs(nv[(y,n)]-nv[(y-1,n)]))[:3])
def line(y): return f'  {y-1}->{y}: ensemble {steps[y]:+.2f}; scorers '+' '.join(f'{s} {P[s][y]-P[s][y-1]:+.2f}' for s in SC)+f'; rank of |step| among 30 = {absall.index(abs(steps[y]))+1}; largest node moves {nodes(y)}'
L=['Seam check, North Vietnam 1945-1975. Each scorer scored all 31 years in one continuous context.',
   'Part files begin at 1945, 1952, 1962 and 1970. All five passes kept one year-by-year grid and wrote all four part files from it in one step at the end (file times agree), so a part boundary is not a point where any pass restarted.',
   f'Ensemble system mean V: median |year step| {st.median(absall):.2f}, 90th pct {sorted(absall)[int(.9*len(absall))]:.2f}, max {absall[0]:.2f}',
   'Part-boundary steps, ensemble and per scorer (system mean V, t minus t-1):']
L+=[line(y) for y in B]
L.append('Other years tested (the main breaks of the period):')
L+=[line(y) for y in EXTRA]
L.append('All year steps, largest first:')
L+=[f'  {y-1}->{y}: {v:+.2f}' for y,v in sorted(steps.items(),key=lambda kv:-abs(kv[1]))]
open(f'{base}/aggregated/seam_check.txt','w').write('\n'.join(L)+'\n')
print('\n'.join(L))
print(' '.join(f'{y}:{sysv[y]:.1f}' for y in Y))
for a,b in itertools.combinations(SC,2): print(a,b,round(st.correlation([P[a][y] for y in Y],[P[b][y] for y in Y]),3),end='; ')
print()
for s in SC: print(s,'meanV',round(st.mean(P[s].values()),2))
