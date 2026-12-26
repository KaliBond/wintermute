# Break check for South Vietnam 1954-1975. Each pass wrote one file in one context, so there are no file joins;
# this tests the year steps at the regime changes and war turning points, ensemble and per pass.
import csv, statistics as st, itertools
base='/mnt/project-files/south_vietnam_1954_1975'
SC=['sv_a3','sv_d7','sv_h2','sv_m8','sv_r5']; Y=range(1954,1976)
TEST=[1955,1956,1960,1961,1963,1964,1965,1967,1968,1969,1971,1972,1973,1974,1975]
b1=list(csv.DictReader(open(f'{base}/aggregated/south_vietnam_1954_1975_block1_ensemble.csv')))
sysv={y:st.mean(float(x['Node Value']) for x in b1 if int(x['Year'])==y) for y in Y}
def per(s):
    d={}
    for row in csv.DictReader(open(f'{base}/raw/{s}/1954_1975.csv')):
        c,k,t,a=(int(row[x]) for x in ['Coherence','Capacity','Stress','Abstraction']); d.setdefault(int(row['Year']),[]).append(c+k-t+0.5*a)
    return {y:st.mean(v) for y,v in d.items()}
P={s:per(s) for s in SC}
steps={y:sysv[y]-sysv[y-1] for y in Y if y>1954}
absall=sorted((abs(v) for v in steps.values()),reverse=True)
def line(y): return f'  {y-1}->{y}: ensemble {steps[y]:+.2f}; passes '+' '.join(f'{s} {P[s][y]-P[s][y-1]:+.2f}' for s in SC)+f'; rank of |step| among {len(steps)} = {absall.index(abs(steps[y]))+1}'
L=['Break check, South Vietnam 1954-1975. Each pass scored all 22 years in one continuous context and wrote one file, so there are no file joins and no batch seams.',
   f'Ensemble system mean V: median |year step| {st.median(absall):.2f}, max {absall[0]:.2f}',
   'Year steps at the transitions (system mean V, t minus t-1):']
L+=[line(y) for y in TEST]
L.append('System mean V by year: '+' '.join(f'{y}:{sysv[y]:.2f}' for y in Y))
L.append('Per pass system mean V by year:')
L+=[f'  {s}: '+' '.join(f'{P[s][y]:.2f}' for y in Y) for s in SC]
L.append('Pass correlations (system mean V): '+'; '.join(f'{a}-{b} {st.correlation([P[a][y] for y in Y],[P[b][y] for y in Y]):.3f}' for a,b in itertools.combinations(SC,2)))
open(f'{base}/aggregated/seam_check.txt','w').write('\n'.join(L)+'\n')
print('\n'.join(L))
