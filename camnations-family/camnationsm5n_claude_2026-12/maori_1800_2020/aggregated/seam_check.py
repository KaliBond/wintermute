import csv, statistics as st, itertools, math
base='/mnt/project-files/scoring/maori_1800_2020'
SC=['r_c4','r_f9','r_j2','r_p6','r_w3']; B=[1875,1950]
N=['Helm','Shield','Lore','Stewards','Craft','Hands','Archive','Flow']
Y=list(range(1800,2021,5))
b1=list(csv.DictReader(open(f'{base}/aggregated/maori_1800_2020_block1_ensemble.csv')))
b2=list(csv.DictReader(open(f'{base}/aggregated/maori_1800_2020_block2_envelope.csv')))
nv={(int(x['Year']),x['Node']):(None if x['Node Value']=='NA' else float(x['Node Value'])) for x in b1}
sysv={y:st.mean(v for (yy,n),v in nv.items() if yy==y and v is not None) for y in Y}
sysv_ex={y:st.mean(nv[(y,n)] for n in N if n!='Archive') for y in Y}
def per(s):
    d={}
    for row in csv.DictReader(open(f'{base}/raw/{s}/1800_2020.csv')):
        v=[row[k] for k in ['Coherence','Capacity','Stress','Abstraction']]
        if 'NA' in v: continue
        c,k,t,a=map(int,v); d.setdefault(int(row['Year']),{})[row['Node']]=c+k-t+0.5*a
    return d
P={s:per(s) for s in SC}
Ps={s:{y:st.mean(P[s][y].values()) for y in Y} for s in SC}
steps={y:sysv[y]-sysv[y-5] for y in Y[1:]}
absall=sorted((abs(v) for v in steps.values()),reverse=True)
L=['Seam check, Maori of Aotearoa New Zealand 1800-2020 (five-yearly). Each scorer scored all 45 points in one continuous context, writing three part files.',
   'Part boundaries (first year of a new part file): 1875, 1950',
   f'Ensemble system mean V (mean of available node values): median |5-yr step| {st.median(absall):.2f}, max {absall[0]:.2f}',
   'Boundary steps, ensemble and per scorer (system mean V, t minus t-5):']
for y in B:
    L.append(f'  {y-5}->{y}: ensemble {steps[y]:+.2f}; scorers '+' '.join(f'{s} {Ps[s][y]-Ps[s][y-5]:+.2f}' for s in SC)+f'; rank of |step| among 44 = {absall.index(abs(steps[y]))+1}')
L.append('Largest ensemble steps:')
for y,v in sorted(steps.items(),key=lambda kv:-abs(kv[1]))[:12]:
    drivers=sorted(((nv[(y,n)]-nv[(y-5,n)],n) for n in N if nv[(y,n)] is not None and nv[(y-5,n)] is not None),key=lambda t:abs(t[0]),reverse=True)[:4]
    L.append(f'  {y-5}->{y}: {v:+.2f}  ('+', '.join(f'{n} {d:+.1f}' for d,n in drivers)+')')
L.append('Note: system mean for 1800, 1805 and 1810 averages seven nodes (Archive NA).')
open(f'{base}/aggregated/seam_check.txt','w').write('\n'.join(L)+'\n')
print('\n'.join(L))
print('SYS', ' '.join(f'{y}:{sysv[y]:.1f}' for y in Y))
print('SYS ex-Archive', ' '.join(f'{y}:{sysv_ex[y]:.1f}' for y in Y))
print('min',sorted(sysv.items(),key=lambda kv:kv[1])[:5]); print('max',sorted(sysv.items(),key=lambda kv:-kv[1])[:5])
# spread
vr=[(int(x['Year']),x['Node'],float(x['V_range'])) for x in b2 if x['V_range']!='NA']
print('mean V_range',round(st.mean(v for _,_,v in vr),2))
for a,b in [(1800,1835),(1840,1870),(1875,1900),(1905,1945),(1950,1980),(1985,2020)]:
    print(f' period {a}-{b}',round(st.mean(v for y,_,v in vr if a<=y<=b),2))
for n in N: print(' node',n,round(st.mean(v for y,nn,v in vr if nn==n),2), 'meanNV',round(st.mean(nv[(y,n)] for y in Y if nv[(y,n)] is not None),1))
print('widest',sorted(vr,key=lambda t:-t[2])[:12])
print('NA cells in block1 rows:',[(x['Year'],x['Node']) for x in b1 if 'NA' in x.values()])
print('NA_rate>0 rows:',[(x['Year'],x['Node'],x['NA_rate'],x['n_eff']) for x in b2 if float(x['NA_rate'])>0])
tot_na=sum(round(float(x['NA_rate'])*20) for x in b2); print('NA cells total',tot_na,'of',360*20, round(tot_na/7200*100,2),'%')
# pass correlations
def corr(a,b):
    ma,mb=st.mean(a),st.mean(b); return sum((x-ma)*(y-mb) for x,y in zip(a,b))/math.sqrt(sum((x-ma)**2 for x in a)*sum((y-mb)**2 for y in b))
cs=[corr([Ps[a][y] for y in Y],[Ps[b][y] for y in Y]) for a,b in itertools.combinations(SC,2)]
print('pass corr',round(min(cs),3),round(max(cs),3))
for s in SC: print(' pass mean V',s,round(st.mean(Ps[s].values()),2), 'node means', {n:round(st.mean(P[s][y][n] for y in Y if n in P[s][y]),1) for n in N})
# repeat rate
for s in SC:
    rows={(int(r['Year']),r['Node']):tuple(r[k] for k in ['Coherence','Capacity','Stress','Abstraction']) for r in csv.DictReader(open(f'{base}/raw/{s}/1800_2020.csv'))}
    rep=sum(rows[(y,n)]==rows[(y-5,n)] for y in Y[1:] for n in N); print(' repeat',s,round(rep/(44*8)*100,1),'%')
# leave-one-out on system mean (approx using per-pass node V means)
for s in SC:
    others=[o for o in SC if o!=s]
    d=st.mean(abs(st.mean(Ps[o][y] for o in others)-st.mean(Ps[o][y] for o in SC)) for y in Y); print(' drop',s,round(d,2))
print('2020 passes',{s:round(Ps[s][2020],1) for s in SC})
