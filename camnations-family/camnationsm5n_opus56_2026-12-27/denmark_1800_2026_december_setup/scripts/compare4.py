"""Four Denmark arms over 1880-2026. A December/5.5/from 1880; B 5.6/December prompt/1880; T 5.6/December prompt/1800; C 5.6/changed prompt/1800. Usage: compare4.py OUT EXACT SEVEN WINTERMUTE"""
import sys,glob,pandas as pd,numpy as np
O,E,S,R=sys.argv[1:5];D=['Coherence','Capacity','Stress','Abstraction'];N=['Helm','Shield','Lore','Stewards','Craft','Hands','Archive','Flow']
def rd(g,y0=1880):
    d=[]
    for f in sorted(glob.glob(g)):
        x=pd.read_csv(f).set_index(['Year','Node'])[D].apply(pd.to_numeric,errors='coerce').loc[y0:];x['V']=x.Coherence+x.Capacity-x.Stress+.5*x.Abstraction;d.append(x)
    assert len(d)==5;return d
W=R+'/camnations-family/camnationsm5n_claude_2026-12/'
G={'A':W+'denmark_1880_2026/raw/*/1880_2026.csv','B':E+'/raw/da_*/1880_2026.csv','T':O+'/raw/db_*/1800_2026.csv','C':S+'/raw/dk_*/1800_2026.csv'}
X={k:rd(g) for k,g in G.items()};m={k:pd.concat(v).groupby(level=[0,1]).mean() for k,v in X.items()};Q=D+['V']
pm={k:pd.DataFrame([x[Q].mean() for x in v]) for k,v in X.items()};y={k:v[Q].groupby(level=0).mean() for k,v in m.items()}
for k in X:print(k,'V',pm[k].V.mean().round(2),'passes V',pm[k].V.round(2).tolist(),'passes A',pm[k].Abstraction.round(2).tolist(),'V_range',pd.concat(X[k]).V.groupby(level=[0,1]).agg(lambda v:v.max()-v.min()).mean().round(2),'NA',int(pd.concat(X[k])[D].isna().sum().sum()))
for a,b,t in(('B','A','model'),('T','B','START YEAR ONLY'),('C','T','definition+brief+parts'),('C','B','all design'),('C','A','all')):
    e=lambda q:np.sqrt(pm[a][q].var(ddof=1)/5+pm[b][q].var(ddof=1)/5);z=(y[a]-y[b]);era=lambda q:z[q].groupby(pd.cut(z.index,[1879,1899,1945,1990,2026])).mean().round(2).tolist()
    print(f'\n{a}-{b} {t}:',{q:f'{pm[a][q].mean()-pm[b][q].mean():+.2f} (SE {e(q):.2f})' for q in Q},'era V',era('V'),'era A',era('Abstraction'),'r level',round(y[a].V.corr(y[b].V),3),'step',round(y[a].V.diff().corr(y[b].V.diff()),3))
print('\n10-yr autocorrelation of yearly mean, raw | linear trend removed (1880-2026)')
def ac(s,dt):
    s=s.dropna()
    if dt:s=s-np.polyval(np.polyfit(s.index,s,1),s.index)
    return round(s.corr(s.shift(10)),2)
for k in X:print(k,{q:(ac(y[k][q],0),ac(y[k][q],1)) for q in D})
print('trend per century',{k:{q:round(np.polyfit(y[k].index,y[k][q],1)[0]*100,2) for q in D} for k in X})
print('share of node-year changes that are up',{k:{q:round(float(np.mean([(lambda d:(d>0).sum()/(d!=0).sum())(x[q].unstack().diff().iloc[1:].stack()) for x in X[k]])),2) for q in D} for k in X})
F={k:pd.concat(rd(G[k],1800)).groupby(level=0)[Q].mean() for k in 'TC'}
print('T and C at 1800,1830,1860,1880',{k:v.loc[[1800,1830,1860,1880],['Abstraction','V']].round(1).values.tolist() for k,v in F.items()},'A,B at 1880',{k:y[k].loc[1880,['Abstraction','V']].round(1).tolist() for k in 'AB'})
print('passes at 1880, Abstraction',{k:[round(x.Abstraction.loc[1880].mean(),1) for x in v] for k,v in X.items()})
