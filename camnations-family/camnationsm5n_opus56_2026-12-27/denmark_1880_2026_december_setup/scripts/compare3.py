"""Denmark 1880-2026, three arms. A: December (Opus 5.5, December prompt). B: Opus 5.6, December prompt. C: Opus 5.6, changed prompt from 1800. Usage: compare3.py OUT SEVEN WINTERMUTE"""
import sys,glob,pandas as pd,numpy as np
O,S,R=sys.argv[1:4];D=['Coherence','Capacity','Stress','Abstraction'];N=['Helm','Shield','Lore','Stewards','Craft','Hands','Archive','Flow']
def rd(g):
    d=[]
    for f in sorted(glob.glob(g)):
        x=pd.read_csv(f).set_index(['Year','Node'])[D].apply(pd.to_numeric,errors='coerce').loc[1880:];x['V']=x.Coherence+x.Capacity-x.Stress+.5*x.Abstraction;assert len(x)==1176;d.append(x)
    assert len(d)==5;return d
X={'A':rd(R+'/camnations-family/camnationsm5n_claude_2026-12/denmark_1880_2026/raw/*/1880_2026.csv'),'B':rd(O+'/raw/da_*/1880_2026.csv'),'C':rd(S+'/raw/dk_*/1800_2026.csv')}
m={k:pd.concat(v).groupby(level=[0,1]).mean() for k,v in X.items()};y={k:v.V.groupby(level=0).mean() for k,v in m.items()}
pm={k:np.array([x.V.mean() for x in v]) for k,v in X.items()}
for k in X:print(k,'mean',pm[k].mean().round(2),'passes',pm[k].round(2),'V_range',pd.concat(X[k]).V.groupby(level=[0,1]).agg(lambda v:v.max()-v.min()).mean().round(2),'dims',m[k][D].mean().round(2).to_dict(),'repeat',[round(float((x[D].values[8:]==x[D].values[:-8]).all(1).mean()),2) for x in X[k]])
for a,b,t in(('B','A','model only'),('C','B','prompt/design only'),('C','A','both')):
    g=m[a]-m[b];se=np.sqrt(pm[a].var(ddof=1)/5+pm[b].var(ddof=1)/5);z=y[a]-y[b]
    print(f'\n{a}-{b} {t}: V {g.V.mean():+.2f} SE {se:.2f}',g[D].mean().round(2).to_dict(),'| era 1880-99,1900-45,46-90,91-',z.groupby(pd.cut(z.index,[1879,1899,1945,1990,2026])).mean().round(2).tolist(),'| node',g.V.groupby(level=1).mean().reindex(N).round(2).to_dict(),'| r level',round(y[a].corr(y[b]),3),'step',round(y[a].diff().corr(y[b].diff()),3))
print('first years',{k:v.loc[1880:1884].round(1).tolist() for k,v in y.items()},'1880 by pass',{k:[round(x.V.loc[1880].mean(),1) for x in v] for k,v in X.items()})
