"""New (Opus 5.6) against December (Opus 5.5) five-pass runs, pass by pass. Usage: compare.py OUT SEVEN WINTERMUTE"""
import sys,glob,itertools,pandas as pd,numpy as np
O,S,R=sys.argv[1:4];D=['Coherence','Capacity','Stress','Abstraction'];N=['Helm','Shield','Lore','Stewards','Craft','Hands','Archive','Flow']
B=R+'/camnations-family/camnationsm5n_claude_2026-12/'
RUN={'China':(O+'/raw/cn_*',B+'china_1800_2026/raw/*'),'Egypt':(O+'/raw/eg_*',B+'egypt_1800_2026/raw/*'),'Denmark':(S+'/raw/dk_*',B+'denmark_1880_2026/raw/*')}
def rd(g):
    d={}
    for f in sorted(glob.glob(g+'/18*_2026.csv')):
        x=pd.read_csv(f).set_index(['Year','Node'])[D].apply(pd.to_numeric,errors='coerce');x['V']=x.Coherence+x.Capacity-x.Stress+.5*x.Abstraction;d[f.split('/')[-2]]=x
    assert len(d)==5,(g,list(d));return d
er=[1799,1849,1899,1945,1990,2026];G={}
for s,(a,b) in RUN.items():
    a,b=rd(a),rd(b);A=pd.concat(a).groupby(level=[1,2]).mean();Q=pd.concat(b).groupby(level=[1,2]).mean()
    i=A.index.intersection(Q.index);A,Q=A.loc[i],Q.loc[i];g=(A-Q);G[s]=(A,Q)
    ya,yq=A.V.groupby(level=0).mean(),Q.V.groupby(level=0).mean();yrs=ya.index
    print(f'\n=== {s} {yrs.min()}-{yrs.max()}  new {ya.mean():.2f} old {yq.mean():.2f}');print('gap',g.mean().round(2).to_dict())
    pm=lambda d:[round(float(x.loc[yrs].V.mean()),2) for x in d.values()];pa,pb=pm(a),pm(b)
    se=np.sqrt(np.var(pa,ddof=1)/5+np.var(pb,ddof=1)/5);print('pass means new',pa,'old',pb,'gap SE',se.round(2))
    print('by node',g.V.groupby(level=1).mean().reindex(N).round(2).to_dict())
    y=ya-yq;print('by era',y.groupby(pd.cut(y.index,er)).mean().round(2).tolist(),'yearly gap SD',round(y.std(),2),'range',round(y.min(),1),round(y.max(),1))
    k=np.polyfit(yq,ya,1);print('r level',round(ya.corr(yq),3),'r step',round(ya.diff().corr(yq.diff()),3),'fit new=%.2f*old%+.2f'%tuple(k),'RMSE after own constant',round(y.std(ddof=0),2))
    print('gap by old-level tercile',y.groupby(pd.qcut(yq,3)).mean().round(2).to_dict())
    print('V_range new',*[round((pd.concat(d).V.groupby(level=[1,2]).agg(lambda v:v.max()-v.min())).loc[i].mean(),2) for d in (a,b)],'(new, old)')
    print('stress 2000->2026 new',A.Stress.groupby(level=0).mean().loc[[2000,2026]].round(2).tolist(),'old',Q.Stress.groupby(level=0).mean().loc[[2000,2026]].round(2).tolist())
    y18=y[y.index>=1880];print('gap 1880-2026',round(y18.mean(),2),{q:round(g[q].loc[1880:].mean(),2) for q in D})
    r=lambda d:[round(float((x[D].values[8:]==x[D].values[:-8]).all(1).mean()),2) for x in d.values()];print('repeat rate new',r(a),'old',r(b))
print('\nnode rank new vs old');
for s,(A,Q) in G.items():
    n,o=[z.V.groupby(level=1).mean().reindex(N) for z in(A,Q)];print(s,'rho',round(n.rank().corr(o.rank()),2),'low',n.idxmin(),o.idxmin(),'high',n.idxmax(),o.idxmax())
