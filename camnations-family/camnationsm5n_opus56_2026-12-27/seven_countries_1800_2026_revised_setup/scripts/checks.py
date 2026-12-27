"""Seams, scorer agreement, extremes, comparison with earlier scores. Usage: checks.py OUT WINTERMUTE"""
import sys,itertools,pandas as pd,numpy as np
O,R=sys.argv[1:3];D=['Coherence','Capacity','Stress','Abstraction'];N=['Helm','Shield','Lore','Stewards','Craft','Hands','Archive','Flow']
B={'Denmark':[1828,1853,1880,1904,1928,1960,1985,2012],'Netherlands':[1827,1855,1880,1904,1926,1960,1985,2012],'Latvia':[1828,1853,1880,1903,1926,1955,1982,2012],'Lithuania':[1828,1853,1880,1903,1924,1955,1982,2012],'Ireland':[1826,1856,1876,1902,1927,1952,1980,2015],'Spain':[1827,1850,1880,1904,1928,1950,1984,2015],'Portugal':[1824,1855,1880,1904,1929,1955,1982,2005]}
Z=pd.read_csv(O+'/derived/year_metrics.csv');P=pd.read_csv(O+'/derived/pass_year_metrics.csv');X=pd.read_csv(O+'/derived/node_metrics.csv')
OLD={'Denmark':['cleaned_datasets/Denmark_ENS_1880_2026_claude_m5n.csv','data/nations/Denmark_v12opt_block1.csv'],'Netherlands':['cleaned_datasets/Netherlands_ENS_1850_2026_cleaned.csv'],'Latvia':['cleaned_datasets/Latvia_ENS_1901_2025_cleaned.csv'],'Spain':['cleaned_datasets/Spain_1800_1830_cleaned.csv'],'Portugal':['juno/Portugal_CAMS_m5n_1900-2026_block1.csv']}
for s in B:
    z=Z[Z.Society==s].set_index('Year').reindex(range(1800,2027));v=z.V_mean;d=v.diff();a=d.abs().dropna()
    e=pd.read_csv(f'{O}/aggregated/{s}_ENV_1800_2026_claude_m5n_opus56_revised_setup.csv')
    p=P[P.Society==s].pivot(index='Year',columns='Pass',values='V_mean').reindex(range(1800,2027))
    raw={i:pd.read_csv(f'{O}/raw/{i}/1800_2026.csv')[D].values for i in p}
    print(f'\n=== {s} years {len(v)}');print('decades',' '.join(f'{k}:{x:.1f}' for k,x in v.groupby(v.index//10*10).mean().items()))
    print('low',v.nsmallest(6).round(1).to_dict(),'high',v.nlargest(4).round(1).to_dict(),'last',v.tail(6).round(1).to_dict())
    print('steps',{y:round(float(d[y]),1) for y in a.nlargest(12).index})
    print('seams (rank of',len(a),')',{b:(round(float(d[b]),2),int((a>=abs(d.get(b,0))).sum()),p.diff().loc[b].round(1).tolist()) for b in B[s]},'median',round(a.median(),2),'p90',round(a.quantile(.9),2))
    c=p.corr().values[np.triu_indices(5,1)];same=[(raw[i]==raw[j]).mean() for i,j in itertools.combinations(raw,2)]
    rep={i:round(float((raw[i][8:]==raw[i][:-8]).all(1).mean()),2) for i in raw}
    print('pass r',c.min().round(2),c.max().round(2),'means',p.mean().round(1).to_dict(),'same cell',np.round([min(same),max(same)],2),'repeat',rep)
    print('V_range mean',round(e.V_range.mean(),2),'widest',e.nlargest(5,'V_range')[['Year','Node','V_range']].values.tolist(),'by era',e.groupby(pd.cut(e.Year,[1799,1849,1899,1945,1990,2026])).V_range.mean().round(2).tolist(),'NAcells',int((e.NA_rate*20).round().sum()))
    x=X[X.Society==s].groupby('Node').Node_Value.mean().round(1);print('nodes',x.sort_values().to_dict());print('regimes',z.Regime.value_counts().to_dict())
    for f in OLD.get(s,[]):
        o=pd.read_csv(R+'/'+f);o['Year']=pd.to_numeric(o.Year,errors='coerce');o=o[o.Node.isin(N)]
        for q in D:o[q]=pd.to_numeric(o[q],errors='coerce')
        o['V']=o.Coherence+o.Capacity-o.Stress+.5*o.Abstraction
        j=X[X.Society==s].merge(o,on=['Year','Node'],suffixes=('','_o')).dropna(subset=['V']);g=j.groupby('Year')[['Node_Value','V']].mean()
        print('OLD',f,'years',len(g),'r level',round(g.corr().iloc[0,1],2),'r step',round(g.diff().corr().iloc[0,1],2),'new-old V',round((g.Node_Value-g.V).mean(),2),{q:(round((j[q]-j[q+'_o']).mean(),2),round(j[q].corr(j[q+'_o']),2)) for q in D},'biggest gaps',(g.Node_Value-g.V).sort_values(key=abs).tail(5).round(1).to_dict())
W=Z.pivot(index='Year',columns='Society',values='V_mean');print('\n',W.corr().round(2));print(W.diff().corr().round(2))
S=Z.pivot(index='Year',columns='Society',values='S_mean');print('stress 2000 vs 2026\n',S.loc[[1999,2000,2010,2019,2020,2025,2026]].round(2))
print('memory (10-yr autocorr, detrended none)',{c:round(np.mean([Z[Z.Society==s].set_index('Year')[c].corr(Z[Z.Society==s].set_index('Year')[c].shift(10)) for s in B]),2) for c in ['C_mean','K_mean','S_mean','A_mean']})
