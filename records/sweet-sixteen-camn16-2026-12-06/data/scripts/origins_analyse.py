import glob,csv,numpy as np,pandas as pd
from cases import S,band
M=['C1','C2','C3','C4','K1','K2','K3','K4','A1','A2','A3','A4','S1','S2','S3','S4','K1a','K2a','K4a']; R=M[:16]
MODEL={1:'opus',2:'sonnet',3:'haiku',4:'default',5:'default'}
meta=pd.DataFrame(S,columns=['Case','Region','Polity','Year']); meta['EraBand']=meta.Year.map(band)
fr=[]; rep=0
for f in sorted(glob.glob('pass*.csv')):
    rows=list(csv.reader(open(f,newline=''))); h=[c.strip() for c in rows[0]]; n=len(h)
    rep+=sum(1 for r in rows[1:] if r and len(r)!=n)
    fr.append(pd.DataFrame([r[:n-1]+[';'.join(r[n-1:])] for r in rows[1:] if r],columns=h)); print(f,len(fr[-1]))
print('rows repaired',rep)
raw=pd.concat(fr); raw['Case']=raw.Case.str.strip(); raw['Metric']=raw.Metric.str.strip(); raw['Pass']=raw.Pass.astype(int); raw['Score']=raw.Score.astype(str).str.strip()
raw=raw.drop_duplicates(['Pass','Case','Metric']).merge(meta,on='Case'); raw['Model']=raw.Pass.map(MODEL)
print('rows',len(raw),'expected',len(meta)*19*5)
raw['na']=raw.Score.str.upper()=='NA'; raw.to_csv('out/Origins_CAMN16_passes.csv',index=False)
num=raw[~raw.na].copy(); num['Score']=num.Score.astype(float)
g=num.groupby(['Case','Metric']).Score
st=pd.DataFrame({'mean':g.mean().round(2),'sd':g.std(ddof=1).round(2),'min':g.min(),'max':g.max(),'n':g.count()}).reset_index()
ens=st.pivot(index='Case',columns='Metric',values='mean').reindex(index=meta.Case,columns=M)
nn=st.pivot(index='Case',columns='Metric',values='n').reindex(index=meta.Case,columns=M).fillna(0).astype(int)
dm=lambda c: ens[c].mean(axis=1).round(2)
ens['C']=dm(M[0:4]);ens['K']=dm(M[4:8]);ens['A']=dm(M[8:12]);ens['S']=dm(M[12:16]);ens['MM']=(ens.K-ens.S).round(2);ens['Kabs']=dm(M[16:19])
ens['n_min']=nn.min(axis=1); ens['scoreable_metrics']=(nn>=4).sum(axis=1)
E=meta.set_index('Case').join(ens); E.reset_index().to_csv('out/Origins_CAMN16_ENS.csv',index=False)
env=meta.set_index('Case')[['Region','Polity','Year']].copy()
for k in ['sd','min','max','n']:
    t=st.pivot(index='Case',columns='Metric',values=k).reindex(index=meta.Case,columns=M); t.columns=[f'{c}_{k}' for c in M]; env=env.join(t)
env['NA_rate']=raw.groupby('Case').na.mean().reindex(meta.Case).round(3); env['C_share']=num.assign(c=num.Tier.str.strip()=='C').groupby('Case').c.mean().reindex(meta.Case).round(2)
env['thin_metrics']=[';'.join(m for m in M if nn.loc[c,m]<3) for c in meta.Case]; env.reset_index().to_csv('out/Origins_CAMN16_ENV.csv',index=False)
print('NA overall',round(raw.na.mean(),3),' by region',raw.groupby('Region').na.mean().round(3).to_dict(),' by model',raw.groupby('Model').na.mean().round(3).to_dict())
print('\nNA rate by metric x region:'); print(raw.pivot_table(index='Metric',columns='Region',values='na',aggfunc='mean').reindex(M).round(2).to_string())
print('\nScoreable metrics (n>=4 of 5) per case:'); print(E[['Region','Year','Polity','scoreable_metrics','n_min','C','K','S','MM','Kabs','K1a','K2a','K4a']].sort_values(['Region','Year']).to_string())
print('\nFirst date each metric becomes scoreable (n>=4), by region:')
fm={}
for reg,gm in E.groupby('Region'):
    gm=gm.sort_values('Year'); fm[reg]={m:(int(gm[nn.loc[gm.index,m]>=4].Year.min()) if (nn.loc[gm.index,m]>=4).any() else None) for m in M}
print(pd.DataFrame(fm).to_string())
print('\nScoreable metric count vs Kabs: r=',round(E.scoreable_metrics.corr(E.Kabs),2),' vs K4a r=',round(E.scoreable_metrics.corr(E.K4a),2))
print('Mean SD by region',st.merge(meta,on='Case').groupby('Region').sd.mean().round(2).to_dict())
print('Tier mix by region'); print(num.groupby('Region').Tier.apply(lambda t:t.str.strip().value_counts(normalize=True).round(2)).unstack().to_string())
print('Era-band mean of relative metrics:',E.groupby('EraBand')[R].mean().mean(axis=1).round(2).to_dict())
# China overlap with earlier run
c16=pd.read_csv('/home/claude/china16/out/China_CAMN16_ENS.csv').set_index('Polity')
for cs,pol in [('CH4','Erlitou culture polity (Yi-Luo basin)'),('CH5','Shang state (Erligang phase)'),('CH6','Shang state (Anyang phase)')]:
    print(' China overlap',pol,'Kabs now',E.loc[cs,'Kabs'],'earlier',round(c16.loc[pol,'Kabs'],2),' K now',E.loc[cs,'K'],'earlier',round(c16.loc[pol,'K'],2))
