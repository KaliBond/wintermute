import glob,csv,numpy as np,pandas as pd,sys
from slices import S,band
M=['C1','C2','C3','C4','K1','K2','K3','K4','A1','A2','A3','A4','S1','S2','S3','S4','K1a','K2a','K4a']; R=M[:16]
MODEL={1:'opus',2:'sonnet',3:'haiku',4:'default',5:'default'}
meta=pd.DataFrame(S,columns=['Case','Polity','Year','Group','Regime','Phase']); meta['EraBand']=meta.Year.map(band)
fr=[]
for f in sorted(glob.glob('?_pass*.csv')):
    rows=list(csv.reader(open(f,newline=''))); h=[c.strip() for c in rows[0]]; n=len(h)
    d=pd.DataFrame([r[:n-1]+[';'.join(r[n-1:])] for r in rows[1:] if r],columns=h)
    d['Batch']=f[0]; fr.append(d); print(f,len(d))
raw=pd.concat(fr); raw['Case']=raw.Case.str.strip(); raw['Metric']=raw.Metric.str.strip(); raw['Pass']=raw.Pass.astype(int); raw['Score']=raw.Score.str.strip()
raw=raw.drop_duplicates(['Batch','Pass','Case','Metric']); raw['Model']=raw.Pass.map(MODEL)
exp=len(meta)*19*5; print('rows',len(raw),'expected',exp)
miss=[(c,m,p) for c in meta.Case for m in M for p in range(1,6) if not ((raw.Case==c)&(raw.Metric==m)&(raw.Pass==p)).any()]; print('missing',len(miss),miss[:5])
raw=raw.merge(meta,on='Case'); raw.to_csv('out/China_CAMN16_passes.csv',index=False)
isna=raw.Score.str.upper()=='NA'; print('NA rate',round(isna.mean(),3)); 
num=raw[~isna].copy(); num['Score']=num.Score.astype(float)
g=num.groupby(['Case','Metric']).Score
st=pd.DataFrame({'mean':g.mean().round(2),'sd':g.std(ddof=1).round(2),'min':g.min(),'max':g.max(),'n':g.count()}).reset_index()
ens=st.pivot(index='Case',columns='Metric',values='mean').reindex(index=meta.Case,columns=M)
dm=lambda c: ens[c].mean(axis=1).round(2)
ens['C']=dm(M[0:4]);ens['K']=dm(M[4:8]);ens['A']=dm(M[8:12]);ens['S']=dm(M[12:16]);ens['MM']=(ens.K-ens.S).round(2);ens['Kabs']=dm(M[16:19])
nn=st.pivot(index='Case',columns='Metric',values='n').reindex(index=meta.Case,columns=M).fillna(0).astype(int); ens['n_min']=nn.min(axis=1)
E=meta.set_index('Case').join(ens); E.reset_index().to_csv('out/China_CAMN16_ENS.csv',index=False)
env=meta.set_index('Case')[['Polity','Year']].copy()
for k in ['sd','min','max','n']:
    t=st.pivot(index='Case',columns='Metric',values=k).reindex(index=meta.Case,columns=M); t.columns=[f'{c}_{k}' for c in M]; env=env.join(t)
env['NA_rate']=raw.assign(na=isna).groupby('Case').na.mean().reindex(meta.Case).round(3)
env['C_share']=num.assign(c=num.Tier.str.strip()=='C').groupby('Case').c.mean().reindex(meta.Case).round(2)
env['thin_metrics']=[';'.join(m for m in M if nn.loc[c,m]<3) for c in meta.Case]; env['mode']='spawn (5 fresh agents: opus, sonnet, haiku, default, default)'
env.reset_index().to_csv('out/China_CAMN16_ENV.csv',index=False)
sdm=st.groupby('Metric').sd.mean().reindex(M); print('mean SD',round(sdm.mean(),2),'max',sdm.idxmax(),round(sdm.max(),2))
print('\nNA by group:',raw.assign(na=isna).groupby('Group').na.mean().round(3).to_dict())
print('NA by metric in origins:',raw[raw.Group=='origin'].assign(na=isna).groupby('Metric').na.mean().round(2).sort_values(ascending=False).head(8).to_dict())
print('\n[Calibration] mean of 16 relative metrics by era band (target ~5):'); print(E.groupby('EraBand')[R].mean().mean(axis=1).round(2).to_string())
print('K by era band:',E.groupby('EraBand').K.mean().round(2).to_dict())
X=E[R].dropna(); Z=(X-X.mean())/X.std(); ev,vec=np.linalg.eigh(np.corrcoef(Z.T.values)); ev=ev[::-1]/ev.sum(); vec=vec[:,::-1]
print('\nPC shares (65 slices):',ev[:3].round(3)); print(pd.DataFrame(vec[:,:2],index=R,columns=['PC1','PC2']).round(2).T.to_string())
print('r(S,C)',round(E.S.corr(E.C),2),' r(Kabs,K)',round(E.Kabs.corr(E.K),2))
# 1 within-dynasty drift
print('\n[1a] Within-regime change, first to last slice:')
ch=[]
for r,g in E[E.Group!='origin'].groupby('Regime'):
    if len(g)<2: continue
    g=g.sort_values('Year'); a,b=g.iloc[0],g.iloc[-1]; ch.append(dict(Regime=r,y0=a.Year,y1=b.Year,dMM=b.MM-a.MM,dC=b.C-a.C,dS=b.S-a.S,dK=b.K-a.K,dKabs=b.Kabs-a.Kabs))
ch=pd.DataFrame(ch).round(2); print(ch.to_string(index=False))
print('MM fell in',(ch.dMM<0).sum(),'of',len(ch),' mean dMM',ch.dMM.mean().round(2),' mean dKabs',ch.dKabs.mean().round(2),' dK',ch.dK.mean().round(2))
# 1b carry-over across collapses: unified sequence
seq=['Western Han','Xin','Eastern Han','Western Jin','Eastern Jin','Sui','Tang','Northern Song','Southern Song','Yuan','Ming','Qing','Republic of China',"People's Republic"]
U=E[E.Group=='unified']
print('\n[1b] Handover: last slice of predecessor -> first slice of successor')
ho=[]
for a,b in zip(['Qin']+seq[:-1],seq):
    A_=U[U.Regime==a].sort_values('Year').iloc[-1]; B_=U[U.Regime==b].sort_values('Year').iloc[0]
    ho.append(dict(pair=f'{a} -> {b}',y=f'{A_.Year}->{B_.Year}',gap=B_.Year-A_.Year,dMM=B_.MM-A_.MM,Kabs_last=A_.Kabs,Kabs_next=B_.Kabs,dKabs=B_.Kabs-A_.Kabs,K_last=A_.K,K_next=B_.K))
ho=pd.DataFrame(ho).round(2); print(ho.to_string(index=False))
print('Kabs retained at handover: mean dKabs',ho.dKabs.mean().round(2),' handovers with Kabs drop >0.5:',(ho.dKabs<-0.5).sum(),'of',len(ho),'  mean dMM at handover',ho.dMM.mean().round(2))
st_=U.groupby('Regime').apply(lambda g:g.sort_values('Year').iloc[0]); st_=st_.sort_values('Year')
from scipy.stats import spearmanr
print('Ratchet: Spearman(year, Kabs at each regime start)',np.round(spearmanr(st_.Year,st_.Kabs),3).tolist(),' (year, K relative at start)',np.round(spearmanr(st_.Year,st_.K),3).tolist())
print('Kabs over all 65 by year: Spearman',np.round(spearmanr(E.Year,E.Kabs),3).tolist())
# 2 division periods
print('\n[2] Division-period states vs nearest unified slices')
D=E[E.Group=='division']
near=lambda y: U.iloc[(U.Year-y).abs().argsort()[:2]]
rows=[]
for c,d in D.iterrows():
    nb=near(d.Year); rows.append(dict(Polity=d.Polity,Year=d.Year,**{k:round(d[k]-nb[k].mean(),2) for k in ['C','K','A','S','MM','Kabs','C1','C2','K2','K4','K4a','S1','S3']}))
dv=pd.DataFrame(rows); print(dv.to_string(index=False)); print('mean diff (division minus nearest unified):'); print(dv.drop(columns=['Polity','Year']).mean().round(2).to_string())
print('Strongest division states by MM:',D.sort_values('MM',ascending=False)[['Polity','Year','MM','Kabs']].head(5).to_string(index=False))
# 3 origins
print('\n[3] Origins trajectory'); print(E[E.Group=='origin'][['Polity','Year','C','K','A','S','MM','Kabs','K1a','K2a','K4a','n_min']].to_string())
print('SD in origins vs rest:',round(st.merge(meta,on='Case').groupby(st.merge(meta,on='Case').Group=='origin').sd.mean().loc[True],2),round(st.merge(meta,on='Case').groupby(st.merge(meta,on='Case').Group=='origin').sd.mean().loc[False],2))
# compare with dynasty file H
dyn=pd.read_csv('/home/claude/data/cd.csv'); dyn.columns=['civ','yr','C','K','A','S','R','SAR','H','note']
mt=[]
for c,u in U.iterrows():
    j=dyn.iloc[(dyn.yr-u.Year).abs().argsort()[:1]]
    if abs(int(j.yr.iloc[0])-u.Year)<=12: mt.append((u.MM,float(j.H.iloc[0]),u.C,float(j.C.iloc[0])))
mt=np.array(mt); print('\nMatched to uploaded dynasty file (n=%d): r(MM,H)=%.2f r(C,C)=%.2f'%(len(mt),np.corrcoef(mt[:,0],mt[:,1])[0,1],np.corrcoef(mt[:,2],mt[:,3])[0,1]))
