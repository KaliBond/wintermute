"""JUNO metrics for the ten-country report. Run from the repo root:
    python reports/ten-countries-2026-12/metrics.py
`Regime` is the JUNO v1.2-Final label used in the report. `Regime_v1.0.1` and `Regime_v1.0` are for comparison."""
import pandas as pd,numpy as np,os,sys
P=''; O='reports/ten-countries-2026-12/data/'
NODES=['Helm','Shield','Lore','Stewards','Craft','Hands','Archive','Flow']
B='camnations-family/camnationsm5n_claude_2026-12/'
def _p(folder,stem,agg='aggregated'): return (f'{B}{folder}/{agg}/{stem}_block1_ensemble.csv',f'{B}{folder}/{agg}/{stem}_block2_envelope.csv')
def _s(x): return _p(x,x)
SRC={'Sweden':_p('sweden_1880_2026','sweden_1880_2026_v2','aggregated_v2'),
'USA':_s('usa_1800_2026'),'China':_s('china_1800_2026'),'Russia':_s('russia_1800_2026'),
'Thailand':_s('thailand_1890_2026'),'Iraq':_s('iraq_1880_2026'),
'Iran':_s('iran_1800_2026_r2'),'Iran (run 1)':_s('iran_1800_2026'),'Iran (quarterly)':_s('iran_2010Q1_2026Q4'),
'Israel':_s('israel_2010Q1_2026Q4'),'Saudi Arabia':_s('saudi_arabia_2010Q1_2026Q4'),'UAE':_s('uae_2010Q1_2026Q4')}
def t(y):
    y=str(y)
    return int(y[:4])+(int(y[5])-1)/4 if 'Q' in y else float(y)
def m(g):
    g=g.set_index('Node').reindex(NODES).dropna(subset=['C']); C,K,S,A=[g[c].values for c in 'CKSA']
    V=C+K-S+.5*A; q=(.6*C+.4*A)/10; d=K-S
    s=A*C/100*np.sign(d)*np.maximum(abs(d),.1)
    B=np.sqrt(np.outer(q,q))*2**(-(S[:,None]+S)/10); np.fill_diagonal(B,0); n=len(V)
    return pd.Series(dict(Vbar=round(V.mean(),6),sdV=V.std(),Vmin=round(V.min(),6),Vmin_node=g.index[V.argmin()],Bbar=round(B.sum()/(n*(n-1)),6),
      lam2=np.linalg.eigvalsh(np.diag(B.sum(1))-B)[1],smin=round(s.min(),6),smin_node=g.index[s.argmin()],smin_v10=(A*C/100*np.maximum(d,.1)).min(),Smean=S.mean(),n_nodes=n))
def reg101(r):
    """JUNO v1.0.1, for comparison."""
    if r.Vbar<=0 and r.Vmin<=-3 and r.Bbar<=.15: return 'Freeze/Collapse'
    if 3<=r.Vbar<=6 and r.Vmin<=0 and r.smin<=-.7: return 'Phantom Type II'
    if r.Vbar<=6 and r.Vmin<=0 and r.Bbar<=.2: return 'Systemic Crisis'
    if r.Vmin<=4.5 or r.smin<=-.75: return 'Local Node Failure'
    if r.Vbar>=10 and r.Bbar>=.25: return 'Stable Adaptive'
    return 'Strained'
def reg10(r):
    """JUNO v1.0-Final: floor-clipped s_i, original cut-offs."""
    V,m,b,s=r.Vbar,r.Vmin,r.Bbar,r.smin_v10
    if V<0 and m<-3 and b<.15: return 'Freeze/Collapse'
    if 3<=V<=6 and m<0 and s<-.7: return 'Phantom Type II'
    if V<6 and m<0 and b<.2: return 'Systemic Crisis'
    if m<4 or s<=-.85: return 'Local Node Failure'
    if V>10 and m>5 and b>.3 and s>-.3: return 'Stable Adaptive'
    return 'Strained'
def reg12(r):
    """JUNO v1.2-Final, juno/JUNO_v1.2-Final_Formalism.md section 3."""
    V,m,b,s=[round(x,6) for x in (r.Vbar,r.Vmin,r.Bbar,r.smin)]
    if V<0 and m<-3 and b<.15: return 'Freeze/Collapse'
    if V<6 and m<0 and b<.2: return 'Systemic Crisis'
    if s<-.65: return 'Phantom Type II'
    if m<4: return 'Local Node Failure'
    if V>10 and m>5 and b>.28 and s>-.25: return 'Stable Adaptive'
    return 'Strained' if V>=4 else 'Unclassified'
def load():
    N=[];M=[]
    for s,(a,b) in SRC.items():
        d=pd.read_csv(P+a,comment='#').rename(columns={'Coherence':'C','Capacity':'K','Stress':'S','Abstraction':'A'}); d['Series']=s
        d['V']=d.C+d.K-d.S+.5*d.A; d['Period']=d.Year.astype(str); d['t']=d.Year.map(t)
        e=pd.read_csv(P+b,dtype={'Year':str},comment='#'); e=e[~e.Society.astype(str).str.startswith('#')].dropna(subset=['Node'])
        e['t']=e.Year.map(t); e=e.groupby('t').agg(V_lo=('V_min','mean'),V_hi=('V_max','mean'),V_range=('V_range','mean'))
        x=pd.DataFrame([{'Series':s,'Period':p,'t':g.t.iloc[0],**m(g)} for p,g in d.groupby('Period')]).sort_values('t')
        x['Regime']=x.apply(reg12,axis=1); x['Regime_v1.0.1']=x.apply(reg101,axis=1); x['Regime_v1.0']=x.apply(reg10,axis=1); M.append(x.merge(e,on='t',how='left')); N.append(d[['Series','Period','t','Node','C','K','S','A','V']])
    return pd.concat(N,ignore_index=True),pd.concat(M,ignore_index=True)
if __name__=='__main__':
    N,M=load(); M.to_csv(O+'country_metrics.csv',index=False); N.to_csv(O+'country_nodes.csv',index=False)
