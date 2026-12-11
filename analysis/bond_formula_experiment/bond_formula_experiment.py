"""Bond-formula sensitivity experiment (2026-11-30). Read-only on all live files.
Recomputes Bond Strength from primitives (ensemble-mean C/K/S/A) under:
  CORPUS (camnationsm5 legacy): B_ij=(0.6CiCj+0.4AiAj)*exp(-(Si+Sj)/20)
  CCALC  (cams-calc JUNO v1.2): q=(0.6C+0.4A)/10 ; B_ij=sqrt(qi qj)*2^(-(Si+Sj)/10)
BS_i = mean over j!=i. Node Value / attractor / Tier1 / Tier3 depend only on V and are formula-invariant.
"""
import pandas as pd, numpy as np, os, sys
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
MNT=sys.argv[1]; OUT=f'{MNT}/newdata/bond_formula_experiment'
W=f'{MNT}/wintermute'; ND=f'{MNT}/newdata'
NODES=['Helm','Shield','Lore','Stewards','Craft','Hands','Archive','Flow']; D=['Coherence','Capacity','Stress','Abstraction']

def from_scorers(k):
    r=pd.concat([pd.read_csv(f'{W}/{k}_scorer_{i}.csv',encoding='utf-8-sig') for i in range(1,6)])
    r['Node']=r.Node.str.strip(); return r.groupby(['Year','Node'])[D].mean().reset_index()
def from_file(f):
    d=pd.read_csv(f); d['Node']=d.Node.str.strip(); return d[['Year','Node']+D]
SETS={'Britain 1870-1914 (new m5)':('scorers',lambda:from_scorers('brit')),
      'Soviet Union 1945-1991 (new m5)':('scorers',lambda:from_scorers('rusu')),
      'Russia 1991-2008 (new m5)':('scorers',lambda:from_scorers('rus91')),
      'NATO 1991-2008 (new m5)':('scorers',lambda:from_scorers('nato')),
      'Egypt 1952-2026 (camnations5)':('camnations5_egypt_1952_2026.csv',lambda:from_file(f'{ND}/camnations5_egypt_1952_2026.csv')),
      'UK 2000-2026 (m5n)':('UK_CAMS_m5n_2000-2026_block1.csv',lambda:from_file(f'{ND}/UK_CAMS_m5n_2000-2026_block1.csv')),
      'China 2000-2026 (m5n)':('China_CAMS_m5n_2000-2026_block1.csv',lambda:from_file(f'{ND}/China_CAMS_m5n_2000-2026_block1.csv')),
      'USA 2000-2026 (m5n)':('USA_CAMS_m5n_2000-2026_block1.csv',lambda:from_file(f'{ND}/USA_CAMS_m5n_2000-2026_block1.csv'))}

def bonds(C,S,A):
    Bc=(0.6*np.outer(C,C)+0.4*np.outer(A,A))*np.exp(-(S[:,None]+S[None,:])/20)
    q=(0.6*C+0.4*A)/10; Bj=np.sqrt(np.outer(q,q))*2.0**(-(S[:,None]+S[None,:])/10)
    out={}
    for nm,B in (('corpus',Bc),('ccalc',Bj)):
        np.fill_diagonal(B,0); bs=B.sum(1)/7
        lam2=float(np.sort(np.linalg.eigvalsh(np.diag(B.sum(1))-B))[1])
        out[nm]=(bs,float(bs.mean()),lam2)
    return out
def spear(a,b): return float(pd.Series(a).rank().corr(pd.Series(b).rank()))
def turning(y,s):
    """strict local extrema of the series (interior points), plus global max/min year"""
    s=np.asarray(s); idx=[i for i in range(1,len(s)-1) if (s[i]>s[i-1] and s[i]>s[i+1]) or (s[i]<s[i-1] and s[i]<s[i+1])]
    return {int(y[i]) for i in idx}, int(y[int(np.argmax(s))]), int(y[int(np.argmin(s))])
def slope(y,s): return float(np.polyfit(y,s,1)[0])

yearly=[];nodes=[];summ=[]
for name,(src,load) in SETS.items():
    m=load(); prev=None
    for yr,g in m.groupby('Year',sort=True):
        g=g.set_index('Node').reindex(NODES); C,K,S,A=[g[c].values.astype(float) for c in D]
        V=np.round(C+K-S+0.5*A,1); r=bonds(C,S,A); sV=float(V.std(ddof=0)); Vm=float(V.mean())
        at=('Praetorian/Mobilization' if Vm>12 and sV>3 else 'Pre-Crisis Warning' if Vm>6 and sV>3 else
            'Systemic Crisis' if Vm<=6 and sV>3 else 'Managed Decline' if Vm<=6 and sV<=2.5 else 'Stable/Undefined')
        t1=bool(V.min()<4); t3=bool(prev is not None and abs(sV-prev)>0.5); prev=sV
        yearly.append(dict(Set=name,Year=yr,B_mean_corpus=r['corpus'][1],B_mean_ccalc=r['ccalc'][1],lam2_corpus=r['corpus'][2],lam2_ccalc=r['ccalc'][2],
                           V_mean=Vm,sigma_V=sV,Attractor=at,Tier1=t1,Tier3=t3,weakest_bond_corpus=NODES[int(np.argmin(r['corpus'][0]))],weakest_bond_ccalc=NODES[int(np.argmin(r['ccalc'][0]))],
                           node_rank_spearman=spear(r['corpus'][0],r['ccalc'][0])))
        for i,nd in enumerate(NODES): nodes.append(dict(Set=name,Year=yr,Node=nd,BS_corpus=r['corpus'][0][i],BS_ccalc=r['ccalc'][0][i]))
Y=pd.DataFrame(yearly); NB=pd.DataFrame(nodes)

# Tier2 thresholds. Reference: cams-calc JUNO_v12>0.1  <=>  B_mean_ccalc < 0.30
T_CC=0.30
# Sensitivity variant S1 (pooled quantile-matched): corpus threshold at the pooled-corpus quantile where 0.30 sits in pooled ccalc
qtile=float((Y.B_mean_ccalc<T_CC).mean()); T_S1=float(Y.B_mean_corpus.quantile(qtile))
# Sensitivity variant S2 (max-scaled, naive linear): corpus pairwise max = 100 (C=A=10,S=0) vs ccalc max 1 -> 30
T_S2=30.0
Y['Tier2_ccalc']=Y.B_mean_ccalc<T_CC; Y['Tier2_corpus_S1_quantile']=Y.B_mean_corpus<T_S1; Y['Tier2_corpus_S2_maxscaled']=Y.B_mean_corpus<T_S2
for v in ['ccalc','corpus_S1_quantile','corpus_S2_maxscaled']: Y[f'FC2_{v}']=Y.Tier1|Y.Tier3|Y[f'Tier2_{v}']

tp_rows=[]
for name,g in Y.groupby('Set',sort=False):
    y=g.Year.values; a=g.B_mean_corpus.values; b=g.B_mean_ccalc.values
    ta,maxa,mina=turning(y,a); tb,maxb,minb=turning(y,b)
    dA=np.sign(np.diff(a)); dB=np.sign(np.diff(b)); dir_agree=float((dA==dB).mean())
    nb=NB[NB.Set==name]; node_rho={nd:spear(h.BS_corpus,h.BS_ccalc) for nd,h in nb.groupby('Node')}
    jac=len(ta&tb)/len(ta|tb) if ta|tb else 1.0
    summ.append({'Set':name,'source':SETS[name][0],'years':len(g),'rho_Bmean_series':round(spear(a,b),4),'rho_lam2_series':round(spear(g.lam2_corpus,g.lam2_ccalc),4),
        'rho_node_min':round(min(node_rho.values()),4),'rho_node_min_which':min(node_rho,key=node_rho.get),'rho_node_median':round(float(np.median(list(node_rho.values()))),4),
        'yoy_direction_agree':round(dir_agree,3),'turning_pts_corpus':len(ta),'turning_pts_ccalc':len(tb),'turning_pts_shared':len(ta&tb),'turning_jaccard':round(jac,3),
        'turning_only_corpus':' '.join(map(str,sorted(ta-tb))),'turning_only_ccalc':' '.join(map(str,sorted(tb-ta))),
        'peak_year_corpus':maxa,'peak_year_ccalc':maxb,'trough_year_corpus':mina,'trough_year_ccalc':minb,
        'trend_sign_corpus':int(np.sign(slope(y,a))),'trend_sign_ccalc':int(np.sign(slope(y,b))),
        'within_year_node_rank_rho_mean':round(g.node_rank_spearman.mean(),4),'weakest_node_same_frac':round(float((g.weakest_bond_corpus==g.weakest_bond_ccalc).mean()),3),
        'attractor_diff_years':0,
        'Tier2_ccalc_years':int(g.Tier2_ccalc.sum()),'Tier2_S1_years':int(g.Tier2_corpus_S1_quantile.sum()),'Tier2_S2_years':int(g.Tier2_corpus_S2_maxscaled.sum()),
        'FC2_ccalc_years':int(g.FC2_ccalc.sum()),'FC2_S1_years':int(g.FC2_corpus_S1_quantile.sum()),'FC2_S2_years':int(g.FC2_corpus_S2_maxscaled.sum()),
        'FC2_diff_years_S1':' '.join(str(int(x)) for x in g.Year[g.FC2_ccalc!=g.FC2_corpus_S1_quantile]),
        'FC2_diff_years_S2':' '.join(str(int(x)) for x in g.Year[g.FC2_ccalc!=g.FC2_corpus_S2_maxscaled])})
    for nd,rho in node_rho.items(): tp_rows.append({'Set':name,'Node':nd,'rho_BS_series':round(rho,4)})
S=pd.DataFrame(summ)
Y.round(4).to_csv(f'{OUT}/yearly_both_formulas.csv',index=False)
NB.round(4).to_csv(f'{OUT}/node_bs_both_formulas.csv',index=False)
pd.DataFrame(tp_rows).to_csv(f'{OUT}/node_spearman.csv',index=False)
S.to_csv(f'{OUT}/summary.csv',index=False)
pd.DataFrame([{'variant':'reference_ccalc','rule':'B_mean_ccalc < 0.30 (JUNO_v12 > 0.1)','threshold':T_CC},
              {'variant':'S1_corpus_quantile_matched (SENSITIVITY ONLY)','rule':f'B_mean_corpus < pooled-corpus quantile {qtile:.4f}','threshold':round(T_S1,3)},
              {'variant':'S2_corpus_max_scaled (SENSITIVITY ONLY)','rule':'B_mean_corpus < 0.30 x 100','threshold':T_S2}]).to_csv(f'{OUT}/tier2_thresholds.csv',index=False)

# Plot 1: z-scored B_mean series under both formulas
fig,ax=plt.subplots(4,2,figsize=(13,13)); ax=ax.ravel()
for i,(name,g) in enumerate(Y.groupby('Set',sort=False)):
    z=lambda s:(s-s.mean())/s.std(ddof=0)
    ax[i].plot(g.Year,z(g.B_mean_corpus),'-',color='#1f5fa8',lw=1.8,label='corpus (z)')
    ax[i].plot(g.Year,z(g.B_mean_ccalc),'--',color='#d0622a',lw=1.8,label='cams-calc (z)')
    r=S.loc[S.Set==name].iloc[0]; ax[i].set_title(f"{name}\nrho={r.rho_Bmean_series:.3f}  dir-agree={r.yoy_direction_agree:.2f}",fontsize=9)
    ax[i].tick_params(labelsize=8); ax[i].grid(alpha=.3)
ax[0].legend(fontsize=8); fig.suptitle('System bond (B_mean), standardised: corpus vs cams-calc formula',fontsize=12); fig.tight_layout(rect=[0,0,1,.97])
fig.savefig(f'{OUT}/plot1_bmean_series_zscored.png',dpi=130); plt.close(fig)
# Plot 2: pooled scatter (nonlinearity + thresholds)
fig,ax=plt.subplots(figsize=(8.5,7))
for name,g in Y.groupby('Set',sort=False): ax.scatter(g.B_mean_corpus,g.B_mean_ccalc,s=14,label=name,alpha=.8)
ax.axhline(T_CC,color='k',lw=1); ax.axvline(T_S1,color='k',ls='--',lw=1); ax.axvline(T_S2,color='grey',ls=':',lw=1)
ax.text(T_S1,ax.get_ylim()[1]*0.97,f' S1 quantile-matched {T_S1:.1f}',fontsize=8); ax.text(T_S2,ax.get_ylim()[0]+0.01,f' S2 max-scaled {T_S2:.0f}',fontsize=8,color='grey')
ax.text(ax.get_xlim()[0],T_CC+0.005,' cams-calc Tier2 0.30',fontsize=8)
ax.set_xlabel('B_mean, corpus formula'); ax.set_ylabel('B_mean, cams-calc formula'); ax.legend(fontsize=7,loc='lower right'); ax.grid(alpha=.3)
ax.set_title('Pooled system bond: corpus vs cams-calc (all set-years)'); fig.tight_layout(); fig.savefig(f'{OUT}/plot2_pooled_scatter_thresholds.png',dpi=130)
print(S.T.to_string()); print('T_S1',T_S1,'qtile',qtile)
