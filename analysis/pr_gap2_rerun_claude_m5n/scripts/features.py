import numpy as np, pandas as pd
NODES=['Helm','Shield','Lore','Stewards','Craft','Hands','Archive','Flow']
MAT=['Craft','Flow','Hands']; REST=['Archive','Helm','Lore','Shield','Stewards']
def system_features(df):
    """df: Society, Year, Node, C,K,S,A (raw). Returns one row per society-year with PR-GAP-2 predictors."""
    rows=[]
    for (s,y),g in df.groupby(['Society','Year']):
        g=g.set_index('Node')
        if set(NODES)-set(g.index): continue
        g=g.loc[NODES]; C,K,S,A=[g[c].values.astype(float) for c in 'CKSA']
        V=C+K-S+0.5*A; q=(0.6*C+0.4*A)/10
        B=np.sqrt(np.outer(q,q))*2.0**(-(S[:,None]+S[None,:])/10); np.fill_diagonal(B,np.nan)
        Bt=np.nanmean(np.nanmean(B,1))
        P=A*C*(K-S)
        iM=[NODES.index(n) for n in MAT]; iR=[NODES.index(n) for n in REST]
        rows.append(dict(Society=s,Year=int(y),B_t_canonical=Bt,SK_Ratio=S.mean()/K.mean() if K.mean() else np.nan,
            Reactivity_Ratio=S[iM].mean()/S[iR].mean() if S[iR].mean() else np.nan,
            Cog_Gap=V[iR].mean()-V[iM].mean(),Mean_P=P.mean(),Mean_S=S.mean(),Mean_K=K.mean(),V_mean=V.mean()))
    return pd.DataFrame(rows)
