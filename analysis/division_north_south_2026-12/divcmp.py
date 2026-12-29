import pandas as pd, numpy as np, csv, glob, os, math, sys
import os
HERE=os.path.dirname(os.path.abspath(__file__))
REPO=os.path.abspath(os.path.join(HERE,'..','..'))
B=os.path.join(REPO,'camnations-family','camnationsm5n_claude_2026-12')
OUT=HERE
NODES=['Helm','Shield','Lore','Stewards','Craft','Hands','Archive','Flow']
RUNS={'NK':('north_korea_1945_2026','North Korea'),'SK':('south_korea_1945_2026','South Korea'),
      'NV':('north_vietnam_1945_1975','North Vietnam'),'SV':('south_vietnam_1954_1975','South Vietnam')}
def load(key):
    d,soc=RUNS[key]
    f=glob.glob(f'{B}/{d}/aggregated/*block1_ensemble.csv')[0]
    df=pd.read_csv(f,comment=None); df=df[~df['Society'].astype(str).str.startswith('#')]
    env=pd.read_csv(glob.glob(f'{B}/{d}/aggregated/*block2_envelope.csv')[0])
    env=env[~env['Society'].astype(str).str.startswith('#')].copy()
    for c in ['V_range']: env[c]=env[c].astype(float)
    for c in ['Coherence','Capacity','Stress','Abstraction','Node Value','Bond Strength']: df[c]=df[c].astype(float)
    df['Year']=df['Year'].astype(int); env['Year']=env['Year'].astype(int)
    # recompute
    df['V']=(df.Coherence+df.Capacity-df.Stress+0.5*df.Abstraction).round(1)
    vchk=(df['V']-df['Node Value']).abs().max()
    rows=[];sysrows=[];prev=None;oldchk=[]
    for y,g in df.groupby('Year',sort=True):
        g=g.set_index('Node').reindex(NODES)
        C,K,S,A,V=[g[c].values for c in ['Coherence','Capacity','Stress','Abstraction','V']]
        q=(0.6*C+0.4*A)/10
        M=np.zeros((8,8)); O=np.zeros((8,8))
        for i in range(8):
            for j in range(8):
                if i!=j:
                    M[i,j]=math.sqrt(q[i]*q[j])*2**(-(S[i]+S[j])/10)
                    O[i,j]=(0.6*C[i]*C[j]+0.4*A[i]*A[j])*math.exp(-(S[i]+S[j])/20)
        bs=M.sum(1)/7; old=O.sum(1)/7
        oldchk.append(np.abs(old-g['Bond Strength'].values).max())
        L=np.diag(M.sum(1))-M; lam2=float(np.sort(np.linalg.eigvalsh(L))[1])
        Bm=float(bs.mean()); vm=float(V.mean()); sg=float(V.std(ddof=0))
        ha=max(0,1-abs(V[0]-V[6])/6); juno=max(0,(0.35-Bm)*2)
        t1=V.min()<4; t2=juno>0.1; t3=False if prev is None else abs(sg-prev)>0.5
        if vm>12 and sg>3: att='Praetorian/Mobilization'
        elif vm>6 and sg>3: att='Pre-Crisis Warning'
        elif vm<=6 and sg>3: att='Systemic Crisis'
        elif vm<=6 and sg<=2.5: att='Managed Decline'
        else: att='Stable/Undefined'
        prev=sg
        for i,n in enumerate(NODES):
            rows.append(dict(Society=soc,Year=y,Node=n,Coherence=C[i],Capacity=K[i],Stress=S[i],Abstraction=A[i],NodeValue=V[i],BondStrength_v12=round(bs[i],4),BondStrength_stored=g['Bond Strength'].values[i]))
        sysrows.append(dict(Society=soc,Year=y,B_mean=round(Bm,4),lam2=round(lam2,4),HA_coupling=round(ha,4),JUNO_v12=round(juno,4),V_mean=round(vm,3),V_min=round(float(V.min()),3),sigma_V=round(sg,4),Tier1=t1,Tier2=t2,Tier3=t3,FC2_pos=t1 or t2 or t3,Attractor=att))
    nd=pd.DataFrame(rows); sy=pd.DataFrame(sysrows)
    # pass-level system V_mean for a band
    pv={}
    for pdir in sorted(glob.glob(f'{B}/{d}/raw/*/')):
        rf=[f for f in glob.glob(pdir+'*.csv') if os.path.basename(f)[0].isdigit()][0]
        r=pd.read_csv(rf); r=r[r['Node'].isin(NODES)]
        for c in ['Coherence','Capacity','Stress','Abstraction']: r[c]=pd.to_numeric(r[c],errors='coerce')
        r['V']=r.Coherence+r.Capacity-r.Stress+0.5*r.Abstraction
        pv[os.path.basename(pdir[:-1])]=r.groupby('Year')['V'].mean()
    pv=pd.DataFrame(pv)
    sy['Vmean_pass_min']=sy.Year.map(pv.min(axis=1)).round(3); sy['Vmean_pass_max']=sy.Year.map(pv.max(axis=1)).round(3)
    sy['mean_node_V_range']=sy.Year.map(env.groupby('Year')['V_range'].mean()).round(3)
    print(key,'V check max diff',vchk,'| stored bond = old exp formula, max diff',round(max(oldchk),4),'| stored bond range',nd.BondStrength_stored.min(),nd.BondStrength_stored.max())
    return nd,sy
data={k:load(k) for k in RUNS}
import pickle; pickle.dump(data,open(os.path.join(HERE,'_divdata.pkl'),'wb'))
