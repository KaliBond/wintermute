# JUNO v1.2-Final bond strength and system diagnostics from the ensemble-mean raw scores.
# Same equations as analysis/bound_panel_10_1976_2026/build_panel.py (juno()). Raw C/K/S/A are not changed.
# Usage: python3 juno_v12.py   (reads and writes beside this script)
import csv, os
import numpy as np
D=os.path.dirname(os.path.abspath(__file__)); stem='sri_lanka_1800_2026'
NODES=['Helm','Shield','Lore','Stewards','Craft','Hands','Archive','Flow']
rows=[r for r in csv.DictReader(open(f'{D}/{stem}_block1_ensemble.csv'))]
by={}
for r in rows: by.setdefault(int(r['Year']),{})[r['Node']]=r
def juno(rs):
    C=np.array([float(r['Coherence']) for r in rs]); S=np.array([float(r['Stress']) for r in rs])
    A=np.array([float(r['Abstraction']) for r in rs]); V=np.array([float(r['Node Value']) for r in rs])
    q=(0.6*C+0.4*A)/10.0; B=np.zeros((8,8))
    for i in range(8):
        for j in range(i+1,8): B[i,j]=B[j,i]=np.sqrt(q[i]*q[j])*2.0**(-(S[i]+S[j])/10.0)
    bs=B.sum(axis=1)/7; L=np.diag(B.sum(axis=1))-B; lam2=float(np.sort(np.linalg.eigvalsh(L))[1])
    hv,av=V[NODES.index('Helm')],V[NODES.index('Archive')]
    return bs,dict(B_mean=float(bs.mean()),lam2=lam2,HA_coupling=max(0.0,1-abs(hv-av)/6),JUNO_v12=max(0.0,(0.35-bs.mean())*2),
                   V_mean=float(V.mean()),V_min=float(V.min()),sigma_V=float(V.std(ddof=0)))
def basin(vm,sv):
    if vm>12 and sv>3: return 'Praetorian/Mobilization'
    if vm>6 and sv>3: return 'Pre-Crisis Warning'
    if vm<=6 and sv>3: return 'Systemic Crisis'
    if vm<=6 and sv<=2.5: return 'Managed Decline'
    return 'Stable/Undefined'
out=[['Society','Year','B_mean','lam2','HA_coupling','JUNO_v12','V_mean','V_min','sigma_V','Tier1','Tier2','Tier3','FC2_pos','Attractor']]
node=[['Society','Year','Node','Bond_Strength_v12']]; prev=None
for y in sorted(by):
    rs=[by[y][n] for n in NODES]; bs,b=juno(rs)
    t1=b['V_min']<4.0; t2=b['JUNO_v12']>0.1; t3=prev is not None and abs(b['sigma_V']-prev)>0.5; prev=b['sigma_V']
    out.append(['Sri Lanka',y,f"{b['B_mean']:.4f}",f"{b['lam2']:.4f}",f"{b['HA_coupling']:.4f}",f"{b['JUNO_v12']:.4f}",f"{b['V_mean']:.3f}",f"{b['V_min']:.3f}",f"{b['sigma_V']:.4f}",t1,t2,t3,t1 or t2 or t3,basin(b['V_mean'],b['sigma_V'])])
    for n,v in zip(NODES,bs): node.append(['Sri Lanka',y,n,f'{v:.4f}'])
for name,data in [(f'{stem}_system_juno_v12.csv',out),(f'{stem}_bond_juno_v12.csv',node)]:
    with open(f'{D}/{name}','w',newline='') as f: csv.writer(f,lineterminator='\n').writerows(data)
print(len(out)-1,len(node)-1)
