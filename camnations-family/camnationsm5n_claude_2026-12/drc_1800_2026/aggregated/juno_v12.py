# JUNO v1.2-Final (cams-calc skill) from the ensemble-mean raw scores in Block 1.
# Writes drc_1800_2026_juno_v12_block1.csv (Node Value, Bond Strength v1.2) and
# drc_1800_2026_juno_v12_system.csv (B_mean, lam2, HA_coupling, JUNO_v12, V stats, FC2 tiers, attractor).
# Years with an NA node (1800-1871, Archive) get node rows with Bond Strength NA and no system row, as the skill says.
import csv, numpy as np
base='/mnt/project-files/drc_1800_2026/aggregated'
N=['Helm','Shield','Lore','Stewards','Craft','Hands','Archive','Flow']
rows=list(csv.DictReader(open(f'{base}/drc_1800_2026_block1_ensemble.csv')))
by={}
for r in rows: by.setdefault(int(r['Year']),{})[r['Node']]=r
o1=['Society,Year,Node,Coherence,Capacity,Stress,Abstraction,Node Value,Bond Strength']
o2=['Society,Year,B_mean,lam2,HA_coupling,JUNO_v12,V_mean,V_min,sigma_V,Tier1,Tier2,Tier3,FC2_pos,Attractor']
prev=None
for y in sorted(by):
    g=[by[y][n] for n in N]
    if any(r['Coherence']=='NA' for r in g):
        for r in g: o1.append(','.join(['Democratic Republic of the Congo',str(y),r['Node'],r['Coherence'],r['Capacity'],r['Stress'],r['Abstraction'],r['Node Value'],'NA']))
        prev=None; continue
    C,K,S,A=(np.array([float(r[k]) for r in g]) for k in ['Coherence','Capacity','Stress','Abstraction'])
    V=np.round(C+K-S+0.5*A,1); q=(0.6*C+0.4*A)/10
    Bm=np.zeros((8,8))
    for i in range(8):
        for j in range(i+1,8): Bm[i,j]=Bm[j,i]=np.sqrt(q[i]*q[j])*2**(-(S[i]+S[j])/10)
    bs=Bm.sum(1)/7
    for i,r in enumerate(g): o1.append(','.join(['Democratic Republic of the Congo',str(y),N[i],r['Coherence'],r['Capacity'],r['Stress'],r['Abstraction'],f'{V[i]:.1f}',f'{bs[i]:.4f}']))
    bmean=float(bs.mean()); L=np.diag(Bm.sum(1))-Bm; lam2=float(np.sort(np.linalg.eigvalsh(L))[1])
    ha=max(0.0,1-abs(V[0]-V[6])/6); j12=max(0.0,(0.35-bmean)*2)
    vm,vn,sg=float(V.mean()),float(V.min()),float(V.std())
    t1=vn<4; t2=j12>0.1; t3=prev is not None and abs(sg-prev)>0.5
    att=('Praetorian/Mobilization' if vm>12 and sg>3 else 'Pre-Crisis Warning' if vm>6 and sg>3 else 'Systemic Crisis' if vm<=6 and sg>3 else 'Managed Decline' if vm<=6 and sg<=2.5 else 'Stable/Undefined')
    o2.append(f'Democratic Republic of the Congo,{y},{bmean:.4f},{lam2:.4f},{ha:.4f},{j12:.4f},{vm:.3f},{vn:.3f},{sg:.4f},{t1},{t2},{t3},{t1 or t2 or t3},{att}')
    prev=sg
open(f'{base}/drc_1800_2026_juno_v12_block1.csv','w').write('\n'.join(o1)+'\n')
open(f'{base}/drc_1800_2026_juno_v12_system.csv','w').write('\n'.join(o2)+'\n')
print(len(o1)-1,len(o2)-1)
