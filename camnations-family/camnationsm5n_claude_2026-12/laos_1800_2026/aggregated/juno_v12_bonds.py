# JUNO v1.2-Final Bond Strength (cams-calc skill) from the ensemble means in block 1.
# q_i = (0.6 C_i + 0.4 A_i)/10 ; B_ij = sqrt(q_i q_j) * 2^(-(S_i+S_j)/10) ; BS_i = mean over j != i ; B_mean = mean of BS_i.
# Usage: python3 juno_v12_bonds.py   (writes laos_1800_2026_juno_v12_bonds.csv beside block 1)
import csv, math, statistics as st
B='/mnt/project-files/laos_1800_2026/aggregated'
rows=list(csv.DictReader(open(f'{B}/laos_1800_2026_block1_ensemble.csv')))
NODES=['Helm','Shield','Lore','Stewards','Craft','Hands','Archive','Flow']
by={}
for r in rows: by.setdefault(int(r['Year']),{})[r['Node']]=r
out=['Society,Year,Node,BS_v12,B_mean_v12']
for y in sorted(by):
    q={n:(0.6*float(by[y][n]['Coherence'])+0.4*float(by[y][n]['Abstraction']))/10 for n in NODES}
    s={n:float(by[y][n]['Stress']) for n in NODES}
    bs={i:st.mean(math.sqrt(q[i]*q[j])*2**(-(s[i]+s[j])/10) for j in NODES if j!=i) for i in NODES}
    bm=st.mean(bs.values())
    for n in NODES: out.append(f'Laos,{y},{n},{bs[n]:.4f},{bm:.4f}')
open(f'{B}/laos_1800_2026_juno_v12_bonds.csv','w').write('\n'.join(out)+'\n')
print(len(out)-1)
