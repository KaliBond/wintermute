#!/usr/bin/env python3
"""Reference implementation for Book IV, chapter 10 (worked synthetic calculation).
Recomputes every displayed value from raw C, K, S, A using the canonical equations in section 6.1,
writes worked_example_frozen.json, and compares against it on later runs (tolerance 1e-9).
The year-2 raw scores are those printed in section 10.3; they are synthetic, like the year-1 state.
Usage: python3 cams_worked_example.py [--freeze]"""
import json, sys, os
import numpy as np
NODES = ['Helm','Shield','Lore','Stewards','Craft','Hands','Archive','Flow']
Y1 = {'Helm':(7,6,4,6),'Shield':(6,7,5,4),'Lore':(8,4,3,8),'Stewards':(6,6,4,5),
      'Craft':(7,7,4,6),'Hands':(6,5,6,3),'Archive':(7,5,3,8),'Flow':(5,6,5,5)}
Y2 = {'Helm':(7,5,6,6),'Shield':(6,7,6,4),'Lore':(8,4,4,8),'Stewards':(6,6,5,5),
      'Craft':(7,6,5,6),'Hands':(5,5,9,3),'Archive':(7,5,4,8),'Flow':(5,5,7,5)}
TOL = 1e-9
def state(X):
    C,K,S,A = (np.array([X[n][j] for n in NODES], float) for j in range(4))
    V = C + K - S + 0.5*A
    q = (0.6*C + 0.4*A)/10
    B = np.empty((8,8))
    for i in range(8):
        for j in range(8):
            B[i,j] = 1.0 if i == j else np.sqrt(q[i]*q[j]) * 2**(-(S[i]+S[j])/10)
    iu = np.triu_indices(8, 1)
    B_eff = B[iu].mean()
    BS = B.mean(axis=1)
    L = np.diag(B.sum(axis=1)) - B
    lam2 = np.sort(np.linalg.eigvalsh(L))[1]
    li, ai, hi = NODES.index('Lore'), NODES.index('Archive'), NODES.index('Hands')
    u = np.sqrt(q) * 2**(-S/10)
    return dict(V=dict(zip(NODES, V.tolist())), q=dict(zip(NODES, q.tolist())), BS=dict(zip(NODES, BS.tolist())),
                u=dict(zip(NODES, u.tolist())),
                V_mean=V.mean(), V_min=V.min(), max_S=S.max(), B_eff=B_eff, lambda_2=lam2,
                eta_loop=BS[li]*BS[ai]/S[hi], eta_floor=min(BS[li],BS[ai])/max(S[hi],2),
                rank_one_max_residual=float(np.abs((B-np.outer(u,u))[iu]).max()),
                lambda2_bounds=[float(u.sum()*np.sort(u)[0]), float(u.sum()*np.sort(u)[1])])
s1, s2 = state(Y1), state(Y2)
dV = np.array([s2['V'][n]-s1['V'][n] for n in NODES])
flags2 = dict(dV_mean_lt_minus1=bool(dV.mean() < -1), V_min_lt_4=bool(s2['V_min'] < 4), max_S_gt_8=bool(s2['max_S'] > 8))
out = dict(year1=s1, year2=s2, transition=dict(dV=dict(zip(NODES, dV.tolist())), dV_mean=dV.mean(),
           omega_population_sd=dV.std(ddof=0), damage_locus_largest_drop=NODES[int(dV.argmin())], flags_year2=flags2))
here = os.path.dirname(os.path.abspath(__file__)); fz = os.path.join(here, 'worked_example_frozen.json')
if '--freeze' in sys.argv or not os.path.exists(fz):
    json.dump(out, open(fz,'w'), indent=2); print('frozen ->', fz)
else:
    ref = json.load(open(fz))
    def walk(a, b, p=''):
        if isinstance(a, dict): [walk(a[k], b[k], p+'/'+k) for k in a]
        elif isinstance(a, list): [walk(x, y, p) for x, y in zip(a, b)]
        elif isinstance(a, (int,float)) and not isinstance(a,bool): assert abs(a-b) <= TOL, (p, a, b)
        else: assert a == b, (p, a, b)
    walk(out, ref); print('all values match frozen JSON within', TOL)
for k in ['V_mean','V_min','B_eff','lambda_2','eta_loop','eta_floor']: print(f'{k:10s} {s1[k]:.6f}')
print('BS', {n: round(v,6) for n,v in s1['BS'].items()})
print('dV_mean', round(dV.mean(),6), 'omega', round(dV.std(ddof=0),6), 'year2 V_min', s2['V_min'], 'max_S', s2['max_S'], flags2)
print('year2 V', s2['V']); print('rank-one residual', s1['rank_one_max_residual'], 'lambda2 bounds', s1['lambda2_bounds'])
print('year2: B_eff %.6f lambda_2 %.6f bounds %s' % (s2['B_eff'], s2['lambda_2'], s2['lambda2_bounds']))
