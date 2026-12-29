# JUNO v1.2-Final Bond Strength and system diagnostics for Chad 1800-2026, from the ensemble-mean C, K, S, A.
# Same equations as analysis/bound_panel_10_1976_2026/build_panel.py (juno, basin). Raw scores are not changed.
# The Bond Strength column in the block 1 / ENS file keeps the family's older product formula, for comparison with
# the other camnationsm5n_claude_2026-12 runs; use this file for JUNO v1.2 work.
# Years with an NA node (Archive in 1820-1822, 1825-1828 and 1832-1834) get node rows with Bond Strength NA and no system row.
# Usage: python3 juno_v12.py ENS.csv ENV.csv OUT_nodes.csv OUT_system.csv
import csv, sys
import numpy as np
NODES = ['Helm', 'Shield', 'Lore', 'Stewards', 'Craft', 'Hands', 'Archive', 'Flow']
def juno(rows):
    C, K, S, A, V = (np.array([r[k] for r in rows]) for k in 'CKSAV')
    q = (0.6 * C + 0.4 * A) / 10.0
    B = np.zeros((8, 8))
    for i in range(8):
        for j in range(i + 1, 8):
            B[i, j] = B[j, i] = np.sqrt(q[i] * q[j]) * 2.0 ** (-(S[i] + S[j]) / 10.0)
    bs = B.sum(axis=1) / 7
    L = np.diag(B.sum(axis=1)) - B
    lam2 = float(np.sort(np.linalg.eigvalsh(L))[1])
    hv, av = V[NODES.index('Helm')], V[NODES.index('Archive')]
    return bs, dict(B_mean=float(bs.mean()), lam2=lam2, HA_coupling=max(0.0, 1 - abs(hv - av) / 6),
                    JUNO_v12=max(0.0, (0.35 - bs.mean()) * 2), V_mean=float(V.mean()), V_min=float(V.min()),
                    sigma_V=float(V.std(ddof=0)))
def basin(vm, sv):
    if vm > 12 and sv > 3: return 'Praetorian/Mobilization'
    if vm > 6 and sv > 3: return 'Pre-Crisis Warning'
    if vm <= 6 and sv > 3: return 'Systemic Crisis'
    if vm <= 6 and sv <= 2.5: return 'Managed Decline'
    return 'Stable/Undefined'
ens, env, out_n, out_s = sys.argv[1:5]
data = {}
soc = None
for r in csv.DictReader(open(ens, encoding='utf-8')):
    if r['Society'].startswith('#'): continue
    soc = r['Society']
    if r['Node Value'] == 'NA':
        data[(int(r['Year']), r['Node'])] = None; continue
    data[(int(r['Year']), r['Node'])] = dict(C=float(r['Coherence']), K=float(r['Capacity']), S=float(r['Stress']),
                                            A=float(r['Abstraction']), V=float(r['Node Value']))
vr = {}
for r in csv.DictReader(open(env, encoding='utf-8')):
    if r['Society'].startswith('#'): continue
    vr[(int(r['Year']), r['Node'])] = None if r['V_range'] == 'NA' else float(r['V_range'])
years = sorted({y for y, _ in data})
N = [['Society', 'Year', 'Node', 'Node Value', 'Bond Strength JUNO v1.2']]
SY = [['Society', 'Year', 'B_mean', 'lam2', 'HA_coupling', 'JUNO_v12', 'V_mean', 'V_min', 'sigma_V',
       'Tier1', 'Tier2', 'Tier3', 'FC2_pos', 'Attractor', 'V_range_mean']]
prev = None
for y in years:
    rows = [data[(y, n)] for n in NODES]
    if any(rw is None for rw in rows):
        for n, rw in zip(NODES, rows): N.append([soc, y, n, 'NA' if rw is None else f"{rw['V']:.1f}", 'NA'])
        prev = None
        continue
    bs, b = juno(rows)
    for n, rw, x in zip(NODES, rows, bs): N.append([soc, y, n, f"{rw['V']:.1f}", f"{x:.4f}"])
    t1 = b['V_min'] < 4.0; t2 = b['JUNO_v12'] > 0.1; t3 = prev is not None and abs(b['sigma_V'] - prev) > 0.5
    prev = b['sigma_V']
    SY.append([soc, y, f"{b['B_mean']:.4f}", f"{b['lam2']:.4f}", f"{b['HA_coupling']:.4f}", f"{b['JUNO_v12']:.4f}",
               f"{b['V_mean']:.3f}", f"{b['V_min']:.3f}", f"{b['sigma_V']:.4f}", t1, t2, t3, t1 or t2 or t3,
               basin(b['V_mean'], b['sigma_V']), f"{np.mean([vr[(y, n)] for n in NODES]):.3f}"])
csv.writer(open(out_n, 'w', newline=''), lineterminator='\n').writerows(N)
csv.writer(open(out_s, 'w', newline=''), lineterminator='\n').writerows(SY)
print(len(N) - 1, len(SY) - 1)
