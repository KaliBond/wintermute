# JUNO v1.2-Final Bond Strength and system diagnostics for Algeria 1800-2025, from the ensemble-mean C, K, S, A.
# (The Ghana 1800-2026 script, with NA handling added: where a node is NA in the ensemble, bonds, lam2 and the
# system means are taken over the nodes that have values, and the NA node's row is NA.)
# Same equations as analysis/bound_panel_10_1976_2026/build_panel.py (juno, basin). Raw scores are not changed.
# The Bond Strength column in the block 1 / ENS file keeps the family's older product formula, for comparison with
# the other camnationsm5n_claude_2026-12 runs; use this file for JUNO v1.2 work.
# Usage: python3 juno_v12.py ENS.csv ENV.csv OUT_nodes.csv OUT_system.csv
import csv, sys
import numpy as np
NODES = ['Helm', 'Shield', 'Lore', 'Stewards', 'Craft', 'Hands', 'Archive', 'Flow']
def juno(rows, names):
    C, K, S, A, V = (np.array([r[k] for r in rows]) for k in 'CKSAV')
    m = len(rows)
    q = (0.6 * C + 0.4 * A) / 10.0
    B = np.zeros((m, m))
    for i in range(m):
        for j in range(i + 1, m):
            B[i, j] = B[j, i] = np.sqrt(q[i] * q[j]) * 2.0 ** (-(S[i] + S[j]) / 10.0)
    bs = B.sum(axis=1) / (m - 1)
    L = np.diag(B.sum(axis=1)) - B
    lam2 = float(np.sort(np.linalg.eigvalsh(L))[1])
    hv, av = V[names.index('Helm')], V[names.index('Archive')]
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
    if 'NA' in (r['Coherence'], r['Capacity'], r['Stress'], r['Abstraction'], r['Node Value']): continue
    data[(int(r['Year']), r['Node'])] = dict(C=float(r['Coherence']), K=float(r['Capacity']), S=float(r['Stress']),
                                            A=float(r['Abstraction']), V=float(r['Node Value']))
vr = {}
for r in csv.DictReader(open(env, encoding='utf-8')):
    if r['Society'].startswith('#'): continue
    if r['V_range'] != 'NA': vr[(int(r['Year']), r['Node'])] = float(r['V_range'])
years = sorted({y for y, _ in data})
assert years == list(range(years[0], years[-1] + 1))
N = [['Society', 'Year', 'Node', 'Node Value', 'Bond Strength JUNO v1.2']]
SY = [['Society', 'Year', 'B_mean', 'lam2', 'HA_coupling', 'JUNO_v12', 'V_mean', 'V_min', 'sigma_V',
       'Tier1', 'Tier2', 'Tier3', 'FC2_pos', 'Attractor', 'V_range_mean']]
prev = None
for y in years:
    names = [n for n in NODES if (y, n) in data]
    rows = [data[(y, n)] for n in names]
    bs, b = juno(rows, names)
    bsd = dict(zip(names, bs))
    for n in NODES:
        if n in bsd: N.append([soc, y, n, f"{data[(y, n)]['V']:.1f}", f"{bsd[n]:.4f}"])
        else: N.append([soc, y, n, 'NA', 'NA'])
    t1 = b['V_min'] < 4.0; t2 = b['JUNO_v12'] > 0.1; t3 = prev is not None and abs(b['sigma_V'] - prev) > 0.5
    prev = b['sigma_V']
    SY.append([soc, y, f"{b['B_mean']:.4f}", f"{b['lam2']:.4f}", f"{b['HA_coupling']:.4f}", f"{b['JUNO_v12']:.4f}",
               f"{b['V_mean']:.3f}", f"{b['V_min']:.3f}", f"{b['sigma_V']:.4f}", t1, t2, t3, t1 or t2 or t3,
               basin(b['V_mean'], b['sigma_V']), f"{np.mean([vr[(y, n)] for n in NODES if (y, n) in vr]):.3f}"])
csv.writer(open(out_n, 'w', newline=''), lineterminator='\n').writerows(N)
csv.writer(open(out_s, 'w', newline=''), lineterminator='\n').writerows(SY)
print(len(N) - 1, len(SY) - 1)
