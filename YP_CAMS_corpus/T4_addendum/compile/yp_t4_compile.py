#!/usr/bin/env python3
"""YP CAMS-PARTY T4 central compile (Reportmister). Scorers supply raw C/K/S/A only; everything here is computed centrally.

Canonical CAMS v1.0-Final operators, as in technical_guide/worked_example/cams_worked_example.py (KaliBond/wintermute):
  V = C + K - S + 0.5*A
  q_i = (0.6*C_i + 0.4*A_i)/10 ; B_ij = sqrt(q_i*q_j) * 2**(-(S_i+S_j)/10), B_ii = 1
  B_eff = mean of upper-triangle B ; BS_i = mean of row i of B ; lambda2 = 2nd smallest eigenvalue of Laplacian diag(rowsum B) - B
  eta_floor = min(BS_Lore, BS_Archive) / max(S_Hands, 2) ; B_HelmArchive = B[Helm, Archive]
  sigma_V = sample SD (ddof=1) of the eight node V values (matches the published T0-T3 file)
Aggregation as published for T0-T3: per-cell ensemble mean over available runs (pairwise availability; NA excluded), sample SD, n.
Node operators are applied to the ensemble means.

Usage:
  python3 yp_t4_compile.py --selftest REF_DIR      (REF_DIR holds the published YP_CAMS_Block1_ensemble.csv and YP_CAMS_system_metrics.csv)
  python3 yp_t4_compile.py --runs R1.csv R2.csv R3.csv --ref REF_DIR --out OUT_DIR
"""
import csv, sys, os, argparse, statistics
import numpy as np

NODES = ['Helm','Shield','Lore','Stewards','Craft','Hands','Archive','Flow']
DIMS = ['Coherence','Capacity','Stress','Abstraction']
SOCIETY = 'YourParty_UK'
TP = 'T4'

def metrics(C, K, S, A):
    C, K, S, A = (np.array(x, float) for x in (C, K, S, A))
    V = C + K - S + 0.5*A
    q = (0.6*C + 0.4*A)/10
    B = np.empty((8, 8))
    for i in range(8):
        for j in range(8):
            B[i, j] = 1.0 if i == j else np.sqrt(q[i]*q[j]) * 2**(-(S[i]+S[j])/10)
    iu = np.triu_indices(8, 1)
    BS = B.mean(axis=1)
    L = np.diag(B.sum(axis=1)) - B
    lam2 = np.sort(np.linalg.eigvalsh(L))[1]
    li, ai, hi, he = (NODES.index(n) for n in ('Lore', 'Archive', 'Hands', 'Helm'))
    return dict(V=V, V_mean=V.mean(), V_min=V.min(), V_min_node=NODES[int(V.argmin())], sigma_V=V.std(ddof=1),
                max_S=S.max(), max_S_node=NODES[int(S.argmax())], B_eff=B[iu].mean(), lambda2=lam2,
                eta_floor=min(BS[li], BS[ai])/max(S[hi], 2), B_HelmArchive=B[he, ai])

def load_ref(ref):
    ens = list(csv.DictReader(open(os.path.join(ref, 'YP_CAMS_Block1_ensemble.csv'))))
    sysm = {r['Timepoint']: r for r in csv.DictReader(open(os.path.join(ref, 'YP_CAMS_system_metrics.csv')))}
    return ens, sysm

def selftest(ref):
    ens, sysm = load_ref(ref)
    worst = 0.0
    for tp in sorted(sysm):
        g = {r['Node']: r for r in ens if r['Timepoint'] == tp}
        m = metrics(*[[float(g[n][d + '_mean']) for n in NODES] for d in DIMS])
        for k in ['V_mean', 'V_min', 'sigma_V', 'max_S', 'B_eff', 'lambda2', 'eta_floor', 'B_HelmArchive']:
            dev = abs(float(m[k]) - float(sysm[tp][k]))
            worst = max(worst, dev)
            if dev > 6e-4:
                print('MISMATCH', tp, k, m[k], sysm[tp][k]); return 1
        for n in NODES:
            dev = abs(float(m['V'][NODES.index(n)]) - float(g[n]['V_ensemble']))
            worst = max(worst, dev)
        assert m['V_min_node'] == sysm[tp]['V_min_node'] and m['max_S_node'] == sysm[tp]['max_S_node'], tp
    print('selftest OK: T0-T3 published metrics reproduced from published ensemble means; max abs deviation %.2e (published files are rounded to 4-5 dp)' % worst)
    return 0

def read_run(path):
    lines = [l.rstrip('\n').rstrip('\r') for l in open(path, encoding='utf-8-sig') if l.strip()]
    if not lines[0].startswith('#STAMP,'):
        raise SystemExit(path + ': first line must be the #STAMP line')
    stamp = lines[0].split(',')
    if len(stamp) != 6 or stamp[4] != 'KSCORESv1':
        raise SystemExit(path + ': stamp must be #STAMP,run,model_id,model_family,KSCORESv1,YYYY-MM-DD')
    if lines[1] != 'Society,Year,Node,Coherence,Capacity,Stress,Abstraction':
        raise SystemExit(path + ': second line must be the exact KSCORESv1 header')
    rows = list(csv.reader(lines[2:]))
    if [r[2] for r in rows] != NODES:
        raise SystemExit(path + ': need exactly eight rows ordered ' + ','.join(NODES))
    out = {}
    for r in rows:
        if len(r) != 7 or r[0] != SOCIETY or r[1] != TP:
            raise SystemExit(path + ': bad row ' + ','.join(r) + ' (expect Society=%s, Year=%s, 7 columns)' % (SOCIETY, TP))
        vals = []
        for v in r[3:]:
            if v == 'NA':
                vals.append(None)
            elif v.isdigit() and 1 <= int(v) <= 10:
                vals.append(int(v))
            else:
                raise SystemExit(path + ': score must be integer 1-10 or NA, got ' + repr(v))
        out[r[2]] = vals
    return stamp, out

def compile_runs(paths, ref, outdir):
    os.makedirs(outdir, exist_ok=True)
    ens, sysm = load_ref(ref)
    runs = [read_run(p) for p in paths]
    ids = [s[1] for s, _ in runs]
    if len(set(ids)) != len(ids):
        raise SystemExit('duplicate run ids in stamps: %s (registry-correct and disclose before compiling)' % ids)
    with open(os.path.join(outdir, 'YP_CAMS_T4_Block0_runs.csv'), 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['Society', 'Year', 'Node'] + DIMS + ['Run', 'Stamp'])
        for (stamp, d), p in zip(runs, paths):
            for n in NODES:
                w.writerow([SOCIETY, TP, n] + ['NA' if v is None else v for v in d[n]] + [stamp[1], ','.join(stamp)])
    means = {d: [] for d in DIMS}
    rows = []
    for n in NODES:
        row = [SOCIETY, TP, n]
        cell = []
        for j, d in enumerate(DIMS):
            xs = [r[1][n][j] for r in runs if r[1][n][j] is not None]
            if not xs:
                raise SystemExit('cell %s %s is NA in every run: needs Kari\'s ruling before a V can be computed' % (n, d))
            mu = statistics.fmean(xs); sd = statistics.stdev(xs) if len(xs) > 1 else float('nan')
            means[d].append(mu); cell += [round(mu, 4), round(sd, 4), len(xs)]
        rows.append((row, cell))
    m = metrics(*[means[d] for d in DIMS])
    hdr = ['Society', 'Timepoint', 'Node', 'V_ensemble'] + [f'{d}_{s}' for d in DIMS for s in ('mean', 'sd', 'n')]
    with open(os.path.join(outdir, 'YP_CAMS_T4_Block1_ensemble.csv'), 'w', newline='') as f:
        w = csv.writer(f); w.writerow(hdr)
        for i, (row, cell) in enumerate(rows):
            w.writerow(row + [round(float(m['V'][i]), 4)] + cell)
    t3 = sysm['T3']
    dV = float(m['V_mean']) - float(t3['V_mean'])
    with open(os.path.join(outdir, 'YP_CAMS_T4_system_metrics.csv'), 'w', newline='') as f:
        w = csv.writer(f); w.writerow(list(t3.keys()))
        w.writerow([SOCIETY, TP, round(float(m['V_mean']), 4), round(dV, 4), round(float(m['V_min']), 4), m['V_min_node'], round(float(m['sigma_V']), 4),
                    round(float(m['max_S']), 4), m['max_S_node'], round(float(m['B_eff']), 4), round(float(m['lambda2']), 4), round(float(m['eta_floor']), 5), round(float(m['B_HelmArchive']), 4)])
    t3V = {r['Node']: float(r['V_ensemble']) for r in ens if r['Timepoint'] == 'T3'}
    with open(os.path.join(outdir, 'YP_CAMS_T3_to_T4_node_deltas.csv'), 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['Node', 'V_T3', 'V_T4', 'dV'])
        for i, n in enumerate(NODES):
            w.writerow([n, t3V[n], round(float(m['V'][i]), 4), round(float(m['V'][i]) - t3V[n], 4)])
    flags = dict(dV_mean_lt_minus1=dV < -1, V_min_lt_4=float(m['V_min']) < 4, max_S_gt_8=float(m['max_S']) > 8)
    na_cells = [(n, d) for n in NODES for j, d in enumerate(DIMS) if any(r[1][n][j] is None for r in runs)]
    print('runs:', ids); print('T4 V_mean %.4f (T3 %.4f, dV %+.4f)' % (m['V_mean'], float(t3['V_mean']), dV))
    print('flags (descriptive conventions):', flags); print('cells with at least one NA:', na_cells)
    return 0

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--selftest'); ap.add_argument('--runs', nargs='+'); ap.add_argument('--ref'); ap.add_argument('--out')
    a = ap.parse_args()
    if a.selftest: sys.exit(selftest(a.selftest))
    if a.runs and a.ref and a.out: sys.exit(compile_runs(a.runs, a.ref, a.out))
    ap.print_help(); sys.exit(2)
