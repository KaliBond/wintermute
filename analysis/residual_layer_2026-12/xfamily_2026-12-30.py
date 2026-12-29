#!/usr/bin/env python3
"""
Cross-family check, 2026-12-30. Do the architecture findings survive a
model-family change? Kimi-scored Germany 1980-2026 and USA 2000-2010 vs
Claude m5n records, KaliBond/wintermute commit 3cde02029b5b.

Sections: 0 bond-drift check (mandatory); 1 cross-family agreement;
2 modularity rank; 3 Germany coherence residual; 4 transfer of
Claude-trained AB-002 weights (M2/M3) onto Kimi-scored records.

Expected values (run 2026-12-30):
  0. Germany kimi stored V drift max 2.20 mean 0.898; USA kimi exact.
  1. Germany levels corr 0.40-0.76 (Hands -0.375); changes 0.07-0.50;
     system mean dV +0.461; unison: Claude +0.251 Kimi +0.976.
  2. modularity rank: Kimi Germany 25/35, USA 26/35; Claude controls 1/35.
  3. Germany C residual: Claude +0.087, Kimi -0.091 (same window).
  4. MSE reduction (M3 vs M2, change space): Germany Kimi +43.2% (control
     +18.0%); USA Kimi +30.5% (control +28.7%).
numpy + pandas only. Run from a folder containing the CSVs, or let it fetch.
"""
import os, subprocess
import numpy as np, pandas as pd
from itertools import combinations

BASE = 'https://raw.githubusercontent.com/KaliBond/wintermute/3cde02029b5bcff5e4d5d2cba51bb244c9a1abef'
FILES = {'Germany_ENS_1980_2026_kimi.csv': 'cleaned_datasets',
         'USA_ENS_2000_2010_kimi.csv': 'cleaned_datasets',
         'Germany_ENS_1800_2026_claude_m5n.csv': 'cleaned_datasets',
         'USA_ENS_1800_2026_claude_m5n.csv': 'cleaned_datasets',
         'CAMS_panel10_1976_2026_ENS.csv': 'analysis/bound_panel_10_1976_2026',
         'run_ab002.py': 'analysis/ab002_functional_reconstruction_2026-12/protocol/analysis'}
for f, d in FILES.items():
    if not os.path.exists(f):
        subprocess.run(['curl', '-sf', '-O', f'{BASE}/{d}/{f}'], check=True)

import importlib.util, sys
spec = importlib.util.spec_from_file_location('ab', 'run_ab002.py')
ab = importlib.util.module_from_spec(spec); sys.modules['ab'] = ab; spec.loader.exec_module(ab)
NODES = ab.NODES
TRI = np.triu_indices(8, 1)

def load(p):
    d = pd.read_csv(p, comment='#', low_memory=False).dropna(subset=['Year'])
    d['Year'] = d['Year'].astype(int); return d

def tensor(df, y0, y1):
    C = np.full((y1-y0+1, 8, 4), np.nan)
    for j, n in enumerate(NODES):
        dn = df[df['Node'] == n].set_index('Year').sort_index()
        for y in range(y0, y1+1):
            if y in dn.index:
                r = dn.loc[y]
                C[y-y0, j] = [r['Coherence'], r['Capacity'], r['Stress'], r['Abstraction']]
    return C

def V_of(C): return C[:,:,0] + C[:,:,1] - C[:,:,2] + 0.5*C[:,:,3]

print('0. drift check (stored V vs canonical recompute):')
for f, col in [('Germany_ENS_1980_2026_kimi.csv', 'Node_Value'), ('USA_ENS_2000_2010_kimi.csv', 'Node Value')]:
    d = load(f)
    v = d['Coherence'] + d['Capacity'] - d['Stress'] + 0.5*d['Abstraction']
    dev = (v - d[col]).abs()
    print(f'   {f}: max {dev.max():.2f} mean {dev.mean():.3f}')

gV_k = V_of(tensor(load('Germany_ENS_1980_2026_kimi.csv'), 1980, 2026))
gV_c = V_of(tensor(load('Germany_ENS_1800_2026_claude_m5n.csv'), 1980, 2026))
uV_k = V_of(tensor(load('USA_ENS_2000_2010_kimi.csv'), 2000, 2010))
uV_c = V_of(tensor(load('USA_ENS_1800_2026_claude_m5n.csv'), 2000, 2010))

print('\n1. cross-family agreement, Germany 1980-2026 (per node: levels | changes):')
for j, n in enumerate(NODES):
    print(f'   {n:>9}: {np.corrcoef(gV_k[:,j], gV_c[:,j])[0,1]:+.3f} | '
          f'{np.corrcoef(np.diff(gV_k[:,j]), np.diff(gV_c[:,j]))[0,1]:+.3f}')
print('   system mean dV corr: %+.3f' % np.corrcoef(np.diff(gV_k,1,0).mean(1), np.diff(gV_c,1,0).mean(1))[0,1])
for lab, V in [('Germany Claude', gV_c), ('Germany Kimi', gV_k), ('USA Claude', uV_c), ('USA Kimi', uV_k)]:
    print(f'   unison (mean pairwise dV corr) {lab}: {np.corrcoef(np.diff(V,1,0).T)[TRI].mean():+.3f}')

print('\n2. modularity (user split rank of 35):')
GROUP_A = ['Helm','Shield','Lore','Archive']
splits = [s for s in combinations(range(8), 4) if 0 in s]
uix = splits.index(tuple(NODES.index(n) for n in GROUP_A))
def mod_rank(V):
    C = np.corrcoef(np.diff(V, axis=0).T)
    def score(sp):
        a = list(sp); b = [i for i in range(8) if i not in a]
        w = [C[i,j] for i,j in combinations(a,2)] + [C[i,j] for i,j in combinations(b,2)]
        x = [C[i,j] for i in a for j in b]
        return np.mean(w) - np.mean(x)
    sc = [score(sp) for sp in splits]
    return int((np.array(sc) > sc[uix]).sum()) + 1, sc[uix]
for lab, V in [('Germany Kimi', gV_k), ('Germany Claude', gV_c), ('USA Kimi', uV_k), ('USA Claude', uV_c)]:
    r, s = mod_rank(V)
    print(f'   {lab}: rank {r}/35 (score {s:+.3f})')

print('\n3. Germany coherence residual, 1980-2026:')
def resid_mpc_dim(C4, dim):
    D = np.diff(C4[:, :, dim], axis=0).T
    sd = D.std(1, keepdims=True); sd[sd == 0] = 1
    Z = (D - D.mean(1, keepdims=True)) / sd
    Z += 1e-9 * np.random.default_rng(1).standard_normal(Z.shape)
    U, S, Vt = np.linalg.svd(Z, full_matrices=False)
    w = U[:, 0]
    if w.sum() < 0: w = -w
    E = Z - np.outer(w, w @ Z)
    return float(np.corrcoef(E)[TRI].mean())
gC_k = tensor(load('Germany_ENS_1980_2026_kimi.csv'), 1980, 2026)
gC_c = tensor(load('Germany_ENS_1800_2026_claude_m5n.csv'), 1980, 2026)
print(f'   Claude {resid_mpc_dim(gC_c, 0):+.3f} | Kimi {resid_mpc_dim(gC_k, 0):+.3f}')

print('\n4. transfer: Claude-ten AB-002 weights applied to Kimi-scored records:')
socs10, V10 = ab.load_panel('CAMS_panel10_1976_2026_ENS.csv')
def transfer_to(Vtarget, anchors, label):
    Ctr = ab.cells(10)
    out = []
    for b, a in enumerate(anchors):
        for h in range(1, 11):
            if a + h < Vtarget.shape[0]: out.append((0, b, a+h, h))
    Cte = np.array(out, int); Vte3 = Vtarget[None, :, :]
    mse = {'M2': [], 'M3': []}
    for p in range(8):
        for m in ['M2', 'M3']:
            Xtr, ytr, _ = ab.design(m, V10, Ctr, p)
            ab.BLOCK_ANCHORS = list(anchors)
            Xte, yte, _ = ab.design(m, Vte3, Cte, p)
            ab.BLOCK_ANCHORS = [0, 10, 20, 30, 40]
            g = Ctr[:, 0]; sse = np.zeros(len(ab.ALPHAS))
            for gv in np.unique(g):
                itr, iva = g != gv, g == gv
                P = ab.ridge_path(Xtr[itr], ytr[itr], Xtr[iva], ab.ALPHAS)
                sse += ((P - ytr[iva][None, :])**2).sum(1)
            al = ab.ALPHAS[int(np.argmin(sse))]
            pred = ab.ridge_path(Xtr, ytr, Xte, [al])[0]
            mse[m].extend((pred - yte)**2)
    r2, r3 = np.sqrt(np.mean(mse['M2'])), np.sqrt(np.mean(mse['M3']))
    print(f'   {label}: M2 {r2:.2f} M3 {r3:.2f} MSE reduction {100*(1-np.mean(mse["M3"])/np.mean(mse["M2"])):+.1f}%')
transfer_to(gV_k, [6, 16, 26, 36], 'Germany Kimi 1980-2026')
transfer_to(gV_c, [6, 16, 26, 36], 'Germany Claude (control)')
transfer_to(uV_k, [0], 'USA Kimi 2000-2010 (thin)')
transfer_to(uV_c, [0], 'USA Claude (control)')
