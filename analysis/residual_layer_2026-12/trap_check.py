#!/usr/bin/env python3
# Test the correction to the residual-layer claim:
# does PC1 removal on one-factor-plus-noise panels mechanically produce
# residual mean pairwise corr ~ -1/7? And the modularity ranking under
# the same one-factor null.
from panel_paths import ens_path
import numpy as np, pandas as pd
from itertools import combinations
from scipy.stats import spearmanr

rng = np.random.default_rng(99)
NODES = ['Helm','Shield','Lore','Stewards','Craft','Hands','Archive','Flow']

def resid_mpc(D):  # D: 8 x T changes
    sd = D.std(1, keepdims=True); sd[sd == 0] = 1
    Z = (D - D.mean(1, keepdims=True)) / sd
    U, S, Vt = np.linalg.svd(Z, full_matrices=False)
    w = U[:, 0]
    if w.sum() < 0: w = -w
    E = Z - np.outer(w, w @ Z)
    Cr = np.corrcoef(E)
    return float(Cr[np.triu_indices(8, 1)].mean()), float(S[0]**2/(S**2).sum())

# --- 1. one-factor + independent noise, NO compensation mechanism ---
def synth(mode_sd=0.6, idio_sd=0.5, lo=0.3, hi=1.0, T=50, rng=rng):
    m = rng.normal(0, mode_sd, T)
    lam = rng.uniform(lo, hi, 8)
    D = np.outer(lam, m) + rng.normal(0, idio_sd, (8, T))   # changes directly
    return D

res, pc1s = [], []
for _ in range(10000):
    D = synth()
    r, p1 = resid_mpc(D)
    res.append(r); pc1s.append(p1)
res = np.array(res); pc1s = np.array(pc1s)
print('one-factor null: median resid mpc = %.4f  (5-95 pct: %.4f to %.4f)' %
      (np.median(res), *np.percentile(res, [5, 95])))
print('PC1 share in null panels: median %.3f' % np.median(pc1s))
# CAMS observed: range -0.105 (Australia) .. -0.143, Germany C-only +0.236
print('P(null >= -0.105 [Australia]) = %.4f' % (res >= -0.105).mean())
print('P(null >= +0.236 [Germany C]) = %.4f' % (res >= 0.236).mean())

# mode strength vs residual mpc in the null (does the null reproduce the ordering?)
lo_mode = res[pc1s < 0.4]
print('null resid mpc when PC1<0.4: median %.4f, P(>= -0.105) = %.4f' %
      (np.median(lo_mode), (lo_mode >= -0.105).mean()))

# --- 2. modularity: user's split vs 35 equal splits, real data + null ---
GROUP_A = ['Helm','Shield','Lore','Archive']
def split_score(C, split):
    a = list(split); b = [i for i in range(8) if i not in a]
    within = [C[i,j] for i,j in combinations(a,2)] + [C[i,j] for i,j in combinations(b,2)]
    cross = [C[i,j] for i in a for j in b]
    return np.mean(within) - np.mean(cross)
splits = list(combinations(range(8), 4))
splits = [s for s in splits if 0 in s]          # 35 unique bipartitions
user_idx = splits.index(tuple(NODES.index(n) for n in GROUP_A))

P10 = ['USA','China','Vietnam','Australia','Russia','Germany','Egypt','SouthAfrica','Iran','Turkiye']
NEW = ['Ethiopia','Libya','Tunisia','Sudan','Guinea','Nigeria','Chad','DRC','Kenya','Morocco',
       'Ghana','Senegal','Greece','Gambia','Laos','SriLanka','Burma']
DIMS = ['Coherence','Capacity','Stress','Abstraction']
def load(p):
    d = pd.read_csv(p, comment='#', low_memory=False).dropna(subset=['Year'])
    d['Year'] = d['Year'].astype(int); return d
def get_V(df, y0=1976, y1=2026):
    years = np.sort(df['Year'].unique()); yidx = {y:i for i,y in enumerate(years)}
    X = np.full((8, len(years), 4), np.nan)
    for ni, n in enumerate(NODES):
        sub = df[df['Node']==n].set_index('Year')
        for y, row in sub.iterrows(): X[ni, yidx[y], :] = [row[c] for c in DIMS]
    ok = ~np.isnan(X).any(axis=(0,2)); y, X = years[ok], X[:, ok, :]
    m = (y >= y0) & (y <= y1)
    return X[:,m,0] + X[:,m,1] - X[:,m,2] + 0.5*X[:,m,3]

ranks, scores_real = [], []
for s in P10 + NEW:
    V = get_V(load(ens_path(s)))
    C = np.corrcoef(np.diff(V, axis=1))
    sc = [split_score(C, sp) for sp in splits]
    r = int((np.array(sc) > sc[user_idx]).sum()) + 1
    ranks.append(r); scores_real.append(sc[user_idx])
ranks = np.array(ranks)
print('\nreal data: user split ranks 1st in %d/27 societies; median rank %.1f' %
      ((ranks == 1).sum(), np.median(ranks)))
print('within-minus-cross score: min %.3f (positive everywhere: %s)' %
      (min(scores_real), all(x > 0 for x in scores_real)))

# one-factor null for the modularity rank
null_first = []
for _ in range(2000):
    D = synth()
    sd = D.std(1, keepdims=True)
    C = np.corrcoef(D)
    sc = [split_score(C, sp) for sp in splits]
    null_first.append(int((np.array(sc) > sc[user_idx]).sum()) + 1)
null_first = np.array(null_first)
print('one-factor null: user split ranks 1st in %.1f%% of synthetic societies; median rank %.1f'
      % (100*(null_first == 1).mean(), np.median(null_first)))
