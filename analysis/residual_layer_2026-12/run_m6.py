#!/usr/bin/env python3
# M6 decomposition: is the AB-002 name effect just loading recovery?
# M6 = M1 + loading-weighted collective change (predictor loadings on PC1 of
# the society's dV panel, computed from visible years only).
# M6b = M1 + plain mean + loading-weighted mean.
# Panel: bound ten, 1976-2026. LOSO. M5 averaged over 50 seeds.
import numpy as np, pandas as pd, importlib.util, sys

spec = importlib.util.spec_from_file_location('ab', '/tmp/cams_new/run_ab002.py')
ab = importlib.util.module_from_spec(spec); sys.modules['ab'] = ab; spec.loader.exec_module(ab)

socs, V = ab.load_panel('/tmp/cams_new/CAMS_panel10_1976_2026_ENS.csv')
nsoc = len(socs)
C = ab.cells(nsoc)
rng = np.random.default_rng(ab.MASTER_SEED)
NSEEDS = 50
perms = np.array([[[rng.permutation(7) for _ in ab.BLOCK_ANCHORS] for _ in range(nsoc)]
                  for _ in range(NSEEDS)])

def block_loadings(Vs, anchor):
    """PC1 loadings of the 8 nodes' dV over visible years of one society."""
    hidden = set(range(anchor + 1, anchor + 11))
    dV = np.diff(Vs, axis=0)                      # 50 x 8, dV[t] = V[t+1]-V[t]
    keep = [t for t in range(dV.shape[0]) if t not in hidden and (t + 1) not in hidden]
    D = dV[keep]
    sd = D.std(0); sd[sd == 0] = 1
    Z = (D - D.mean(0)) / sd
    U, S, Vt = np.linalg.svd(Z, full_matrices=False)
    w = Vt[0]                                      # right singular vector: node loadings
    if w.sum() < 0: w = -w
    return w                                       # 8 loadings

# loadings per society-block
LAM = np.zeros((nsoc, len(ab.BLOCK_ANCHORS), 8))
for s in range(nsoc):
    for b, a in enumerate(ab.BLOCK_ANCHORS):
        LAM[s, b] = block_loadings(V[s], a)

def design_m6(V, C, p, both=False):
    Xo, y, Va = ab.own_features(V, C, p)
    D = ab.others_delta(V, C, p)                    # rows x 7, canonical order
    q = [j for j in range(8) if j != p]
    lam = LAM[C[:, 0], C[:, 1]][:, q]               # predictor loadings per row
    wsum = lam.sum(1)
    wsum[np.abs(wsum) < 1e-9] = 1.0
    wm = (D * lam).sum(1) / wsum
    if both:
        X = np.column_stack([Xo, D.mean(1), wm])
    else:
        X = np.column_stack([Xo, wm])
    return X, y, Va

folds = [C[:, 0] == s for s in range(nsoc)]
groups = C[:, 0]
rows = []
for p in range(8):
    yfull = V[C[:, 0], C[:, 2], p]
    preds = {m: np.full(len(C), np.nan) for m in ['M1','M2','M3','M6','M6b']}
    se5 = np.zeros(len(C)); pr5 = np.zeros(len(C))
    D = {m: ab.design(m, V, C, p) for m in ['M1','M2','M3']}
    D['M6'] = design_m6(V, C, p)
    D['M6b'] = design_m6(V, C, p, both=True)
    D5 = [ab.design('M5', V, C, p, perm=perms[r]) for r in range(NSEEDS)]
    for f in folds:
        tr, te = ~f, f
        for m in ['M1','M2','M3','M6','M6b']:
            X, y, Va = D[m]
            pred, _ = ab.fit_predict(X, y, groups, tr, te, ab.ALPHAS)
            preds[m][te] = Va[te] + pred
        for X, y, Va in D5:
            pred, _ = ab.fit_predict(X, y, groups, tr, te, ab.ALPHAS)
            ph = Va[te] + pred
            se5[te] += (ph - yfull[te])**2 / NSEEDS
            pr5[te] += ph / NSEEDS
    for i, (s, b, t, h) in enumerate(C):
        base = dict(Society=socs[s], Paladin=ab.NODES[p])
        for m in ['M1','M2','M3','M6','M6b']:
            rows.append({**base, 'Model': m, 'SqErr': (preds[m][i]-yfull[i])**2})
        rows.append({**base, 'Model': 'M5', 'SqErr': se5[i]})
    print(f'paladin {ab.NODES[p]} done', flush=True)

df = pd.DataFrame(rows)
M = df.groupby(['Society','Model'])['SqErr'].mean().unstack()
P = df.groupby(['Paladin','Model'])['SqErr'].mean().unstack()

def cmp(worse, better):
    d = np.log(M[worse]) - np.log(M[better])
    lo, hi = ab.boot_ci(d)
    return dict(test=f'{better} vs {worse}',
        reduction_pct=100*(1-np.exp(-d.mean()/2)),
        CI=f'[{100*(1-np.exp(-lo/2)):.1f}, {100*(1-np.exp(-hi/2)):.1f}]',
        won=f'{(d>0).sum()}/10', p=round(ab.signflip_p(d),4))

print('\n=== society-level comparisons (LOSO, M5 over 50 seeds) ===')
for w, b in [('M1','M3'), ('M2','M3'), ('M5','M3'), ('M1','M2'),
             ('M2','M6'), ('M5','M6'), ('M1','M6'), ('M6','M3'),
             ('M2','M6b'), ('M6','M6b')]:
    print(cmp(w, b))
print('\nRMSE pooled:', {m: round(float(np.sqrt(M[m].mean())),3)
      for m in ['M1','M2','M3','M5','M6','M6b']})
print('\nper-paladin skill vs M1 / vs M5 (pooled MSE):')
for n in ab.NODES:
    print(f"  {n:>9}: M3 {1-P.loc[n,'M3']/P.loc[n,'M1']:+.3f}/{1-P.loc[n,'M3']/P.loc[n,'M5']:+.3f}"
          f"   M6 {1-P.loc[n,'M6']/P.loc[n,'M1']:+.3f}/{1-P.loc[n,'M6']/P.loc[n,'M5']:+.3f}"
          f"   M6b {1-P.loc[n,'M6b']/P.loc[n,'M1']:+.3f}/{1-P.loc[n,'M6b']/P.loc[n,'M5']:+.3f}")
M.to_csv('/tmp/cams_new/m6_society_mse.csv')
P.to_csv('/tmp/cams_new/m6_paladin_mse.csv')
np.save('/tmp/cams_new/m6_loadings.npy', LAM)
print('\nsaved m6_society_mse.csv, m6_paladin_mse.csv, m6_loadings.npy')
