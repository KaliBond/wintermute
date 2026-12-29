#!/usr/bin/env python3
# CC-1 crisis coordination test, registered v1.0 2026-12-30.
# 27 unique societies, frozen AB-002 models M1/M3/M5 (LOSO, 50 M5 seeds).
# H1: architecture skill (M3 vs M5) higher in crisis years (dVmean <= -1.0).
# Nulls: sign-flip over societies + within-society label permutation (1000).
import numpy as np, pandas as pd, importlib.util, sys, json

spec = importlib.util.spec_from_file_location('ab', '/tmp/cams_new/run_ab002.py')
ab = importlib.util.module_from_spec(spec); sys.modules['ab'] = ab; spec.loader.exec_module(ab)

P10 = ['USA','China','Vietnam','Australia','Russia','Germany','Egypt','SouthAfrica','Iran','Turkiye']
NEW = ['Ethiopia','Libya','Tunisia','Sudan','Guinea','Nigeria','Chad','DRC','Kenya','Morocco',
       'Ghana','Senegal','Greece','Gambia','Laos','SriLanka','Burma']   # Turkiye counted once
SOCS = P10 + NEW
NSEEDS = 50

# ---- build 27-society panel tensor in frozen-script layout ----
def ens_path(s):
    if s == 'Iran': return '/tmp/cams_new/Iran_ENS.csv'
    return f'/tmp/cams_new/{s}_ENS.csv'
frames = []
for s in SOCS:
    d = pd.read_csv(ens_path(s), comment='#', low_memory=False).dropna(subset=['Year'])
    d['Year'] = d['Year'].astype(int)
    d = d[(d['Year'] >= 1976) & (d['Year'] <= 2026)]
    frames.append(d)
panel = pd.concat(frames)
panel.to_csv('/tmp/cams_new/panel27_1976_2026_ENS.csv', index=False)
socs, V = ab.load_panel('/tmp/cams_new/panel27_1976_2026_ENS.csv')
nsoc = len(socs)
assert nsoc == 27

# ---- crisis labels (frozen definition) ----
Vm = V.mean(2)
crisis = np.zeros((nsoc, ab.NYEARS), bool)
for s in range(nsoc):
    for t in range(1, ab.NYEARS):
        crisis[s, t] = (Vm[s, t] - Vm[s, t-1]) <= ab.CRISIS_DROP
counts = crisis[:, 1:].sum(1)   # target years are 1977..2026
elig = np.array([(counts[s] >= 3) and ((50 - counts[s]) >= 10) for s in range(nsoc)])
print('crisis-year counts per society:', {socs[s]: int(counts[s]) for s in range(nsoc)})
print('eligible:', [socs[s] for s in range(nsoc) if elig[s]], f'({elig.sum()})', flush=True)

# ---- frozen models, lean runner (M1, M3, M5) ----
C = ab.cells(nsoc)
rng = np.random.default_rng(ab.MASTER_SEED)
perms = np.array([[[rng.permutation(7) for _ in ab.BLOCK_ANCHORS] for _ in range(nsoc)]
                  for _ in range(NSEEDS)])
folds = [C[:, 0] == s for s in range(nsoc)]
groups = C[:, 0]
preds = {m: np.full((8, len(C)), np.nan) for m in ['M1', 'M3']}
se5 = np.zeros((8, len(C)))
for p in range(8):
    yfull = V[C[:, 0], C[:, 2], p]
    D = {m: ab.design(m, V, C, p) for m in ['M1', 'M3']}
    D5 = [ab.design('M5', V, C, p, perm=perms[r]) for r in range(NSEEDS)]
    for f in folds:
        tr, te = ~f, f
        for m in ['M1', 'M3']:
            X, y, Va = D[m]
            pred, _ = ab.fit_predict(X, y, groups, tr, te, ab.ALPHAS)
            preds[m][p, te] = Va[te] + pred
        for X, y, Va in D5:
            pred, _ = ab.fit_predict(X, y, groups, tr, te, ab.ALPHAS)
            se5[p, te] += (Va[te] + pred - yfull[te]) ** 2 / NSEEDS
    preds['M5'] = preds.get('M5'); print(f'paladin {ab.NODES[p]} fitted', flush=True)
sq = {m: np.zeros((8, len(C))) for m in ['M1', 'M3', 'M5']}
for p in range(8):
    yfull = V[C[:, 0], C[:, 2], p]
    sq['M1'][p] = (preds['M1'][p] - yfull) ** 2
    sq['M3'][p] = (preds['M3'][p] - yfull) ** 2
    sq['M5'][p] = se5[p]
np.savez('/tmp/cams_new/cc1_sqerr.npz', M1=sq['M1'], M3=sq['M3'], M5=sq['M5'], C=C)

# ---- skills per society per year-class ----
soc_idx, yr = C[:, 0], C[:, 2]
def skills(crisis_mat):
    out = {}
    for s in range(nsoc):
        if not elig[s]:
            continue
        cl = crisis_mat[s, yr[soc_idx == s]]
        rows = np.where(soc_idx == s)[0]
        r = {}
        for cond, mask in [('crisis', cl), ('calm', ~cl)]:
            mse = {m: sq[m][:, rows][:, mask].mean() for m in ['M1', 'M3', 'M5']}
            r[cond] = dict(M3vM1=1 - mse['M3'] / mse['M1'], M3vM5=1 - mse['M3'] / mse['M5'])
        out[s] = r
    return out

def stat(sk, key):
    d = np.array([sk[s]['crisis'][key] - sk[s]['calm'][key] for s in sk])
    return d

def signflip_p(d, seed=20261230):
    rng = np.random.default_rng(seed)
    n = len(d); obs = d.mean()
    if n <= 20:
        signs = np.array(np.meshgrid(*[[-1, 1]] * n)).reshape(n, -1).T
        return float(((signs * d).mean(1) >= obs - 1e-12).mean())
    B = 100000
    sim = (rng.choice([-1, 1], (B, n)) * d).mean(1)
    return float((sim >= obs).mean())

obs = skills(crisis)
res = {}
for key, hyp in [('M3vM5', 'H1'), ('M3vM1', 'H2')]:
    d = stat(obs, key)
    p_sf = signflip_p(d)
    # label-permutation null
    rng = np.random.default_rng(20261230)
    nulls = np.empty(1000)
    for b in range(1000):
        cm = np.zeros_like(crisis)
        for s in range(nsoc):
            if not elig[s]:
                continue
            k = int(crisis[s, 1:].sum())
            idx = rng.choice(50, size=k, replace=False)
            cm[s, 1 + idx] = True
        nulls[b] = stat(skills(cm), key).mean()
    p_perm = float((nulls >= d.mean()).mean())
    res[hyp] = dict(mean_diff=float(d.mean()), n_societies=int(len(d)),
                    n_positive=int((d > 0).sum()), p_signflip=p_sf, p_labelperm=p_perm,
                    null_mean=float(nulls.mean()), null_sd=float(nulls.std()))
    print(f"{hyp} ({key}): mean diff {d.mean():+.4f}, {(d>0).sum()}/{len(d)} positive, "
          f"sign-flip p={p_sf:.4f}, label-perm p={p_perm:.4f} (null {nulls.mean():+.4f}±{nulls.std():.4f})",
          flush=True)

# ---- tertiary: per-paladin H1, Holm ----
pc = []
for p in range(8):
    ds = []
    for s in range(nsoc):
        if not elig[s]:
            continue
        rows = np.where(soc_idx == s)[0]
        cl = crisis[s, yr[rows]]
        m3c = sq['M3'][p, rows][cl].mean(); m5c = sq['M5'][p, rows][cl].mean()
        m3n = sq['M3'][p, rows][~cl].mean(); m5n = sq['M5'][p, rows][~cl].mean()
        ds.append((1 - m3c / m5c) - (1 - m3n / m5n))
    ds = np.array(ds)
    pc.append(dict(paladin=ab.NODES[p], diff=float(ds.mean()), p=signflip_p(ds)))
pdf = pd.DataFrame(pc).sort_values('p')
m = len(pdf)
pdf['holm_sig'] = [pdf['p'].iloc[i] <= 0.05 / (m - i) for i in range(m)]
print('\ntertiary per-paladin H1 (Holm):')
print(pdf.round(4).to_string(index=False))
json.dump(dict(results=res, tertiary=pc, eligible=[socs[s] for s in range(nsoc) if elig[s]],
               crisis_counts={socs[s]: int(counts[s]) for s in range(nsoc)}),
          open('/tmp/cams_new/cc1_results.json', 'w'), indent=2)
print('\nsaved cc1_results.json')
