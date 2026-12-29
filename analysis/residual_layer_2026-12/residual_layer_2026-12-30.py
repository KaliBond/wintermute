#!/usr/bin/env python3
"""
CAMS residual-layer analysis, 2026-12-30 (Sydney).
Core panel statistics and epoch sensitivity. See README for corrections and addenda.

Data: cleaned_datasets/ in KaliBond/wintermute at commit 3cde02029b5b
(retrieved 2026-12-30). Files downloaded to ./data/ on first run.
Seeds: surrogates default_rng(20261230); noise floor default_rng(7);
weakest-node null default_rng(42); jitter default_rng(1).
Expected values annotated per section (EXP comments).

Runtime ~3-4 min. numpy + pandas (+ scipy) only.
"""
import os, subprocess, sys
import numpy as np, pandas as pd
from scipy.stats import spearmanr

COMMIT = '3cde02029b5bcff5e4d5d2cba51bb244c9a1abef'
BASE = f'https://raw.githubusercontent.com/KaliBond/wintermute/{COMMIT}'
NODES = ['Helm','Shield','Lore','Stewards','Craft','Hands','Archive','Flow']
DIMS  = ['Coherence','Capacity','Stress','Abstraction']
NEW = ['Ethiopia','Libya','Tunisia','Sudan','Guinea','Nigeria','Chad','DRC',
       'Kenya','Morocco','Ghana','Senegal','Greece','Turkiye','Gambia','Laos',
       'SriLanka','Burma']
P10 = ['USA','China','Vietnam','Australia','Russia','Germany','Egypt',
       'SouthAfrica','Iran','Turkiye']
SOCIETIES = list(dict.fromkeys(P10 + NEW))  # Turkiye belongs to both panels
assert len(SOCIETIES) == 27 and set(P10).intersection(NEW) == {'Turkiye'}
FILES = ([f'{s}_ENS_1800_2026_claude_m5n.csv' for s in NEW] +
         [f'{s}_ENV_1800_2026_claude_m5n.csv' for s in NEW] +
         [f'{s}_ENS_1800_2026_claude_m5n.csv' for s in P10 if s != 'Iran'] +
         ['Iran_ENS_1800_2026_claude_m5n_r2.csv',
          'analysis/bound_panel_10_1976_2026/CAMS_panel10_1976_2026_ENS.csv'])

os.makedirs('data', exist_ok=True)
for f in dict.fromkeys(FILES):
    dest = os.path.join('data', os.path.basename(f))
    if not os.path.exists(dest):
        url = f if '/' in f else f'cleaned_datasets/{f}'
        subprocess.run(['curl', '-sf', '-o', dest, f'{BASE}/{url}'], check=True)

def src(s):  # local filename for society s
    if s == 'Iran':
        return 'data/Iran_ENS_1800_2026_claude_m5n_r2.csv'
    if s == 'SouthAfrica':
        return 'data/SouthAfrica_ENS_1800_2026_claude_m5n.csv'
    return f'data/{s}_ENS_1800_2026_claude_m5n.csv'

def load(p):
    d = pd.read_csv(p, comment='#', low_memory=False).dropna(subset=['Year'])
    d['Year'] = d['Year'].astype(int)
    return d

def get_X(df):
    """Tensor X[node, year, dim] over the longest contiguous complete block."""
    years = np.sort(df['Year'].unique()); yidx = {y: i for i, y in enumerate(years)}
    X = np.full((8, len(years), 4), np.nan)
    for ni, n in enumerate(NODES):
        sub = df[df['Node'] == n].set_index('Year')
        for y, row in sub.iterrows():
            X[ni, yidx[y], :] = [row[c] for c in DIMS]
    ok = ~np.isnan(X).any(axis=(0, 2)); years, X = years[ok], X[:, ok, :]
    sp = np.where(np.diff(years) > 1)[0]
    blk = max(np.split(np.arange(len(years)), sp + 1), key=len)
    return years[blk], X[:, blk, :]

def V_of(X):  return X[:, :, 0] + X[:, :, 1] - X[:, :, 2] + 0.5 * X[:, :, 3]

def mpc(dV):
    C = np.corrcoef(dV)
    return float(C[np.triu_indices(8, 1)].mean()), C

def resid_layer(M):
    """PC1 common mode (sign-fixed, sum w > 0) removed from standardised changes."""
    d = np.diff(M, axis=1)
    sd = d.std(axis=1, keepdims=True); sd[sd == 0] = 1
    Z = (d - d.mean(axis=1, keepdims=True)) / sd
    Z = Z + 1e-9 * np.random.default_rng(1).standard_normal(Z.shape)
    U, S, Vt = np.linalg.svd(Z, full_matrices=False)
    w = U[:, 0]
    if w.sum() < 0: w = -w
    E = Z - np.outer(w, w @ Z)
    Cr = np.corrcoef(E)
    cons = float(E.sum(axis=0).var() / E.var(axis=1).sum())
    return float(Cr[np.triu_indices(8, 1)].mean()), cons, float(S[0]**2 / (S**2).sum())

# ---------- 0. Metric validation against the alignment-breaking README ----------
# EXP: Australia ~0.206, Iran ~0.680, pooled mean ~0.438 (README: 0.21, 0.68, 0.44)
df10 = load('data/CAMS_panel10_1976_2026_ENS.csv')
vals = []
for s in df10['Society'].unique():
    years, X = get_X(df10[df10['Society'] == s])
    m, _ = mpc(np.diff(V_of(X), axis=1))
    vals.append((s, m))
print('0. panel10 validation:', {s: round(v, 3) for s, v in vals},
      'pooled', round(np.mean([v for _, v in vals]), 3))

# ---------- 1. Co-movement + circular-shift surrogates, 18 December records -------
# EXP: all 18 pct = 1.000 (500 surrogates), z 21-49; Senegal 0.293 .. Libya 0.735
rng = np.random.default_rng(20261230)
NSUR = 500
res1 = {}
for s in NEW:
    years, X = get_X(load(src(s)))
    V = V_of(X); T = V.shape[1]
    real, _ = mpc(np.diff(V, axis=1))
    sur = np.empty(NSUR)
    for b in range(NSUR):
        offs = rng.integers(1, T, size=8)
        Vs = np.stack([np.roll(V[i], offs[i]) for i in range(8)])
        sur[b], _ = mpc(np.diff(Vs, axis=1))
    res1[s] = (real, (sur < real).mean(), (real - sur.mean()) / sur.std())
    print(f'1. {s:>10} {years[0]}-{years[-1]} mpc={real:.3f} '
          f'pct={(sur<real).mean():.3f} z={(real-sur.mean())/sur.std():.1f}')

# ---------- 2. Drivers of co-movement strength ---------------------------------
# EXP: vol rho +0.81 p<1e-4; crises rho +0.57 p=0.014; vrange rho +0.23 p=0.354;
#      independence split mean post-pre ~+0.005, 7/16 higher
INDEP = {'Libya':1951,'Tunisia':1956,'Sudan':1956,'Guinea':1958,'Nigeria':1960,
         'Chad':1960,'DRC':1960,'Kenya':1963,'Morocco':1956,'Ghana':1957,
         'Senegal':1960,'Gambia':1965,'Laos':1953,'SriLanka':1948,'Burma':1948,
         'Turkiye':1923}
rows = []
for s in NEW:
    years, X = get_X(load(src(s)))
    V = V_of(X); dVm = np.diff(V, axis=1).mean(axis=0)
    env = load(src(s).replace('_ENS_', '_ENV_'))
    env = env[env['Node'].isin(NODES)]
    e = env[(env['Year'] >= years[0]) & (env['Year'] <= years[-1])]
    pre = post = None
    if s in INDEP:
        def wmpc(y0, y1):
            m = (years >= y0) & (years <= y1)
            if m.sum() < 12: return None
            return mpc(np.diff(V[:, m], axis=1))[0]
        pre, post = wmpc(years[0], INDEP[s]-1), wmpc(INDEP[s], 2026)
    rows.append(dict(society=s, mpc=res1[s][0], vol=dVm.std(),
        crises=(dVm < -1.0).sum()/len(dVm)*100, vrange=e['V_range'].mean(),
        pre=pre, post=post))
d2 = pd.DataFrame(rows)
for col in ['vol', 'crises', 'vrange']:
    r = spearmanr(d2[col], d2['mpc'])
    print(f'2. mpc vs {col:>7}: rho={r.statistic:+.2f} p={r.pvalue:.4f}')
sub = d2.dropna(subset=['pre'])
d = sub['post'] - sub['pre']
print(f'2. independence: mean post-pre={d.mean():+.3f}, {(d>0).sum()}/{len(d)} higher post')

# ---------- 3. Residual layer, 1976-2026, 27 societies -------------------------
# EXP: V-residual mpc range -0.105..-0.143; noise floor +0.001 +- 0.038;
#      S_only ~-0.14 all; Germany C_only +0.236; stress cons Iran/Libya ~0.001,
#      Australia 0.59; Germany C cons 2.68
def win(years, X, y0=1976, y1=2026):
    m = (years >= y0) & (years <= y1)
    return X[:, m]
print('3. society        V      R      S      C      K   | cons_S')
res3 = {}
for s in SOCIETIES:
    years, X = get_X(load(src(s)))
    X = win(years, X)
    V = V_of(X)
    R = X[:, :, 0] + X[:, :, 1] + 0.5 * X[:, :, 3]
    out = [resid_layer(M)[0] for M in (V, R, X[:, :, 2], X[:, :, 0], X[:, :, 1])]
    cs = resid_layer(X[:, :, 2])[1]
    res3[s] = out + [cs]
    print(f'3. {s:>10} {out[0]:+.3f} {out[1]:+.3f} {out[2]:+.3f} {out[3]:+.3f} '
          f'{out[4]:+.3f} | {cs:.3f}')
rng7 = np.random.default_rng(7)
fl = []
for _ in range(200):
    Z = rng7.standard_normal((8, 50))
    U, S, Vt = np.linalg.svd(Z, full_matrices=False)
    w = U[:, 0]
    if w.sum() < 0: w = -w
    E = Z - np.outer(w, w @ Z)
    fl.append(float(np.corrcoef(E)[np.triu_indices(8, 1)].mean()))
print(f'3. noise floor: {np.mean(fl):+.3f} +- {np.std(fl):.3f}')

# ---------- 4. National path dependence, epochs --------------------------------
# EXP: (a) E1->E2 0.708/0.399, E2->E3 0.603/0.426, E3->E4 0.651/0.385, E1->E4 0.297/0.261
#      (b) Vbar E1->E4 rho 0.516 p 0.007
#      (c) weakest-node modal share 0.775 vs null 0.413 (0/2000)
#      (d) variance ratios 0.664, 0.362, 0.417, 0.015
#      (e) E1 0.419 -> E2 0.439 -> E3 0.463 -> E4 0.325
EPOCHS = [('E1',1825,1874),('E2',1875,1924),('E3',1925,1974),('E4',1975,2026)]
ep = {}
profiles_2025 = {}
complete_years = 0
for s in SOCIETIES:
    years, X = get_X(load(src(s)))
    V = V_of(X); ep[s] = {}
    complete_years += len(years)
    mask = (years >= 1975) & (years <= 2025)
    if mask.sum() >= 40:
        profiles_2025[s] = V[:, mask].mean(axis=1)
    for name, y0, y1 in EPOCHS:
        m = (years >= y0) & (years <= y1)
        if m.sum() >= 40:
            prof = V[:, m].mean(axis=1)
            ep[s][name] = dict(prof=prof, vbar=float(V[:, m].mean()),
                weakest=NODES[int(np.argmin(prof))],
                cons=resid_layer(X[:, m, 2])[1])
have = [s for s in SOCIETIES if len(ep[s]) >= 3]
assert len(have) == len(set(have)) == 27
print('4. complete society-years:', complete_years)
pr = lambda s1, e1, s2, e2: spearmanr(ep[s1][e1]['prof'], ep[s2][e2]['prof']).statistic
for ea, eb in [('E1','E2'),('E2','E3'),('E3','E4'),('E1','E4')]:
    w = [pr(s, ea, s, eb) for s in have if ea in ep[s] and eb in ep[s]]
    b = [pr(s, ea, t, eb) for s in have for t in have
         if s != t and ea in ep[s] and eb in ep[t]]
    print(f'4a. {ea}->{eb}: within {np.mean(w):+.3f} between {np.mean(b):+.3f}')
for ea, eb in [('E1','E2'),('E2','E3'),('E3','E4'),('E1','E4')]:
    ss = [s for s in have if ea in ep[s] and eb in ep[s]]
    r = spearmanr([ep[s][ea]['vbar'] for s in ss], [ep[s][eb]['vbar'] for s in ss])
    print(f'4b. Vbar {ea}->{eb}: rho={r.statistic:+.3f} p={r.pvalue:.4f}')
obs = []
hands_unique = hands_tied = 0
for s in have:
    ws = [ep[s][e]['weakest'] for e, _, _ in EPOCHS if e in ep[s]]
    peak = max(ws.count(node) for node in NODES)
    if ws.count('Hands') == peak:
        if sum(ws.count(node) == peak for node in NODES) == 1:
            hands_unique += 1
        else:
            hands_tied += 1
    obs.append(ws.count(max(set(ws), key=ws.count)) / len(ws))
print('4c. Hands unique and tied modes:', hands_unique, hands_tied)
rng42 = np.random.default_rng(42)
null = []
for _ in range(2000):
    pn = []
    for s in have:
        ws = []
        for e, _, _ in EPOCHS:
            if e in ep[s]:
                ws.append(rng42.permutation(8)[NODES.index(ep[s][e]['weakest'])])
        pn.append(ws.count(max(set(ws), key=ws.count)) / len(ws))
    null.append(np.mean(pn))
print(f'4c. weakest-node modal share {np.mean(obs):.3f} vs null {np.mean(null):.3f}, '
      f'exceedance {int((np.array(null) >= np.mean(obs)).sum())}/2000')
for ea, eb in [('E1','E2'),('E2','E3'),('E3','E4'),('E1','E4')]:
    ss = [s for s in have if ea in ep[s] and eb in ep[s]]
    r = spearmanr([ep[s][ea]['cons'] for s in ss], [ep[s][eb]['cons'] for s in ss])
    print(f'4d. conservation {ea}->{eb}: rho={r.statistic:+.3f} p={r.pvalue:.4f}')
for e, _, _ in EPOCHS:
    ss = [s for s in have if e in ep[s]]
    rhos = [pr(ss[i], e, ss[j], e) for i in range(len(ss)) for j in range(i+1, len(ss))]
    print(f'4e. convergence {e}: {np.mean(rhos):+.3f} ({len(rhos)} pairs)')

# Drop the provisional year only, keeping the original start and panel fixed.
assert set(profiles_2025) == set(ss)
without_2026 = [spearmanr(profiles_2025[s], profiles_2025[t]).statistic
                for i, s in enumerate(ss) for t in ss[i + 1:]]
print(f'4e. 1975-2025 sensitivity: {np.mean(without_2026):+.6f} ({len(without_2026)} pairs)')
