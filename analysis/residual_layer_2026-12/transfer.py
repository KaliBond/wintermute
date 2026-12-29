#!/usr/bin/env python3
# Transfer replication: train M2/M3 on one panel, apply to the other, no refit.
# Ten (incl Turkiye) <-> seventeen (new eighteen minus Turkiye).
import numpy as np, pandas as pd, importlib.util, sys

spec = importlib.util.spec_from_file_location('ab', '/tmp/cams_new/run_ab002.py')
ab = importlib.util.module_from_spec(spec); sys.modules['ab'] = ab; spec.loader.exec_module(ab)

P10 = ['USA','China','Vietnam','Australia','Russia','Germany','Egypt','SouthAfrica','Iran','Turkiye']
NEW17 = ['Ethiopia','Libya','Tunisia','Sudan','Guinea','Nigeria','Chad','DRC','Kenya','Morocco',
         'Ghana','Senegal','Greece','Gambia','Laos','SriLanka','Burma']

def panel_tensor(socs):
    V = np.full((len(socs), 51, 8), np.nan)
    for i, s in enumerate(socs):
        d = pd.read_csv(f'/tmp/cams_new/{s}_ENS.csv', comment='#', low_memory=False).dropna(subset=['Year'])
        d['Year'] = d['Year'].astype(int)
        d = d[(d['Year'] >= 1976) & (d['Year'] <= 2026)]
        for j, n in enumerate(ab.NODES):
            dn = d[d['Node'] == n].sort_values('Year')
            v = (dn['Coherence'] + dn['Capacity'] - dn['Stress'] + 0.5*dn['Abstraction']).to_numpy(float)
            yrs = dn['Year'].to_numpy(int) - 1976
            V[i, yrs, j] = v
    assert not np.isnan(V).any()
    return V

def cells_ns(ns):
    out = []
    for s in range(ns):
        for b, a in enumerate(ab.BLOCK_ANCHORS):
            for h in range(1, 11):
                t = a + h
                if t < 51: out.append((s, b, t, h))
    return np.array(out, int)

def run_transfer(train_socs, test_socs):
    Vtr, Vte = panel_tensor(train_socs), panel_tensor(test_socs)
    Ctr, Cte = cells_ns(len(train_socs)), cells_ns(len(test_socs))
    res = {}
    for p in range(8):
        preds = {}
        for m in ['M2', 'M3']:
            Xtr, ytr, _ = ab.design(m, Vtr, Ctr, p)
            Xte, yte, Vate = ab.design(m, Vte, Cte, p)
            g = Ctr[:, 0]
            sse = np.zeros(len(ab.ALPHAS))
            for gv in np.unique(g):
                itr, iva = g != gv, g == gv
                P = ab.ridge_path(Xtr[itr], ytr[itr], Xtr[iva], ab.ALPHAS)
                sse += ((P - ytr[iva][None, :])**2).sum(1)
            al = ab.ALPHAS[int(np.argmin(sse))]
            preds[m] = Vate + ab.ridge_path(Xtr, ytr, Xte, [al])[0]
        yfull = Vte[Cte[:, 0], Cte[:, 2], p]
        for i, (s, b, t, h) in enumerate(Cte):
            for m in ['M2', 'M3']:
                res.setdefault(test_socs[s], {}).setdefault(m, []).append((preds[m][i] - yfull[i])**2)
    out = {}
    for s, d in res.items():
        mse2, mse3 = np.mean(d['M2']), np.mean(d['M3'])
        out[s] = (mse2, mse3)
    d = np.array([np.log(v[0]) - np.log(v[1]) for v in out.values()])
    red = 100*(1 - np.exp(-d.mean()/2))
    wins = int((d > 0).sum())
    return red, wins, len(out), out

for tr, te, lab in [(P10, NEW17, 'ten -> seventeen'), (NEW17, P10, 'seventeen -> ten')]:
    red, wins, n, out = run_transfer(tr, te)
    print(f'{lab}: M3-vs-M2 reduction {red:.1f}%, wins {wins}/{n}')
    for s, (m2, m3) in sorted(out.items(), key=lambda kv: kv[1][1]/kv[1][0]):
        print(f'   {s:>12} M2 {np.sqrt(m2):.2f} M3 {np.sqrt(m3):.2f} {"+" if m3<m2 else "-"}')
