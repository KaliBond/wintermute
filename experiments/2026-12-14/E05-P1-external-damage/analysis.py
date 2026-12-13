#!/usr/bin/env python3
"""CAMS-E05-P1 step 3: eligibility, external damage labels and agreement (frozen v1.0).

Usage: python3 -I analysis.py <frozen_predictions.csv> <crosswalk.csv> <wdi_observations.csv> <out_dir>

Order of work, as preregistered: (1) eligibility from dates, availability and
baseline variance only; (2) external labels; (3) agreement and nulls.
"""
import json, os, sys, platform
import numpy as np, pandas as pd

SEED = 20261216
N_PERM = 10000
FOUR = ['Craft', 'Flow', 'Hands', 'Stewards']           # alphabetical = fixed tie-break order
IND = {'Hands': ('SL.UEM.TOTL.ZS', +1), 'Flow': ('NE.TRD.GNFS.ZS', -1),
       'Craft': ('NV.IND.MANF.ZS', -1), 'Stewards': ('GC.REV.XGRT.GD.ZS', -1)}   # +1: increase = deterioration
MIN_N = 15


def kappa(a, b, classes=FOUR):
    a, b = np.asarray(a), np.asarray(b)
    po = float((a == b).mean())
    pe = float(sum((a == c).mean() * (b == c).mean() for c in classes))
    return (float('nan') if pe == 1 else (po - pe) / (1 - pe)), po, pe


def series(obs, iso, fn, lo, hi, valid_from):
    s = obs.get((iso, IND[fn][0]))
    if s is None:
        return pd.Series(dtype=float)
    s = s[(s.index >= max(lo, valid_from)) & (s.index <= hi)]
    return s


def label(e, obs, iso, vf, common_years=False):
    """Max oriented z per function in onset..end+2 against the onset-5..onset-1 baseline."""
    base = {f: series(obs, iso, f, e.onset - 5, e.onset - 1, vf) for f in FOUR}
    win = {f: series(obs, iso, f, e.onset, e.end + 2, vf) for f in FOUR}
    if common_years:
        bi = set.intersection(*(set(base[f].index) for f in FOUR))
        wi = set.intersection(*(set(win[f].index) for f in FOUR))
        if len(bi) < 3 or not wi:
            return None
        base = {f: base[f].loc[sorted(bi)] for f in FOUR}; win = {f: win[f].loc[sorted(wi)] for f in FOUR}
    z = {}
    for f in FOUR:
        mu, sd = base[f].mean(), base[f].std(ddof=1)
        if not (sd > 0):
            return None
        z[f] = float((IND[f][1] * (win[f] - mu) / sd).max())
    zs = np.array([z[f] for f in FOUR])
    return dict(**{f'z_{f}': z[f] for f in FOUR}, wdi_locus=FOUR[int(np.argmax(zs))],
                tie_wdi=bool(np.isclose(zs, zs.max()).sum() > 1), common_shock=bool((zs > 1).all()))


def agreement(df, rng, n_perm=N_PERM, within=True):
    k, po, pe = kappa(df.pred_restricted4, df.wdi_locus)
    out = dict(n=int(len(df)), societies=int(df.society.nunique()), kappa=k, accuracy=po, chance_agreement=pe,
               majority_class_baseline=float(df.wdi_locus.value_counts(normalize=True).max()),
               classes_cams=sorted(df.pred_restricted4.unique()), classes_wdi=sorted(df.wdi_locus.unique()))
    if not np.isfinite(k):
        return out
    y = df.wdi_locus.to_numpy(); p = df.pred_restricted4.to_numpy()
    null = np.array([kappa(p, rng.permutation(y))[0] for _ in range(n_perm)])
    out['perm_p_pooled'] = (1 + int((null >= k).sum())) / (1 + n_perm)
    out['perm_null_95'] = float(np.nanpercentile(null, 95))
    if within:
        socs = df.society.to_numpy(); groups = [np.flatnonzero(socs == s) for s in np.unique(socs)]
        movable = int(sum(len(g) for g in groups if len(g) > 1 and len(set(y[g])) > 1))
        out['within_society_movable_labels'] = movable
        if movable:
            nw = []
            for _ in range(n_perm):
                yy = y.copy()
                for g in groups:
                    yy[g] = y[rng.permutation(g)]
                nw.append(kappa(p, yy)[0])
            out['perm_p_within_society'] = (1 + int((np.array(nw) >= k).sum())) / (1 + n_perm)
    return out


def main(pred_csv, xw_csv, obs_csv, out):
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(SEED)
    P = pd.read_csv(pred_csv); X = pd.read_csv(xw_csv).set_index('society')
    O = pd.read_csv(obs_csv)
    obs = {k: g.set_index('year').value.sort_index() for k, g in O.groupby(['iso3', 'indicator'])}
    log = {'seed': SEED, 'numpy': np.__version__, 'pandas': pd.__version__, 'python': platform.python_version()}

    # (1) eligibility: dates, availability and baseline variance only
    rows = []
    for e in P.itertuples(index=False):
        r = dict(society=e.society, onset=e.onset, end=e.end, reason='')
        if e.onset < 1960:
            r['reason'] = 'onset before 1960'
        elif e.society not in X.index:
            r['reason'] = 'no valid country mapping'
        elif not e.complete_four:
            r['reason'] = 'incomplete CAMS residuals'
        else:
            iso, vf = X.loc[e.society, 'iso3'], int(X.loc[e.society, 'valid_from'])
            for f in FOUR:
                b = series(obs, iso, f, e.onset - 5, e.onset - 1, vf)
                w = series(obs, iso, f, e.onset, e.end + 2, vf)
                if len(b) < 3:
                    r['reason'] = f'{f}: fewer than 3 baseline observations'; break
                if not (b.std(ddof=1) > 0):
                    r['reason'] = f'{f}: zero baseline variance'; break
                if len(w) < 1:
                    r['reason'] = f'{f}: no observation in onset..end+2'; break
        r['eligible'] = r['reason'] == ''
        rows.append(r)
    El = pd.DataFrame(rows)
    El.to_csv(os.path.join(out, 'eligibility.csv'), index=False)
    elig = P[El.eligible.to_numpy()].copy()
    log['eligibility'] = {'roster': int(len(P)), 'eligible': int(len(elig)), 'societies': int(elig.society.nunique()),
                          'exclusion_reasons': El[~El.eligible].reason.str.split(':').str[0].value_counts().to_dict(),
                          'eligible_prediction_counts': elig.pred_restricted4.value_counts().to_dict()}

    # (2) external labels
    lab = []
    for e in elig.itertuples(index=False):
        iso, vf = X.loc[e.society, 'iso3'], int(X.loc[e.society, 'valid_from'])
        lab.append(label(e, obs, iso, vf))
    elig = pd.concat([elig.reset_index(drop=True), pd.DataFrame(lab)], axis=1)
    elig.to_csv(os.path.join(out, 'episodes_labelled.csv'), index=False)

    # (3) agreement
    n = len(elig)
    ncls = min(elig.wdi_locus.nunique(), elig.pred_restricted4.nunique()) if n else 0
    if n < MIN_N or ncls < 2:
        decision = 'INCONCLUSIVE (feasibility: n=%d, classes=%d)' % (n, ncls)
        res = {'n': n}
        if n >= 2:
            res = agreement(elig, rng, within=False)
    else:
        res = agreement(elig, rng)
        k = res['kappa']
        if not np.isfinite(k):
            decision = 'INCONCLUSIVE (kappa undefined)'
        elif k >= 0.30 and res['perm_p_pooled'] < 0.05:
            decision = 'POSITIVE PILOT'
        elif k > 0:
            decision = 'PARTIAL'
        else:
            decision = 'NEGATIVE'
    if n:
        cm = pd.crosstab(elig.pred_restricted4, elig.wdi_locus).reindex(index=FOUR, columns=FOUR, fill_value=0)
        res['confusion_rows_CAMS_cols_WDI'] = cm.to_dict('index')
        res['recall_by_WDI_function'] = {f: (float(cm.loc[f, f] / cm[f].sum()) if cm[f].sum() else None) for f in FOUR}
        res['ties'] = {'cams': int(elig.tie_restricted4.sum()), 'wdi': int(elig.tie_wdi.sum())}
        res['common_shock'] = int(elig.common_shock.sum())
        # sensitivities (not used for the decision)
        sens = {}
        ns = elig[~elig.common_shock]
        sens['exclude_common_shock'] = {'n': int(len(ns)), 'kappa': kappa(ns.pred_restricted4, ns.wdi_locus)[0]} if len(ns) > 1 else None
        loso = {s: kappa(g.pred_restricted4, g.wdi_locus)[0] for s, g in
                ((s, elig[elig.society != s]) for s in elig.society.unique()) if len(g) > 1}
        sens['leave_one_society_out_kappa_range'] = [float(np.nanmin(list(loso.values()))), float(np.nanmax(list(loso.values())))] if loso else None
        cy = []
        for e in elig.itertuples(index=False):
            iso, vf = X.loc[e.society, 'iso3'], int(X.loc[e.society, 'valid_from'])
            l = label(e, obs, iso, vf, common_years=True)
            if l: cy.append((e.pred_restricted4, l['wdi_locus']))
        sens['common_observed_years'] = {'n': len(cy), 'kappa': kappa(*zip(*cy))[0] if len(cy) > 1 else None}
        u = elig.pred_unrestricted.isin(FOUR)
        sens['unrestricted_prediction_in_four'] = {'n': int(u.sum()), 'kappa': kappa(elig[u].pred_unrestricted, elig[u].wdi_locus)[0] if u.sum() > 1 else None}
        res['sensitivities'] = sens
    log['results'] = res; log['decision'] = decision
    json.dump(log, open(os.path.join(out, 'results.json'), 'w'), indent=2, default=str)
    print(json.dumps({'decision': decision, 'eligibility': log['eligibility'],
                      **{k: res.get(k) for k in ('n', 'kappa', 'accuracy', 'perm_p_pooled')}}, indent=2, default=str))


if __name__ == '__main__':
    main(*sys.argv[1:5])
