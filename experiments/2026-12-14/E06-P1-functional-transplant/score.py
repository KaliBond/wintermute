#!/usr/bin/env python3
"""CAMS-E06-P1 / BIO-006 scoring (frozen v1.0, amended v1.1: 18 trials). Run only after all six response hashes are recorded.

Usage: python3 -I score.py <sealed_key.csv> <responses_dir> <out_dir>

sealed_key.csv : trial_id, direction, function, correct_position_A, correct_position_B
                 (A/B = which letter is correct in packet A and in packet B respectively)
responses_dir  : <provider>__<arm>.csv for arm in {A,B}, columns trial_id, selected, confidence
"""
import glob, json, math, os, sys
import numpy as np, pandas as pd

SEED = 20261218
N_TRIALS = 18


def binom_tail(k, n, p=0.5):
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1))


def mcnemar_exact(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * binom_tail(max(b, c), n))


def main(key_csv, rdir, out):
    os.makedirs(out, exist_ok=True)
    K = pd.read_csv(key_csv).set_index('trial_id')
    assert len(K) == N_TRIALS, f'key must hold {N_TRIALS} trials'
    R = {}
    for f in sorted(glob.glob(os.path.join(rdir, '*__*.csv'))):
        prov, arm = os.path.basename(f)[:-4].split('__')
        d = pd.read_csv(f, dtype={'trial_id': str})
        d['selected'] = d.selected.astype(str).str.strip().str.upper()
        R[(prov, arm)] = d.drop_duplicates('trial_id', keep='first').set_index('trial_id')
    provs = sorted({p for p, _ in R})
    res = {'providers': provs, 'per_provider': {}, 'arms': {}}
    rng = np.random.default_rng(SEED)
    for arm in ('B', 'A'):
        correct_col = f'correct_position_{arm}'
        votes = pd.DataFrame(index=K.index)
        for p in provs:
            d = R.get((p, arm))
            if d is None:
                votes[p] = np.nan; continue
            sel = d.selected.reindex(K.index.astype(str)).to_numpy()
            ok = np.where(np.isin(sel, ['A', 'B']), (sel == K[correct_col].to_numpy()).astype(float), np.nan)
            votes[p] = ok
            res['per_provider'][f'{p}_{arm}'] = {'valid': int(np.isfinite(ok).sum()), 'correct': int(np.nansum(ok))}
        valid = votes.notna().sum(1)
        corr = votes.sum(1)
        maj = np.where(corr >= 2, 1, np.where(valid - corr >= 2, 0, np.nan))   # needs 2 of 3 agreeing
        n_maj = int(np.isfinite(maj).sum()); k = int(np.nansum(maj))
        a = {'trials_with_majority': n_maj, 'majority_correct': k,
             'unanimous_trials': int(((corr == 3) | ((valid == 3) & (corr == 0))).sum())}
        if n_maj == N_TRIALS:
            a['binomial_p_one_sided'] = binom_tail(k, N_TRIALS)
            # position-randomisation null: each trial's correct letter flipped with p=1/2, all votes kept together
            null = (rng.random((10000, N_TRIALS)) < 0.5)
            sim = np.where(null, 1 - maj, maj).sum(1)
            a['position_null_p'] = (1 + int((sim >= k).sum())) / (1 + 10000)
        a['by_direction'] = pd.Series(maj, index=K.index).groupby(K.direction).sum().to_dict()
        a['by_function'] = pd.Series(maj, index=K.index).groupby(K.function).sum().to_dict()
        a['_maj'] = maj.tolist()
        res['arms'][arm] = a
    B, A = res['arms']['B'], res['arms']['A']
    if B['trials_with_majority'] < N_TRIALS:
        decision = f'INCONCLUSIVE (majority not available for all {N_TRIALS} trials in arm B)'
    else:
        k, p = B['majority_correct'], B['position_null_p']
        if k >= 16 and p < 0.05: decision = 'STRONG POSITIVE'
        elif k >= 14 and p < 0.05: decision = 'PASS'
        elif k >= 10: decision = 'BELOW THRESHOLD'
        else: decision = 'NO POSITIVE CORRESPONDENCE'
    mb, ma = np.array(B['_maj']), np.array(A['_maj'])
    ok = np.isfinite(mb) & np.isfinite(ma)
    b_only = int(((mb == 1) & (ma == 0) & ok).sum()); a_only = int(((ma == 1) & (mb == 0) & ok).sum())
    res['paired_B_minus_A'] = {'pairs': int(ok.sum()), 'B_only_correct': b_only, 'A_only_correct': a_only,
                               'mcnemar_exact_p': mcnemar_exact(b_only, a_only)}
    for arm in res['arms'].values():
        arm.pop('_maj')
    res['decision'] = decision
    json.dump(res, open(os.path.join(out, 'results.json'), 'w'), indent=2, default=str)
    print(json.dumps(res, indent=2, default=str))


if __name__ == '__main__':
    main(*sys.argv[1:4])
