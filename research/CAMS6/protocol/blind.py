"""CAMS6 timing experiment. Python 3.10+, NumPy 1.24+. No network required."""
import csv
import hashlib
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
LOCK = ROOT / 'locked'
MODELS = {'B': 4, 'BX': 5, 'BY': 5, 'BXY': 6}


def read(path):
    with path.open(encoding='utf8', newline='') as src:
        return list(csv.DictReader(src))


def save(path, rows):
    with path.open('w', encoding='utf8', newline='') as dst:
        writer = csv.DictWriter(dst, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(name):
    result = {}
    for row in read(ROOT / name):
        tag, t = row['packet'], int(row['step'])
        g = result.setdefault(tag, {})
        if t in g:
            raise ValueError('Duplicate step')
        arr = np.array([int(x) for x in list(row.values())[2:]], dtype=float).reshape(3, 5)
        if not np.all((arr[:, 1] <= arr[:, 0]) & (arr[:, 0] <= arr[:, 2])
                      & (arr[:, 3] >= 1) & (arr[:, 3] <= 5)):
            raise ValueError('Bad envelope or pass count')
        arr[:, [0, 1, 2, 4]] /= np.array([120, 20, 20])[:, None]
        g[t] = arr
    return result


def panel():
    data = load('main.csv')
    if set(data) != {'P'+str(i) for i in range(1, 7)} or any(
        set(g) != set(range(136)) - {25, 26} for g in data.values()):
        raise ValueError('Main panel incomplete')
    return data


def fit(data, start=50, end=135, mode='ordinary'):
    results = []
    for tag, g in sorted(data.items()):
        z = {t: a[:, 0] + (a[:, 4] if mode == 'no_stress' else 0) for t, a in g.items()}
        design, targets = [], []
        for u in sorted(g):
            if u > end or not all(u-j in g for j in range(4)):
                continue
            t = u-1
            d = (z[t] - z[t-1]).copy()
            if mode == 'clear':
                for k in [1, 2]:
                    a, b = g[t][k], g[t-1][k]
                    if min(a[3], b[3]) < 3 or max(a[1], b[1]) <= min(a[2], b[2]):
                        d[k] = 0
            x = [1., z[t][0], d[0], z[t-1][0]-z[t-2][0], d[1], d[2]]
            y = z[u][0]-z[t][0]
            if u >= start:
                if len(targets) < 30:
                    raise ValueError('Too little history')
                rec = dict(packet=tag, target=u, train=len(targets), actual=y, flat=0.)
                for model in MODELS:
                    ix = {'B':[0,1,2,3], 'BX':[0,1,2,3,4], 'BY':[0,1,2,3,5],
                          'BXY':[0,1,2,3,4,5]}[model]
                    beta = np.linalg.lstsq(np.asarray(design)[:, ix], targets, rcond=None)[0]
                    rec[model] = np.asarray(x)[ix] @ beta
                    if model == 'BXY':
                        rec.update(beta_X=beta[-2], beta_Y=beta[-1])
                results.append(rec)
            design.append(x)
            targets.append(y)
    if len(results) != len(data)*(end-start+1):
        raise ValueError('Unbalanced evaluation period')
    return results


def metrics(rows, block=8, reps=10000):
    packets = sorted({r['packet'] for r in rows})
    by = [[r for r in rows if r['packet']==tag] for tag in packets]
    n = len(by[0])
    if not all([r['target'] for r in seq] == [r['target'] for r in by[0]] for seq in by):
        raise ValueError('Calendar alignment error')
    rng = np.random.default_rng(172026)
    starts = rng.integers(0, n, size=(reps, (n+block-1)//block))
    draws = ((starts[:, :, None] + np.arange(block)) % n).reshape(reps, -1)[:, :n]
    errors = {m: np.array([[(float(r[m])-float(r['actual']))**2 for r in seq] for seq in by])
              for m in ('flat', *MODELS)}
    rms = {m: np.sqrt(a.mean(axis=1)) for m, a in errors.items()}
    details = [dict(packet=tag, **{m:rms[m][i] for m in rms},
                    **{'median_beta_'+c:np.median([float(r['beta_'+c]) for r in by[i]]) for c in 'XY'})
               for i, tag in enumerate(packets)]
    summary = []
    for candidate, base in [('X','BY'), ('Y','BX')]:
        if np.any(rms[base] == 0):
            raise ValueError('Undefined relative gain')
        gain = 100*(1-rms['BXY']/rms[base])
        draws_gain = np.zeros(reps)
        for i in range(len(packets)):
            denom = errors[base][i, draws].mean(axis=1)
            if np.any(denom <= 0):
                raise ValueError('Undefined resample')
            draws_gain += 100*(1-np.sqrt(errors['BXY'][i,draws].mean(axis=1)/denom))/len(packets)
            details[i]['gain_'+candidate] = gain[i]
        lo, hi = np.quantile(draws_gain, [.025,.975])
        summary.append(dict(candidate=candidate, comparison=base, n=len(packets), years=n,
                            gain_pct=gain.mean(), positive=int(sum(gain>0)), low_pct=lo, high_pct=hi))
    return details, summary


def timing(data, start=50, end=135):
    rows = []
    for tag, g in sorted(data.items()):
        changes = {t:g[t][:,0]-g[t-1][:,0] for t in g if t-1 in g}
        for k, label in [(1,'X'), (2,'Y')]:
            s = np.arange(start, end)
            def corr(a,b):
                return np.corrcoef(a,b)[0,1]
            x = [changes[t][k] for t in s]
            y = [changes[t][0] for t in s]
            rows.append(dict(packet=tag,candidate=label, same=corr(x,y),
                candidate_first=corr(x,[changes[t+1][0] for t in s]),
                group_first=corr(y,[changes[t+1][k] for t in s])))
    return rows


def main():
    if LOCK.exists():
        raise SystemExit('Existing lock directory. Preserve it and use a fresh extraction.')
    data = panel()
    preds = fit(data)
    details, stats = metrics(preds)
    LOCK.mkdir()
    files = {'predictions.csv':preds,'packets.csv':details,
             'summary.csv':stats, 'timing.csv':timing(data)}
    for f, rows in files.items():
        save(LOCK / f, rows)
    save(LOCK / 'hashes.csv', [dict(file=f,sha256=digest(LOCK/f)) for f in files])
    print('Return the locked directory and your blind report. Then stop.')


if __name__ == '__main__':
    main()
