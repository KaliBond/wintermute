"""Rebuild or verify the exploratory CAMS-GEO-001 calculations offline."""
import argparse
import csv
from itertools import permutations, product
from pathlib import Path

import numpy as np

from prepare import COUNTRIES, INPUT, NODES, ROOT, as_csv, check

C = len(COUNTRIES)
FOREIGN = np.array([[i for i in range(C) if i != j] for j in range(C)])
ALIASES = {'United States': 'USA', 'Russian Federation': 'Russia',
           'Iran, Islamic Rep.': 'Iran'}
YEARS = np.arange(1800, 2027)
ORIGINS = np.arange(2001, 2025)
SEED = 20261221
DRAWS = 5000


def rows(name):
    with (INPUT / name).open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def read_stress():
    # Explicit year and node keys. Do not bridge missing periods.
    s = np.full((len(YEARS), C, len(NODES)), np.nan)
    for row in rows('stress.csv'):
        y = int(row['year'])
        i = COUNTRIES.index(row['society'])
        check(y in YEARS and int(row['min_n_eff']) >= (3 if y == 2026 else 5), row)
        check(np.isnan(s[y-1800, i]).all(), 'Duplicate society-year')
        s[y-1800, i] = [float(row[n]) for n in NODES]
    check(((s >= 0) & (s <= 10)).all(), 'Missing or invalid Stress score')
    return s


def trade():
    # Rows are importers, columns are foreign suppliers. Units of 10 percentage points.
    weights = {}
    for r in rows('wits.csv'):
        yr, j = int(r['year']), COUNTRIES.index(r['recipient'])
        check((yr, j) not in weights, 'Repeated WITS row')
        v = np.zeros(C)
        last = 100
        for k in range(1, 6):
            label = r[f'partner_{k}']
            name = ALIASES.get(label, label)
            share = float(r[f'share_{k}'])
            check(0 < share <= last, r)
            last = share
            if name in COUNTRIES and name != COUNTRIES[j]:
                i = COUNTRIES.index(name)
                check(v[i] == 0, 'Duplicate supplier')
                v[i] = share / 10
        weights[yr, j] = v
    check(set(weights) == set(product(range(2000, 2021, 5), range(C))), 'WITS coverage')
    return weights


def network(years, weights):
    return np.array([[weights[((int(t)-1)//5*5, j)] for j in range(C)] for t in years])


def exposure(change, w):
    # change: origin x source. w: origin x recipient x source.
    other_mean = change[:, FOREIGN].mean(axis=2)
    return (w * (change[:, None, :] - other_mean[:, :, None])).sum(axis=2)


def variables(flow, origins, w, timing=0):
    # Origin t, target t+1. timing=1 and 2 use unavailable information as diagnostics.
    idx = origins - 1800
    check(idx.min() >= 1 and idx.max() + max(1, timing) < len(flow), 'Date range')
    level = flow[idx]
    own = level - flow[idx-1]
    target = flow[idx+1] - level
    change = flow[idx+timing] - flow[idx+timing-1]
    x = exposure(change, w)
    check(np.isfinite([level, own, target, x]).all(), 'Incomplete time window')
    return level, own, target, x


def demean(a):
    return a - a.mean(axis=0, keepdims=True) - a.mean(axis=1, keepdims=True) + a.mean()


def residual(a, z):
    return a - z @ np.linalg.lstsq(z, a, rcond=None)[0]


def estimate(level, own, target, x):
    z = np.column_stack([demean(v).ravel() for v in (level, own)])
    y0, x0 = (residual(demean(v).ravel(), z) for v in (target, x))
    xx, yy, xy = x0 @ x0, y0 @ y0, x0 @ y0
    check(min(xx, yy) > 1e-10, 'No residual variation')
    return xy / xx, xy / np.sqrt(xx * yy)


def block_interval(values, size):
    n = len(values[0])
    rng = np.random.default_rng(SEED + size)
    starts = rng.integers(n, size=(DRAWS, (n + size - 1) // size))
    ix = ((starts[:, :, None] + np.arange(size)) % n).reshape(DRAWS, -1)[:, :n]
    # Refit including both fixed effects, with all four recipients resampled together.
    slopes = [estimate(*(a[k] for a in values))[0] for k in ix]
    return np.quantile(slopes, [0.025, 0.975])


def rewire(w, assignment):
    # Each importer gets one constant permutation of its three foreign source histories.
    altered = np.zeros_like(w)
    for j, src in enumerate(FOREIGN):
        altered[:, j, src] = w[:, j, src[list(assignment[j])]]
    return altered


def randomisation(flow, w, timing, preserve):
    values = variables(flow, ORIGINS, w, timing)
    idx = ORIGINS + timing - 1800
    delta = flow[idx] - flow[idx - 1]
    observed = estimate(*values)[1]
    scores = []
    maps = set()
    for a in product(list(permutations(range(3))), repeat=C):
        if preserve == 'recipient':
            changed = rewire(w, a)
        else:
            changed = rewire(w.swapaxes(1, 2), a).swapaxes(1, 2)
        maps.add(changed.tobytes())
        x = exposure(delta, changed)
        scores.append(estimate(*values[:3], x)[1])
    scores = np.array(scores)
    check(np.isclose(scores[0], observed), 'Identity reassignment failed')
    return ['same_year' if timing else 'supplier_first', preserve, observed,
            len(scores), len(maps), int((scores >= observed - 1e-10).sum()),
            int((np.abs(scores) >= abs(observed)-1e-10).sum()),
            *np.quantile(scores, [0.025, 0.5, 0.975])]


def sign_counts(flow, w):
    # Count each ordered pair-year once. An unchanged score is its own outcome.
    counts = []
    foreign = ~np.eye(C, dtype=bool)
    for offset, label in enumerate(['supplier_first', 'same_year']):
        idx = ORIGINS - 1800
        supplier = np.sign(flow[idx+offset] - flow[idx+offset-1])[:, None, :]
        recipient = np.sign(flow[idx+1] - flow[idx])[:, :, None]
        for top, group in [(True, 'listed'), (False, 'unlisted')]:
            mask = foreign & ((w > 0) == top)
            for change, status in [(-1, 'fell'), (0, 'flat'), (1, 'rose')]:
                valid = mask & (supplier == change)
                counts.append([label, group, status, valid.sum(),
                               *[(valid & (recipient == i)).sum() for i in (-1, 0, 1)]])
    return counts


def channels(stress, w):
    flow = stress[:, :, NODES.index('Flow')]
    result = []
    for offset, label in enumerate(['supplier_first', 'same_year']):
        x = variables(flow, ORIGINS, w, offset)[3]
        for k, node in enumerate(NODES):
            controls = variables(stress[:, :, k], ORIGINS, w)[:3]
            result.append([label, node, *estimate(*controls, x)])
    return result


def forecast(values, origins=ORIGINS, train=10):
    level, own, target, x = values
    # Each importing society gets its own intercept. Fit pooled slopes.
    dummies = np.broadcast_to(np.eye(C), (*level.shape, C))
    common = own[:, FOREIGN].mean(axis=2)
    base = np.dstack((dummies, level, own, common))
    enriched = np.dstack((base, x))
    preds = np.empty((*target[train:].shape, 2))
    records = []
    for k in range(train, len(origins)):
        for m, design in enumerate((base, enriched)):
            z = design[:k].reshape(k*C, -1)
            coef, _, rank, _ = np.linalg.lstsq(z, target[:k].ravel(), rcond=None)
            check(rank == z.shape[1], 'Singular forecast model')
            preds[k-train, :, m] = design[k] @ coef
        for j, country in enumerate(COUNTRIES):
            records.append([origins[k]+1, country, target[k, j], *preds[k-train, j]])
    errors = preds - target[train:, :, None]
    rmse = np.sqrt((errors**2).mean(axis=0))
    gain = 100 * (1 - rmse[:, 1]/rmse[:, 0])
    summary = [[c, len(errors), *rmse[i], gain[i]] for i, c in enumerate(COUNTRIES)]
    pooled = np.sqrt((errors**2).mean(axis=(0, 1)))
    summary.append(['Pooled', len(errors)*C, *pooled, 100*(1-pooled[1]/pooled[0])])
    summary.append(['Mean of four gains', len(errors)*C, '', '', gain.mean()])
    return records, summary


def pairs(stress):
    # First differences. Country-wide movement is also removed in a second calculation.
    result = []
    for first in (1800, 2000):
        delta = np.diff(stress[first-1800:2025-1800+1], axis=0)
        for k, name in enumerate((*NODES, 'Mean')):
            if name == 'Mean':
                x = delta.mean(axis=2)
            else:
                x = delta[:, :, k]
                rel = x - np.delete(delta, k, axis=2).mean(axis=2)
            for i, j in permutations(range(C), 2):
                def cor(z, lag):
                    return np.corrcoef(z[:len(z)-lag, i], z[lag:, j])[0, 1]
                extra = ['',''] if name == 'Mean' else [cor(rel, 0), cor(rel, 1)]
                result.append([first, 2025, name, COUNTRIES[i], COUNTRIES[j],
                               len(x), len(x)-1, cor(x, 0), cor(x, 1), *extra])
    return result


def table(header, records):
    def fmt(v):
        if isinstance(v, (np.floating, float)):
            check(np.isfinite(v), 'Non-finite output')
            return f'{v:.6f}' if abs(v) >= 0.0000005 else '0.000000'
        return v
    return as_csv(header.split(), [[fmt(v) for v in row] for row in records])


def analysis():
    stress = read_stress()
    flow = stress[:, :, NODES.index('Flow')]
    weights = trade()
    w = network(ORIGINS, weights)
    values = variables(flow, ORIGINS, w)
    records = []
    for k, t in enumerate(ORIGINS):
        for j, c in enumerate(COUNTRIES):
            records.append([t, t+1, (t-1)//5*5, c, *[v[k, j] for v in values],
                            *(w[k, j] * 10)])
    variants = []
    def add(label, data, dates, n=C):
        variants.append([label, min(dates)+1, max(dates)+1, len(dates), n,
                         *estimate(*data)])
    add('main', values, ORIGINS)
    intervals = [[size, DRAWS, SEED+size, *block_interval(values, size)] for size in (2, 4, 6)]
    for offset, label in enumerate(['supplier_first', 'same_year', 'recipient_first']):
        add(label+'_matched', variables(flow, ORIGINS[:-1], w[:-1], offset), ORIGINS[:-1])
    for offset, label in enumerate(['supplier_first', 'same_year']):
        if offset:
            add(label, variables(flow, ORIGINS, w, offset), ORIGINS)
        k = ORIGINS + offset - 1800
        delta = flow[k] - flow[k-1]
        raw = (w * delta[:, None, :]).sum(axis=2)
        add(label + '_uncentred', (*values[:3], raw), ORIGINS)
        for i, c in enumerate(COUNTRIES):
            reduced = w.copy()
            reduced[:, :, i] = 0
            add(label + '_zero_weight_' + c, variables(flow, ORIGINS, reduced, offset), ORIGINS)
        keep = ~np.isin(ORIGINS, [2019, 2020, 2021])
        if offset:
            add(label + '_no_2020_scores', variables(flow, ORIGINS[keep], w[keep], offset), ORIGINS[keep])
    for label, mask in [('no_2020_scores', ~np.isin(ORIGINS, [2019, 2020, 2021])),
                        ('first_half', ORIGINS < 2013), ('second_half', ORIGINS >= 2013)]:
        add(label, tuple(v[mask] for v in values), ORIGINS[mask])
    for j, c in enumerate(COUNTRIES):
        add('without_recipient_' + c, tuple(np.delete(v, j, 1) for v in values), ORIGINS, C-1)
    add('binary_weights', variables(flow, ORIGINS, (w > 0).astype(float)), ORIGINS)
    relative = flow - np.delete(stress, NODES.index('Flow'), 2).mean(axis=2)
    add('flow_minus_other_seven', variables(relative, ORIGINS, w), ORIGINS)
    alt = rows('iran_sensitivity.csv')
    short = ORIGINS[ORIGINS >= 2011]
    add('Iran_r2_common_period', variables(flow, short, network(short, weights)), short)
    for name in ('Iran_r1', 'Batched', 'Rescored'):
        z = flow.copy()
        z[:, -1] = np.nan
        for row in alt:
            if row['series'] == name:
                ix = int(row['year']) - 1800
                check(np.isnan(z[ix, -1]), 'Duplicate alternative year')
                z[ix, -1] = float(row['Flow'])
        if name == 'Iran_r1':
            add(name + '_full', variables(z, ORIGINS, w), ORIGINS)
        add(name + '_common_period', variables(z, short, network(short, weights)), short)
    forecasts, gains = forecast(values)
    coverage = [[c, (w[:, :, i] > 0).sum(), (w[:, :, i].sum() / w.sum()) * 100]
                for i, c in enumerate(COUNTRIES)]
    return {
        'modern_panel.csv': table('origin target vintage recipient S_t dS_t dS_next X_t '
                                  'USA_pct China_pct Russia_pct Iran_pct', records),
        'sensitivity.csv': table('variant first_target last_target n_years n_recipients slope partial_r', variants),
        'intervals.csv': table('block_years draws seed slope_p025 slope_p975', intervals),
        'rewiring.csv': table('timing preserved actual_partial_r assignments distinct_networks '
                              'ge_actual ge_abs_actual p025 median p975',
                              [randomisation(flow, w, k, keep) for k in (0, 1)
                               for keep in ('recipient', 'supplier')]),
        'coverage.csv': table('supplier linked_pair_years pct_of_modelled_weight', coverage),
        'signs.csv': table('timing group supplier_change pairs recipient_fell recipient_flat recipient_rose',
                           sign_counts(flow, w)),
        'channels.csv': table('timing recipient_node slope partial_r', channels(stress, w)),
        'forecasts.csv': table('target recipient actual_dS baseline_dS with_links_dS', forecasts),
        'forecast_summary.csv': table('unit cases baseline_RMSE with_links_RMSE gain_pct', gains),
        'pairs.csv': table('start end measure source recipient n_same n_lag r_same r_lag '
                           'r_relative_same r_relative_lag', pairs(stress))
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', action='store_true', help='regenerate the tables instead of checking')
    args = parser.parse_args()
    outputs = analysis()
    for name, content in outputs.items():
        path = ROOT / 'results' / name
        if args.write:
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(content.encode('utf-8'))
        check(path.read_text(encoding='utf-8') == content, f'Different output: {name}')
    print(f'{len(outputs)} tables verified.')
    for name in ('sensitivity.csv', 'intervals.csv', 'rewiring.csv', 'forecast_summary.csv'):
        print(outputs[name])


if __name__ == '__main__':
    main()
