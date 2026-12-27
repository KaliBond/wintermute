"""Scoring differences between run setups, computed from the raw passes.

Run from the repo root:  python reports/seven-countries-scoring-differences-2026-12/differences.py
Writes data/*.csv. Needs pandas and numpy.

Every gap is the mean over shared node-years of (first run minus second run). Its standard error
comes from the spread of the five pass means in each run, so it covers scorer variation only.
Conditions are JUNO v1.2-Final labels computed from each run's mean raw scores.
"""
import glob
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
FAMILY = os.path.join(HERE, '..', '..', 'camnations-family')
OLD = os.path.join(FAMILY, 'camnationsm5n_claude_2026-12')
NEW = os.path.join(FAMILY, 'camnationsm5n_opus56_2026-12-27')
DIMS = ['Coherence', 'Capacity', 'Stress', 'Abstraction']
COLS = DIMS + ['Node Value']
NODES = ['Helm', 'Shield', 'Lore', 'Stewards', 'Craft', 'Hands', 'Archive', 'Flow']
ERAS = {1880: ([1879, 1899, 1945, 1990, 2026], ['1880-1899', '1900-1945', '1946-1990', '1991-2026']),
        1800: ([1799, 1849, 1899, 1945, 1990, 2026],
               ['1800-1849', '1850-1899', '1900-1945', '1946-1990', '1991-2026'])}

RUNS = {  # key: (raw pass files, label)
    'A': (f'{OLD}/denmark_1880_2026/raw/*/1880_2026.csv', 'Denmark, Opus 5.5, December setup, from 1880'),
    'B': (f'{NEW}/denmark_1880_2026_december_setup/raw/*/1880_2026.csv',
          'Denmark, Opus 5.6, December setup, from 1880'),
    'T': (f'{NEW}/denmark_1800_2026_december_setup/raw/*/1800_2026.csv',
          'Denmark, Opus 5.6, December setup, from 1800'),
    'C': (f'{NEW}/seven_countries_1800_2026_revised_setup/raw/dk_*/1800_2026.csv',
          'Denmark, Opus 5.6, revised setup, from 1800'),
    'China old': (f'{OLD}/china_1800_2026/raw/*/1800_2026.csv', 'China, Opus 5.5, December setup'),
    'China new': (f'{NEW}/china_egypt_1800_2026_december_setup/raw/cn_*/1800_2026.csv',
                  'China, Opus 5.6, December setup'),
    'Egypt old': (f'{OLD}/egypt_1800_2026/raw/*/1800_2026.csv', 'Egypt, Opus 5.5, December setup'),
    'Egypt new': (f'{NEW}/china_egypt_1800_2026_december_setup/raw/eg_*/1800_2026.csv',
                  'Egypt, Opus 5.6, December setup'),
}
PAIRS = [  # (first, second, what differs, first year)
    ('B', 'A', 'Denmark: scorer model', 1880), ('China new', 'China old', 'China: scorer model', 1800),
    ('Egypt new', 'Egypt old', 'Egypt: scorer model', 1800), ('T', 'B', 'Denmark: start year', 1880),
    ('C', 'T', 'Denmark: revised setup', 1880), ('C', 'A', 'Denmark: all changes', 1880)]


def load(pattern):
    passes = []
    for path in sorted(glob.glob(pattern)):
        x = pd.read_csv(path).set_index(['Year', 'Node'])[DIMS].apply(pd.to_numeric, errors='coerce')
        x['Node Value'] = x.Coherence + x.Capacity - x.Stress + .5 * x.Abstraction
        passes.append(x)
    assert len(passes) == 5, (pattern, len(passes))
    return passes


def condition(scores):
    """JUNO v1.2-Final label for one society-year; the rules of core/juno-v12.js."""
    c, k, s, a = scores.T
    v, d = c + k - s + .5 * a, k - s
    act = a * c / 100 * np.sign(d) * np.maximum(abs(d), .1)
    w = np.sqrt((.6 * c + .4 * a) / 10) * 2 ** (-s / 10)
    bonds = np.outer(w, w)
    np.fill_diagonal(bonds, 0)
    mean, low, act, bond = (round(float(z), 6) for z in (v.mean(), v.min(), act.min(), bonds.sum() / 56))
    assert np.isfinite([mean, low, act, bond]).all()
    if mean < 0 and low < -3 and bond < .15:
        return 'Freeze/Collapse'
    if mean < 6 and low < 0 and bond < .2:
        return 'Systemic Crisis'
    if act < -.65:
        return 'Phantom Type II'
    if low < 4:
        return 'Local Node Failure'
    if mean > 10 and low > 5 and bond > .28 and act > -.25:
        return 'Stable Adaptive'
    return 'Strained' if mean >= 4 else 'Unclassified'


def main():
    passes = {k: load(p) for k, (p, _) in RUNS.items()}
    mean = {k: pd.concat(v).groupby(level=[0, 1]).mean() for k, v in passes.items()}
    # As in the published files, a mean needs at least three scorers; conditions need all eight nodes.
    scored = {k: mean[k].where(pd.concat(v).groupby(level=[0, 1]).count() >= 3) for k, v in passes.items()}
    gaps, nodes, eras, shape, yearly = [], [], [], [], {}
    for a, b, what, y0 in PAIRS:
        pa, pb = ([x.loc[y0:] for x in passes[k]] for k in (a, b))
        ma, mb = mean[a].loc[y0:], mean[b].loc[y0:]
        g = ma - mb
        row = {'what differs': what, 'first run': RUNS[a][1], 'second run': RUNS[b][1]}
        for q in COLS:
            sa, sb = ([x[q].mean() for x in p] for p in (pa, pb))
            row[q] = g[q].mean()
            row[q + ' SE'] = np.sqrt(np.var(sa, ddof=1) / 5 + np.var(sb, ddof=1) / 5)
        gaps.append(row)
        nodes.append({'what differs': what, **g['Node Value'].groupby(level=1).mean().reindex(NODES)})
        ya, yb = (m['Node Value'].groupby(level=0).mean() for m in (ma, mb))
        edges, names = ERAS[y0]
        cut = pd.cut(ya.index, edges, labels=names)
        eras += [{'what differs': what, 'era': e, 'Node Value gap': z}
                 for e, z in (ya - yb).groupby(cut, observed=True).mean().items()]
        la, lb = ({y: condition(x.droplevel(0)[DIMS].reindex(NODES).to_numpy())
                   for y, x in m.groupby(level=0) if x[DIMS].notna().all().all()}
                  for m in (scored[a].loc[y0:], scored[b].loc[y0:]))
        both = sorted(set(la) & set(lb))
        spread = [pd.concat(p)['Node Value'].groupby(level=[0, 1]).agg(np.ptp).mean() for p in (pa, pb)]
        repeat = [np.mean([(x[DIMS].to_numpy()[8:] == x[DIMS].to_numpy()[:-8]).all(1).mean() for x in p])
                  for p in (pa, pb)]
        shape.append({'what differs': what, 'r yearly level': ya.corr(yb), 'r year steps': ya.diff().corr(yb.diff()),
                      'same condition, share of years': np.mean([la[y] == lb[y] for y in both]), 'years': len(both),
                      'Stable Adaptive years, first': sum(la[y] == 'Stable Adaptive' for y in both),
                      'Stable Adaptive years, second': sum(lb[y] == 'Stable Adaptive' for y in both),
                      'lowest year, first': ya.idxmin(), 'lowest year, second': yb.idxmin(),
                      'highest year, first': ya.idxmax(), 'highest year, second': yb.idxmax(),
                      'weakest node, first': ma['Node Value'].groupby(level=1).mean().idxmin(),
                      'weakest node, second': mb['Node Value'].groupby(level=1).mean().idxmin(),
                      'scorer range, first': spread[0], 'scorer range, second': spread[1],
                      'unchanged from year before, first': repeat[0], 'unchanged from year before, second': repeat[1]})
    for k, (_, label) in RUNS.items():
        yearly[label] = mean[k]['Node Value'].groupby(level=0).mean()
    # China: the years December's run labelled Stable Adaptive, read again by the newer model.
    calm = [y for y, x in scored['China old'].groupby(level=0) if x[DIMS].notna().all().all()
            and condition(x.droplevel(0)[DIMS].reindex(NODES).to_numpy()) == 'Stable Adaptive']
    china = pd.DataFrame([{'run': k, 'pass': i + 1, **x.loc[calm][COLS].mean()}
                          for k in ('China old', 'China new') for i, x in enumerate(passes[k])])
    china.round(3).to_csv(f'{HERE}/data/china_stable_years_by_pass.csv', index=False)
    print('\nChina, years labelled Stable Adaptive in December:', calm, '\n' + china.round(2).to_string())
    levels = pd.read_csv(f'{NEW}/seven_countries_1800_2026_revised_setup/derived/year_metrics.csv')
    late = levels[levels.Year >= 1880].groupby('Society').V_mean.mean().sort_values(ascending=False)
    out = {'gaps': gaps, 'gaps_by_node': nodes, 'gaps_by_era': eras, 'shape_and_conditions': shape}
    os.makedirs(f'{HERE}/data', exist_ok=True)
    for name, rows in out.items():
        pd.DataFrame(rows).round(3).to_csv(f'{HERE}/data/{name}.csv', index=False)
        print(f'\n== {name}\n' + pd.DataFrame(rows).round(2).drop(columns=['first run', 'second run'], errors='ignore').T.to_string())
    pd.DataFrame(yearly).round(3).to_csv(f'{HERE}/data/yearly_node_value.csv')
    late.round(3).to_csv(f'{HERE}/data/seven_mean_1880_2026.csv')
    print('\n== seven countries, mean Node Value 1880-2026\n' + late.round(2).to_string())


if __name__ == '__main__':
    main()
