"""Bind ten CAMS yearly ensemble runs into one long-format panel, 1976-2026.

Run from the repository root:  python analysis/bound_panel_10_1976_2026/build_panel.py
Reads the ten ENS/ENV pairs listed in SOURCES, keeps 1976-2026, skips '#' notes rows,
recomputes Node Value (check) and JUNO v1.2-Final Bond Strength and system diagnostics,
and writes the panel files beside this script. Raw C/K/S/A are never changed.
"""
import csv, io, os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.dirname(os.path.abspath(__file__))
Y0, Y1 = 1976, 2026
NODES = ['Helm', 'Shield', 'Lore', 'Stewards', 'Craft', 'Hands', 'Archive', 'Flow']
CD = 'cleaned_datasets/'
# (society label in source, region, ENS, ENV, part-file boundaries inside the window)
SOURCES = [
    ('USA', 'North America', 'USA_ENS_1800_2026_claude_m5n.csv', 'USA_ENV_1800_2026_claude_m5n.csv', [2000]),
    ('China', 'East Asia', 'China_ENS_1800_2026_claude_m5n.csv', 'China_ENV_1800_2026_claude_m5n.csv', [2000]),
    ('Vietnam', 'Southeast Asia', 'Vietnam_ENS_1800_2026_claude_m5n.csv', 'Vietnam_ENV_1800_2026_claude_m5n.csv', [2000]),
    ('Australia', 'Oceania', 'Australia_ENS_1800_2026_claude_m5n.csv', 'Australia_ENV_1800_2026_claude_m5n.csv', [1985, 2012]),
    ('Russia', 'Eurasia', 'Russia_ENS_1800_2026_claude_m5n.csv', 'Russia_ENV_1800_2026_claude_m5n.csv', [2000]),
    ('Germany', 'Western and Central Europe', 'Germany_ENS_1800_2026_claude_m5n.csv', 'Germany_ENV_1800_2026_claude_m5n.csv', [1985, 2012]),
    ('Türkiye', 'Eastern Mediterranean', 'Turkiye_ENS_1800_2026_claude_m5n.csv', 'Turkiye_ENV_1800_2026_claude_m5n.csv', [1985, 2010]),
    ('Iran', 'West Asia', 'Iran_ENS_1800_2026_claude_m5n_r2.csv', 'Iran_ENV_1800_2026_claude_m5n_r2.csv', [1993, 2014]),
    ('Egypt', 'North Africa', 'Egypt_ENS_1800_2026_claude_m5n.csv', 'Egypt_ENV_1800_2026_claude_m5n.csv', [2000]),
    ('South Africa', 'Southern Africa', 'SouthAfrica_ENS_1800_2026_claude_m5n.csv', 'SouthAfrica_ENV_1800_2026_claude_m5n.csv', [2013]),
]
ENV_COLS = ['C_sd', 'K_sd', 'S_sd', 'A_sd', 'V_range', 'V_min', 'V_max', 'n_eff', 'NA_rate', 'bond_n']


def read(path):
    data, notes = [], []
    with open(os.path.join(ROOT, path), encoding='utf-8-sig', newline='') as f:
        rows = list(csv.reader(f))
    header = rows[0]
    for r in rows[1:]:
        if not r or not any(x.strip() for x in r):
            continue
        if r[0].lstrip().startswith('#'):
            notes.append(r[0])
        else:
            data.append(dict(zip(header, r)))
    return data, notes


def juno(rows):
    """rows: 8 dicts in NODES order with float C,K,S,A. Returns (bs, block2 dict)."""
    C = np.array([r['C'] for r in rows]); K = np.array([r['K'] for r in rows])
    S = np.array([r['S'] for r in rows]); A = np.array([r['A'] for r in rows])
    V = np.array([r['V'] for r in rows])
    q = (0.6 * C + 0.4 * A) / 10.0
    B = np.zeros((8, 8))
    for i in range(8):
        for j in range(i + 1, 8):
            B[i, j] = B[j, i] = np.sqrt(q[i] * q[j]) * 2.0 ** (-(S[i] + S[j]) / 10.0)
    bs = B.sum(axis=1) / 7
    L = np.diag(B.sum(axis=1)) - B
    lam2 = float(np.sort(np.linalg.eigvalsh(L))[1])
    hv, av = V[NODES.index('Helm')], V[NODES.index('Archive')]
    return bs, dict(B_mean=float(bs.mean()), lam2=lam2,
                    HA_coupling=max(0.0, 1 - abs(hv - av) / 6), JUNO_v12=max(0.0, (0.35 - bs.mean()) * 2),
                    V_mean=float(V.mean()), V_min=float(V.min()), sigma_V=float(V.std(ddof=0)))


def basin(vm, sv):
    if vm > 12 and sv > 3: return 'Praetorian/Mobilization'
    if vm > 6 and sv > 3: return 'Pre-Crisis Warning'
    if vm <= 6 and sv > 3: return 'Systemic Crisis'
    if vm <= 6 and sv <= 2.5: return 'Managed Decline'
    return 'Stable/Undefined'


ens_out, env_out, sys_out, summ, checks, src_notes = [], [], [], [], [], []
for soc, region, ensf, envf, bounds in SOURCES:
    E, _ = read(CD + ensf)
    V_, notes = read(CD + envf)
    src_notes.append((soc, envf, notes))
    E = {(int(r['Year']), r['Node']): r for r in E if r['Year'].strip().isdigit() and Y0 <= int(r['Year']) <= Y1}
    Vd = {(int(r['Year']), r['Node']): r for r in V_ if r['Year'].strip().isdigit() and Y0 <= int(r['Year']) <= Y1}
    gaps = [y for y in range(Y0, Y1 + 1) if any((y, n) not in E or (y, n) not in Vd for n in NODES)]
    na_cells, nv_mismatch, nv_maxdiff = 0, 0, 0.0
    prev_sig = None
    yr_stats = []
    for y in range(Y0, Y1 + 1):
        rows = []
        for n in NODES:
            r = E[(y, n)]
            vals = {}
            for k, c in (('C', 'Coherence'), ('K', 'Capacity'), ('S', 'Stress'), ('A', 'Abstraction')):
                try: vals[k] = float(r[c])
                except ValueError: vals[k] = float('nan'); na_cells += 1
            vals['V'] = round(vals['C'] + vals['K'] - vals['S'] + 0.5 * vals['A'] + 1e-9, 1)
            src_v = float(r['Node Value'])
            d = abs(src_v - vals['V'])
            nv_maxdiff = max(nv_maxdiff, d)
            if d > 0.051: nv_mismatch += 1
            vals['raw'] = r
            rows.append(vals)
        bs, b2 = juno(rows)
        for i, (n, vals) in enumerate(zip(NODES, rows)):
            r = vals['raw']
            ens_out.append([soc, y, n, r['Coherence'], r['Capacity'], r['Stress'], r['Abstraction'],
                            f"{vals['V']:.1f}", f"{bs[i]:.4f}"])
            ev = Vd[(y, n)]
            env_out.append([soc, y, n] + [ev.get(c, '') for c in ENV_COLS])
        t1 = b2['V_min'] < 4.0; t2 = b2['JUNO_v12'] > 0.1
        t3 = prev_sig is not None and abs(b2['sigma_V'] - prev_sig) > 0.5
        prev_sig = b2['sigma_V']
        vr = np.mean([float(Vd[(y, n)]['V_range']) for n in NODES])
        sys_out.append([soc, y, f"{b2['B_mean']:.4f}", f"{b2['lam2']:.4f}", f"{b2['HA_coupling']:.4f}",
                        f"{b2['JUNO_v12']:.4f}", f"{b2['V_mean']:.3f}", f"{b2['V_min']:.3f}", f"{b2['sigma_V']:.4f}",
                        t1, t2, t3, t1 or t2 or t3, basin(b2['V_mean'], b2['sigma_V']), f"{vr:.3f}"])
        yr_stats.append((y, b2['V_mean'], b2['B_mean'], vr))
    vm = np.array([s[1] for s in yr_stats])
    steps = {yr_stats[i][0]: vm[i] - vm[i - 1] for i in range(1, len(vm))}
    ranked = sorted(steps, key=lambda y: -abs(steps[y]))
    seam_txt = '; '.join(f"{b - 1}->{b} {steps[b]:+.2f} (rank {ranked.index(b) + 1} of {len(steps)})" for b in bounds)
    big = '; '.join(f"{y} {steps[y]:+.2f}" for y in ranked[:3])
    i_min, i_max = int(vm.argmin()), int(vm.argmax())
    summ.append([soc, region, f"{vm.mean():.2f}", f"{vm.min():.2f}", yr_stats[i_min][0], f"{vm.max():.2f}",
                 yr_stats[i_max][0], f"{np.mean([s[2] for s in yr_stats]):.4f}",
                 f"{np.mean([s[3] for s in yr_stats]):.2f}", ensf, envf])
    checks.append(dict(soc=soc, gaps=gaps, na=na_cells, nv_mismatch=nv_mismatch, nv_maxdiff=nv_maxdiff,
                       seams=seam_txt, big=big))

stem = 'CAMS_panel10_1976_2026'
ENS_H = ['Society', 'Year', 'Node', 'Coherence', 'Capacity', 'Stress', 'Abstraction', 'Node Value', 'Bond Strength']
ENV_H = ['Society', 'Year', 'Node'] + ENV_COLS
SYS_H = ['Society', 'Year', 'B_mean', 'lam2', 'HA_coupling', 'JUNO_v12', 'V_mean', 'V_min', 'sigma_V',
         'Tier1', 'Tier2', 'Tier3', 'FC2_pos', 'Attractor', 'V_range_mean']
SUM_H = ['Society', 'Region', 'V_mean_mean', 'V_mean_min', 'Year_of_min', 'V_mean_max', 'Year_of_max',
         'B_mean_mean_v12', 'V_range_mean', 'Source_ENS', 'Source_ENV']


def write(name, header, rows, notes=None):
    with open(os.path.join(OUT, name), 'w', encoding='utf-8', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(header); w.writerows(rows)
        for line in notes or []:
            w.writerow([line] + [''] * (len(header) - 1))


write(f'{stem}_ENS.csv', ENS_H, ens_out)
write(f'{stem}_system_juno_v12.csv', SYS_H, sys_out)
write(f'{stem}_summary.csv', SUM_H, summ)
with open(os.path.join(OUT, 'checks.txt'), 'w', encoding='utf-8') as f:
    for c in checks:
        f.write(f"{c['soc']}: year gaps {c['gaps'] or 'none'}; NA cells {c['na']}; "
                f"Node Value rows differing from source by more than 0.05: {c['nv_mismatch']} (max diff {c['nv_maxdiff']:.2f}); "
                f"part-file boundaries in window: {c['seams']}; largest steps: {c['big']}\n")

readme = open(os.path.join(OUT, 'README.md'), encoding='utf-8').read().splitlines()
notes = ['# NOTES, NOT DATA. The rows from here down are the README for this panel (analysis/bound_panel_10_1976_2026/README.md), followed by each source envelope\'s own notes.',
         '# Every notes row starts with #. To load only the data, skip rows whose first field starts with #.', '#']
notes += [('# ' + l) if l else '#' for l in readme]
for soc, envf, sn in src_notes:
    notes += ['#', f'# ===== Source notes for {soc}, copied from cleaned_datasets/{envf} =====']
    notes += [l for l in sn if not l.startswith('# NOTES, NOT DATA') and not l.startswith('# Every notes row')]
write(f'{stem}_ENV.csv', ENV_H, env_out, notes)
print('rows', len(ens_out), len(env_out), len(sys_out))
