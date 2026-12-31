"""Check pinned Wintermute sources and rebuild the compact CAMS extracts.

Run with --source DIR containing files named as in inputs/sources.csv, or
--fetch for in-memory downloads from the recorded GitHub commits.
Default: compare only. Pass --write to replace the derived inputs.
"""
import argparse
import csv
import hashlib
import io
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parent
INPUT = ROOT / 'inputs'
NODES = ('Helm', 'Shield', 'Lore', 'Stewards', 'Craft', 'Hands', 'Archive', 'Flow')
COUNTRIES = ('USA', 'China', 'Russia', 'Iran')
GITHUB = 'https://raw.githubusercontent.com/KaliBond/wintermute/'


def as_csv(header, rows):
    out = io.StringIO()
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(header)
    writer.writerows(rows)
    return out.getvalue()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read_sources(directory):
    data = {}
    with (INPUT / 'sources.csv').open(encoding='utf-8', newline='') as f:
        manifest = list(csv.DictReader(f))
    for item in manifest:
        name = item['name']
        if directory is not None:
            buf = (directory / name).read_bytes()
        else:
            url = GITHUB + item['commit'] + '/' + item['path']
            with urllib.request.urlopen(url, timeout=60) as fp:
                buf = fp.read()
        obj = b'blob %d\0' % len(buf) + buf
        check(hashlib.sha1(obj).hexdigest() == item['blob'], f'Git blob mismatch in {name}')
        rows = csv.DictReader(io.StringIO(buf.decode('utf-8-sig')))
        series = name.split('.')[0].removesuffix('_env')
        society = series if series in COUNTRIES else 'Iran'
        quarterly = series in ('Batched', 'Rescored')
        records = {}
        for row in rows:
            if row['Society'].startswith('#'):
                continue
            key = (row['Year'], row['Node'])
            check(row['Society'] == society and key not in records, f'{name} {key}')
            if 'Stress' in row:
                check(0 <= float(row['Stress']) <= 10, f'{name} {key} Stress')
            else:
                check(3 <= int(row['n_eff']) <= 5, f'{name} {key} pass count')
            records[key] = row
        periods = ([f'{y}Q{q}' for y in range(2010, 2027) for q in range(1, 5)]
                   if quarterly else list(map(str, range(1800, 2027))))
        check(set(records) == {(p, n) for p in periods for n in NODES}, f'{name} keys')
        data[name[:-4]] = records
    return data


def make_inputs(data):
    stress, alternative, audit = [], [], []
    for c in COUNTRIES:
        for y in range(1800, 2027):
            values = [data[c][str(y), n]['Stress'] for n in NODES]
            nn = [int(data[c + '_env'][str(y), n]['n_eff']) for n in NODES]
            check(y == 2026 or min(nn) == 5, f'{c} {y} incomplete')
            stress.append([c, y, *values, min(nn)])
    for label in ('Iran_r1', 'Batched', 'Rescored'):
        annual = label == 'Iran_r1'
        for y in range(2000 if annual else 2010, 2026):
            key = str(y) if annual else f'{y}Q4'
            alternative.append([label, y, data[label][key, 'Flow']['Stress']])
    for label in ('Iran', 'Batched', 'Rescored'):
        periods = ['2026'] if label == 'Iran' else ['2021Q3', '2021Q4', '2026Q4']
        for p in periods:
            v = [float(data[label][p, n]['Node Value']) for n in NODES]
            cells = []
            for node in ('Shield', 'Flow'):
                row = data[label][p, node]
                env = data[label + '_env'][p, node]
                cells.extend([row['Node Value'], env['V_min'], env['V_max']])
            audit.append([label, p, f'{sum(v) / 8:.4f}', *cells])
    return {
        'stress.csv': as_csv(['society', 'year', *NODES, 'min_n_eff'], stress),
        'iran_sensitivity.csv': as_csv(['series', 'year', 'Flow'], alternative),
        'iran_versions.csv': as_csv(['series', 'period', 'mean_V', 'Shield_V', 'Shield_min',
                                     'Shield_max', 'Flow_V', 'Flow_min', 'Flow_max'], audit)
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument('--source', type=Path)
    src.add_argument('--fetch', action='store_true')
    parser.add_argument('--write', action='store_true')
    args = parser.parse_args()
    result = make_inputs(read_sources(args.source))
    for name, body in result.items():
        path = INPUT / name
        if args.write:
            path.write_bytes(body.encode('utf-8'))
        check(path.read_text(encoding='utf-8') == body, f'Extract differs: {name}')
    print('Verified all source blobs, panel keys and three CAMS extracts.')


if __name__ == '__main__':
    main()
