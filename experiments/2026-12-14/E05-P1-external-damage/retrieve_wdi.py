#!/usr/bin/env python3
"""CAMS-E05-P1 step 2: retrieve the four WDI series as annual observations.

Two routes, same output (wdi_observations.csv: iso3, indicator, year, value):

  python3 -I retrieve_wdi.py api  <crosswalk.csv> <out_dir>
      World Bank Indicators API v2, source 2 (WDI), one request per indicator.
  python3 -I retrieve_wdi.py bulk <csv> [<csv> ...] <crosswalk.csv> <out_dir>
      The WDI bulk CSV (WDICSV.csv), or the four per-indicator CSV downloads
      (API_<indicator>_DS2_en_csv_*.csv) from data.worldbank.org.
  python3 -I retrieve_wdi.py long <wdi_four_indicators_long.csv> <crosswalk.csv> <out_dir>
      A tidy extract of WDICSV.csv with one row per country-year and the four
      series as columns (unemployment, trade_share, manufacturing_share,
      gov_revenue). Values are copied as published.

Writes the raw response(s) or the extracted rows, wdi_observations.csv and
retrieval_log.json (route, URLs or file hash, UTC time, WDI lastupdated).
"""
import csv, hashlib, json, os, sys, time, urllib.request, datetime

IND = ['SL.UEM.TOTL.ZS', 'NE.TRD.GNFS.ZS', 'NV.IND.MANF.ZS', 'GC.REV.XGRT.GD.ZS']
YEARS = (1955, 2026)


def codes(xw):
    return sorted({r['iso3'] for r in csv.DictReader(open(xw))})


def write(out, rows, log):
    rows.sort()
    with open(os.path.join(out, 'wdi_observations.csv'), 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['iso3', 'indicator', 'year', 'value']); w.writerows(rows)
    log['rows'] = len(rows)
    log['observations_sha256'] = hashlib.sha256(open(os.path.join(out, 'wdi_observations.csv'), 'rb').read()).hexdigest()
    json.dump(log, open(os.path.join(out, 'retrieval_log.json'), 'w'), indent=2)
    print(json.dumps(log, indent=2))


def api(xw, out):
    cs = codes(xw); rows = []; log = {'route': 'api', 'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'requests': []}
    for ind in IND:
        url = (f'https://api.worldbank.org/v2/country/{";".join(cs)}/indicator/{ind}'
               f'?source=2&format=json&per_page=20000&date={YEARS[0]}:{YEARS[1]}')
        raw = urllib.request.urlopen(url, timeout=120).read()
        open(os.path.join(out, f'raw_{ind}.json'), 'wb').write(raw)
        meta, data = json.loads(raw)
        assert meta['pages'] == 1, 'pagination not expected'
        log['requests'].append({'url': url, 'sha256': hashlib.sha256(raw).hexdigest(),
                                'lastupdated': meta.get('lastupdated'), 'total': meta.get('total')})
        for d in data or []:
            if d['value'] is not None:
                rows.append([d['countryiso3code'], ind, int(d['date']), float(d['value'])])
        time.sleep(1)
    write(out, rows, log)


def _reader(path):
    """WDI bulk CSV, or a per-indicator download (API_<code>_DS2_*.csv) whose header row follows 4 metadata lines."""
    lines = open(path, newline='', encoding='utf-8-sig').read().splitlines()
    start = next(i for i, l in enumerate(lines) if l.lstrip('"').startswith('Country Name'))
    return csv.DictReader(lines[start:])


def bulk(paths, xw, out):
    cs = set(codes(xw)); rows = []; hashes = {}
    for path in paths:
      hashes[os.path.basename(path)] = hashlib.sha256(open(path, 'rb').read()).hexdigest()
      for r in _reader(path):
            if r['Country Code'] in cs and r['Indicator Code'] in IND:
                for y in range(YEARS[0], YEARS[1] + 1):
                    v = r.get(str(y), '')
                    if v not in ('', None):
                        rows.append([r['Country Code'], r['Indicator Code'], y, float(v)])
    write(out, rows, {'route': 'bulk', 'files_sha256': hashes,
                      'utc': datetime.datetime.now(datetime.timezone.utc).isoformat()})


LONG_COLS = {'unemployment': 'SL.UEM.TOTL.ZS', 'trade_share': 'NE.TRD.GNFS.ZS',
             'manufacturing_share': 'NV.IND.MANF.ZS', 'gov_revenue': 'GC.REV.XGRT.GD.ZS'}


def long(path, xw, out):
    cs = set(codes(xw)); rows = []
    h = hashlib.sha256(open(path, 'rb').read()).hexdigest()
    for r in csv.DictReader(open(path, newline='', encoding='utf-8-sig')):
        if r['iso3'] in cs and YEARS[0] <= int(r['year']) <= YEARS[1]:
            for col, ind in LONG_COLS.items():
                if r[col] not in ('', None):
                    rows.append([r['iso3'], ind, int(r['year']), float(r[col])])
    write(out, rows, {'route': 'long', 'files_sha256': {os.path.basename(path): h},
                      'utc': datetime.datetime.now(datetime.timezone.utc).isoformat()})


if __name__ == '__main__':
    os.makedirs(sys.argv[-1], exist_ok=True)
    if sys.argv[1] == 'api':
        api(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == 'long':
        long(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        bulk(sys.argv[2:-2], sys.argv[-2], sys.argv[-1])
