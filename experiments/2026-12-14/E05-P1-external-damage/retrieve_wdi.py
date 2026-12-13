#!/usr/bin/env python3
"""CAMS-E05-P1 step 2: retrieve the four WDI series as annual observations.

Two routes, same output (wdi_observations.csv: iso3, indicator, year, value):

  python3 -I retrieve_wdi.py api  <crosswalk.csv> <out_dir>
      World Bank Indicators API v2, source 2 (WDI), one request per indicator.
  python3 -I retrieve_wdi.py bulk <WDICSV.csv>  <crosswalk.csv> <out_dir>
      The WDI bulk CSV (WDI_CSV.zip from the World Bank DataBank download page).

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
    cs = codes(xw); rows = []; log = {'route': 'api', 'utc': datetime.datetime.utcnow().isoformat(), 'requests': []}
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


def bulk(path, xw, out):
    cs = set(codes(xw)); rows = []
    h = hashlib.sha256(open(path, 'rb').read()).hexdigest()
    with open(path, newline='', encoding='utf-8-sig') as f:
        rd = csv.DictReader(f)
        for r in rd:
            if r['Country Code'] in cs and r['Indicator Code'] in IND:
                for y in range(YEARS[0], YEARS[1] + 1):
                    v = r.get(str(y), '')
                    if v not in ('', None):
                        rows.append([r['Country Code'], r['Indicator Code'], y, float(v)])
    write(out, rows, {'route': 'bulk', 'file': os.path.basename(path), 'file_sha256': h,
                      'utc': datetime.datetime.utcnow().isoformat()})


if __name__ == '__main__':
    os.makedirs(sys.argv[-1], exist_ok=True)
    if sys.argv[1] == 'api':
        api(sys.argv[2], sys.argv[3])
    else:
        bulk(sys.argv[2], sys.argv[3], sys.argv[4])
