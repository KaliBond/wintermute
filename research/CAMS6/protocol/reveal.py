"""CAMS6. Run only after returning the original locked output and blind report."""
from blind import ROOT, LOCK, read, save, load, panel, fit, metrics, timing, digest
import numpy as np


def main():
    for folder, fn in [(ROOT,'source_hashes.csv'), (LOCK,'hashes.csv')]:
        for entry in read(folder/fn):
            if digest(folder/entry['file']) != entry['sha256']:
                raise ValueError('File mismatch: '+entry['file'])
    raw = panel()
    preds = read(LOCK/'predictions.csv')
    ref = fit(raw)
    if len(preds) != len(ref):
        raise ValueError('Prediction count changed')
    for a,b in zip(preds,ref):
        if a['packet'] != b['packet'] or any(not np.isclose(float(a[k]),b[k],atol=1e-9,rtol=1e-9)
                                             for k in b if k != 'packet'):
            raise ValueError('Predictions do not reproduce')
    keys = [r for r in read(ROOT/'key.csv') if r['run']=='main']
    names = {r['packet']:r['country'] for r in keys}
    labels = {c:keys[0][c] for c in 'XY'}
    alt = load('alternative.csv')
    old = load('early.csv')
    extra = load('extra.csv')
    if set(names) != set(raw) or [names[t] for t in alt] != ['Sweden']:
        raise ValueError('Wrong key or Swedish alternative')
    if {names[t] for t in old} != {'USA','China','Russia'}:
        raise ValueError('Wrong early extension')
    rows, detail = [], []
    def add(name, results, block=8):
        packets, summary = metrics(results,block)
        for r in packets:
            detail.append(dict(check=name,country=names[r['packet']],**r))
        for r in summary:
            primary = name=='main' and labels[r['candidate']]=='Flow'
            decision = 'diagnostic'
            if primary:
                decision = 'supported' if (r['gain_pct']>=5 and r['positive']>=4
                                            and r['low_pct']>0) else 'not established'
            rows.append(dict(check=name,function=labels[r['candidate']],decision=decision,**r))
    add('main',ref)
    add('block4',ref,4)
    add('block12',ref,12)
    add('1940-1982',[r for r in ref if r['target']<=92])
    add('1983-2025',[r for r in ref if r['target']>92])
    add('Sweden_v1',fit({**raw,**alt}))
    add('clear_changes',fit(raw,mode='clear'))
    add('stress_removed',fit(raw,mode='no_stress'))
    add('1840-1889',fit(old,40,89))
    for t in sorted(raw):
        add('omit_'+names[t],[r for r in ref if r['packet']!=t])
    output = ROOT/'decoded'
    output.mkdir(exist_ok=True)
    save(output/'tests.csv',rows)
    save(output/'country_results.csv',detail)
    save(output/'timing.csv',[dict(country=names[r['packet']],function=labels[r['candidate']],**r)
                               for r in timing(raw)])
    extension = fit({t:{**g,**extra[t]} for t,g in raw.items()},136,136)
    save(output/'2026_descriptive.csv',[dict(country=names[r['packet']],**r) for r in extension])
    save(output/'2025_cases.csv',[dict(country=names[r['packet']],**r) for r in ref if r['target']==135])
    print('See decoded/tests.csv. Only main / Flow can decide the primary question.')


if __name__=='__main__':
    main()
