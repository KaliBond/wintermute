#!/usr/bin/env python3
"""CAMS-E06-P1 v1.1: build the 18 trials and the per-arm randomisation from the sealed BIO-005 files.

Usage: python3 -I build_trials.py <items.csv> <key_cams.csv> <sealed_out_dir>

Writes to sealed_out_dir (kept out of the repository until scoring):
  sealed_key.csv  trial_id, direction, function, decoy_function, source_item, correct_item, decoy_item,
                  correct_position_A, correct_position_B, order_A, order_B
Prints the sha256 of the inputs and of sealed_key.csv.
"""
import csv, hashlib, os, sys
import numpy as np

SEED = 20261218
F = ['Helm', 'Shield', 'Lore', 'Stewards', 'Craft', 'Hands', 'Archive', 'Flow']
DIRS = [('cell', 'colony', 1), ('colony', 'institution', 3), ('institution', 'cell', 5)]
ITEMS_SHA = '87685612c3c88224201bc24185bd4969ffb12c13e43b5921a2fda223d9b268cd'
KEY_SHA = '5659b76125b1a516c52eb9fa1b52dbf08e3f9936ce72e8dca4e652c845e0d4a2'


def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def main(items_p, key_p, out):
    assert sha(items_p) == ITEMS_SHA and sha(key_p) == KEY_SHA, 'input hashes do not match the BIO-005 ledger'
    items = {r['item_id']: r for r in csv.DictReader(open(items_p, encoding='utf-8-sig'))}
    node = {r['item_id']: r['node'] for r in csv.DictReader(open(key_p, encoding='utf-8-sig'))}
    wc = {i: len(r['text'].split()) for i, r in items.items()}
    pool = lambda dom, f, used: sorted(i for i, r in items.items() if r['domain'] == dom and node[i] == f and i not in used)
    rng = np.random.default_rng(SEED)
    used, trials = set(), []
    # pass 1: source and correct items for every buildable trial
    for s, t, sh in DIRS:
        for j, f in enumerate(F):
            src, cor = pool(s, f, used), pool(t, f, used)
            if not src or not cor:
                print(f'dropped: {s}->{t} {f} (source {len(src)}, correct {len(cor)})'); continue
            si = src[rng.integers(len(src))]; used.add(si)
            ci = cor[rng.integers(len(cor))]; used.add(ci)
            trials.append(dict(direction=f'{s}->{t}', function=f, source_item=si, correct_item=ci,
                               _t=t, _j=j, _sh=sh))
    # pass 2: decoys, in the same order
    for tr in trials:
        t, j, sh, f = tr.pop('_t'), tr.pop('_j'), tr.pop('_sh'), tr['function']
        dfun = None
        for k in range(8):
            g = F[(j + sh + k) % 8]
            if g != f and pool(t, g, used):
                dfun = g; break
        dec = min(pool(t, dfun, used), key=lambda i: (abs(wc[i] - wc[tr['correct_item']]), i)); used.add(dec)
        tr['decoy_function'], tr['decoy_item'] = dfun, dec
    assert len(trials) == 18, len(trials)
    ids = [f'T{n:02d}' for n in rng.permutation(np.arange(1, 19))]
    for tr, i in zip(trials, ids):
        tr['trial_id'] = i
    for arm in ('A', 'B'):
        pos = rng.integers(0, 2, len(trials))
        order = rng.permutation(len(trials))
        for n, tr in enumerate(trials):
            tr[f'correct_position_{arm}'] = 'AB'[pos[n]]
            tr[f'order_{arm}'] = int(np.where(order == n)[0][0]) + 1
    os.makedirs(out, exist_ok=True)
    cols = ['trial_id', 'direction', 'function', 'decoy_function', 'source_item', 'correct_item', 'decoy_item',
            'correct_position_A', 'correct_position_B', 'order_A', 'order_B']
    p = os.path.join(out, 'sealed_key.csv')
    with open(p, 'w', newline='') as fh:
        w = csv.DictWriter(fh, cols); w.writeheader(); w.writerows(sorted(trials, key=lambda r: r['trial_id']))
    print('sealed_key.csv sha256', sha(p))


if __name__ == '__main__':
    main(*sys.argv[1:4])
