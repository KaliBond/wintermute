#!/usr/bin/env python3
"""CAMS-E05-P1 step 1: frozen CAMS damage-locus predictions (no external data read).

Usage: python3 -I predictions.py <repo_root> <out_csv>

Reproduces the T-M3d stress-excluded residual R_i = dC_i + dK_i + 0.5 dA_i for
each of the 158 frozen T-M5 episodes, using the original T-M5 dataset
(juno/JUNO_Unified_Dataset.csv, SHA-256 49ee7b17...) and the roster's own
per-node trough years, against the pre-onset baseline onset-2..onset-1 (the
tm_series_analysis.py v2 convention). Checks that the unrestricted eight-node
argmin reproduces the roster's damage_locus_R, then writes the restricted
four-function prediction (Craft, Flow, Hands, Stewards; argmin, alphabetical
tie-break) beside it.
"""
import hashlib, sys, os
import numpy as np, pandas as pd

NODES = ['Archive', 'Craft', 'Flow', 'Hands', 'Helm', 'Lore', 'Shield', 'Stewards']   # alphabetical, as tm_series v2
FOUR = ['Craft', 'Flow', 'Hands', 'Stewards']
DATA = 'juno/JUNO_Unified_Dataset.csv'
ROSTER = 'morphology_test/T-M5_episode_roster.csv'
EXPECTED_DATA_SHA = '49ee7b173abc5856'


def main(root, out):
    h = hashlib.sha256(open(os.path.join(root, DATA), 'rb').read()).hexdigest()
    assert h.startswith(EXPECTED_DATA_SHA), f'T-M5 source dataset hash mismatch: {h}'
    df = pd.read_csv(os.path.join(root, DATA), low_memory=False)
    pv = {m: df.pivot_table(index=['Society', 'Year'], columns='Node', values=v)
          for m, v in dict(C='Coherence', K='Capacity', A='Abstraction').items()}
    ro = pd.read_csv(os.path.join(root, ROSTER))
    rows = []
    for e in ro.itertuples(index=False):
        yrs = pv['C'].loc[e.society].index.values
        pre = (yrs >= e.onset - 2) & (yrs < e.onset)
        R = {}
        for n in NODES:
            t = int(getattr(e, f'trough_{n}'))
            R[n] = sum(w * (pv[m].loc[e.society].loc[t, n] - pv[m].loc[e.society].loc[pre, n].mean())
                       for m, w in (('C', 1.0), ('K', 1.0), ('A', 0.5)))
        full = NODES[int(np.argmin([R[n] for n in NODES]))]
        r4 = np.array([R[n] for n in FOUR])
        restricted = FOUR[int(np.argmin(r4))]
        rows.append(dict(society=e.society, onset=e.onset, end=e.end,
                         **{f'R_{n}': round(R[n], 6) for n in NODES},
                         pred_unrestricted=full, roster_damage_locus_R=e.damage_locus_R,
                         reproduces_roster=full == e.damage_locus_R,
                         pred_restricted4=restricted,
                         tie_restricted4=bool((np.isclose(r4, r4.min())).sum() > 1),
                         complete_four=bool(np.isfinite(r4).all())))
    o = pd.DataFrame(rows)
    print('episodes', len(o), '| reproduce roster damage_locus_R:', int(o.reproduces_roster.sum()),
          '| restricted ties:', int(o.tie_restricted4.sum()))
    print('restricted prediction counts (all 158):', o.pred_restricted4.value_counts().to_dict())
    o.to_csv(out, index=False)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
