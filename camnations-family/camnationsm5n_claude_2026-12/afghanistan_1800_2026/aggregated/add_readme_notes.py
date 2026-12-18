# Appends README.md as #-prefixed notes rows below the data in the envelope file (Kari's convention). Run after aggregate.py.
base='/mnt/project-files/scoring/afghanistan_1800_2026'
env=f'{base}/aggregated/afghanistan_1800_2026_block2_envelope.csv'
data=[l for l in open(env).read().splitlines() if not l.startswith('#')]
notes=['# '+l if l else '#' for l in open(f'{base}/README.md').read().splitlines()]
open(env,'w').write('\n'.join(data+['#','# ---- README notes (not data) ----']+notes)+'\n')
print(len(data)-1,'data rows,',len(notes)+2,'notes rows')
