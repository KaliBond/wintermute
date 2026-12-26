#!/usr/bin/env python3
"""CAMS-E06-P1: turn the six raw replies into score.py's input, format only.

Usage: python3 -I parse_responses.py <raw_dir> <responses_dir>
raw_dir holds <provider>__<arm>.txt (arm A = Matching set 1, arm B = Matching set 2), each the scorer's reply
exactly as returned. Prints the sha256 of every raw file (record these before the key is opened) and writes
<provider>__<arm>.csv with trial_id, selected, confidence. No answer is changed; a trial with no readable
A/B choice is left out and counts as no vote.
"""
import csv, glob, hashlib, os, re, sys

LINE = re.compile(r'^\W*(T\d{2})\W*[,|\t ]\W*([AB])\W*[,|\t ]\W*(\d{2,3})', re.I)


def main(raw, out):
    os.makedirs(out, exist_ok=True)
    for f in sorted(glob.glob(os.path.join(raw, '*__*.txt'))):
        print(hashlib.sha256(open(f, 'rb').read()).hexdigest(), os.path.basename(f))
        seen = {}
        for line in open(f, encoding='utf-8', errors='replace'):
            m = LINE.match(line.strip())
            if m and m.group(1).upper() not in seen:
                seen[m.group(1).upper()] = (m.group(2).upper(), m.group(3))
        name = os.path.basename(f)[:-4] + '.csv'
        with open(os.path.join(out, name), 'w', newline='') as fh:
            w = csv.writer(fh); w.writerow(['trial_id', 'selected', 'confidence'])
            for t in sorted(seen):
                w.writerow([t, *seen[t]])
        print(f'  {name}: {len(seen)} of 18 trials read')


if __name__ == '__main__':
    main(*sys.argv[1:3])
