"""Produce the GitHub figure from the four assignment distributions (standard library)."""
import csv
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parent
INK, MUTED, TEAL, ORANGE = '#152f43', '#435d6e', '#20746f', '#b44720'


def render(rows):
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="980" height="525" '
           'viewBox="0 0 980 525" role="img" aria-labelledby="heading description">',
           '<title id="heading">How unusual are the recorded trade links?</title>',
           '<desc id="description">Partial correlations for recorded trade links and the '
           'middle 95% of reassigned values. Moving the same suppliers’ weights among '
           'importers usually gives as high a correlation as the recorded links.</desc>',
           '<rect width="980" height="525" fill="#fbfcfa"/>',
           '<g font-family="DejaVu Sans, sans-serif">']

    def label(x, y, body, size=16, colour=INK, weight=400, anchor='start'):
        svg.append(f'<text x="{x}" y="{y}" fill="{colour}" font-size="{size}" '
                   f'font-weight="{weight}" text-anchor="{anchor}">{escape(body)}</text>')

    def line(a, b, c, d, colour, width):
        svg.append(f'<line x1="{a}" y1="{b}" x2="{c}" y2="{d}" stroke="{colour}" '
                   f'stroke-width="{width}" stroke-linecap="round"/>')

    def dot(x, y):
        svg.append(f'<circle cx="{x}" cy="{y}" r="7" fill="{ORANGE}" stroke="#fbfcfa" stroke-width="2"/>')

    def pos(r):
        return round(302 + (float(r) + .30) * 610, 2)

    label(30, 45, 'How unusual are the recorded trade links?', 28, INK, 700)
    label(30, 76, 'Flow Stress across four societies   /   2002–2025   /   Partial correlation', 17, MUTED)
    dot(39, 107)
    label(55, 113, 'Recorded links', 16)
    line(237, 107, 287, 107, TEAL, 4)
    line(262, 100, 262, 114, TEAL, 3)
    label(303, 113, 'Middle 95% of reassigned values and their median', 16)
    label(885, 125, 'At least as high', 15, MUTED, 600, 'middle')
    for k in range(-3, 6):
        x = pos(k/10)
        line(x, 144, x, 411, '#9aadb2' if k == 0 else '#e0e6e7', 1.7 if k == 0 else 1)
        label(x, 434, ('0' if k == 0 else f'{k/10:.1f}').replace('-', '−'), 14, MUTED, anchor='middle')
    for i, r in enumerate(rows):
        y = [197, 244, 341, 388][i]
        if i % 2 == 0:
            text = 'Supplier one year earlier' if i == 0 else 'Both in the same year'
            label(30, y-35, text, 18, INK, 700)
        label(30, y+6, 'Reassign suppliers' if r['preserved'] == 'recipient' else 'Reassign importers', 17)
        left, mid, right, ref = [pos(r[q]) for q in ('p025', 'median', 'p975', 'actual_partial_r')]
        line(left, y, right, y, TEAL, 4)
        line(mid, y-8, mid, y+8, TEAL, 3)
        dot(ref, y)
        label(ref, y-12, f"{float(r['actual_partial_r']):.3f}", 14, ORANGE, 700, 'middle')
        label(885, y+6, f"{100*int(r['ge_actual'])/int(r['assignments']):.1f}%", 19, INK, 700, 'middle')
    line(30, 454, 950, 454, '#ccd7d7', 1)
    label(30, 480, 'Each row compares 1,296 assignments including ties and the recorded pattern.', 15, MUTED)
    label(30, 505, 'The range describes alternative networks. It does not measure sampling uncertainty.', 15, MUTED)
    return '\n'.join([*svg, '</g>', '</svg>', ''])


if __name__ == '__main__':
    with (ROOT / 'results/rewiring.csv').open(encoding='utf-8', newline='') as file:
        (ROOT / 'results/rewiring.svg').write_bytes(render(list(csv.DictReader(file))).encode('utf-8'))
