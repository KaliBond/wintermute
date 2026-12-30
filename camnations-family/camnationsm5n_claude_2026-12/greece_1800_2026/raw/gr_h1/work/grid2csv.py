import sys, glob, os, re
base = '/mnt/project-files/greece_1800_2026/raw/gr_h1'
names = {'H':'Helm','Sh':'Shield','L':'Lore','St':'Stewards','Cr':'Craft','Ha':'Hands','Ar':'Archive','F':'Flow'}
order = ['H','Sh','L','St','Cr','Ha','Ar','F']
HDR = 'Society,Year,Node,Coherence,Capacity,Stress,Abstraction'
grid = {}
for fn in sorted(glob.glob(base + '/work/grid_*.txt')):
    for line in open(fn):
        line = line.strip()
        if not line: continue
        y, rest = line.split(':', 1)
        y = int(y)
        assert y not in grid, y
        parts = [p.split() for p in rest.split(';')]
        assert [p[0] for p in parts] == order, (y, parts)
        rows = []
        for p in parts:
            assert len(p) == 5, (y, p)
            for v in p[1:]:
                assert v == 'NA' or (v.isdigit() and 1 <= int(v) <= 10), (y, p)
            rows.append('Greece,%d,%s,%s' % (y, names[p[0]], ','.join(p[1:])))
        grid[y] = rows
ranges = [(1800,1837),(1838,1851),(1852,1872),(1873,1887),(1888,1903),(1904,1929),(1930,1959),(1960,1985),(1986,2005),(2006,2026)]
for a, b in ranges:
    if all(y in grid for y in range(a, b+1)):
        with open('%s/part_%d_%d.csv' % (base, a, b), 'w') as f:
            f.write(HDR + '\n')
            for y in range(a, b+1):
                f.write('\n'.join(grid[y]) + '\n')
        print('wrote', a, b)
if all(y in grid for y in range(1800, 2027)) and len(grid) == 227:
    with open(base + '/1800_2026.csv', 'w') as f:
        f.write(HDR + '\n')
        for a, b in ranges:
            lines = open('%s/part_%d_%d.csv' % (base, a, b)).read().splitlines()
            assert lines[0] == HDR
            f.write('\n'.join(lines[1:]) + '\n')
    print('wrote joined')
