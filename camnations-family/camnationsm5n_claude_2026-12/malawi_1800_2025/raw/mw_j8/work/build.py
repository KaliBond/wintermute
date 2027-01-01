import sys,re
rows={}
for ln in open('spec.txt'):
    ln=ln.strip()
    if not ln or ln.startswith('#'): continue
    p=ln.split()
    a,b=(p[0].split('-')+[p[0]])[:2] if '-' in p[0] else (p[0],p[0])
    assert len(p)==9 and all(re.fullmatch(r'[1-9XN]{4}',g) for g in p[1:]), ln
    for y in range(int(a),int(b)+1): rows[y]=p[1:]
assert sorted(rows)==list(range(1800,2026)), [y for y in range(1800,2026) if y not in rows]
parts=[(1800,1829),(1830,1852),(1853,1880),(1881,1902),(1903,1925),(1926,1947),(1948,1968),(1969,1984),(1985,2009),(2010,2025)]
for i,(s,e) in enumerate(parts,1):
    with open(f'grid_p{i}.txt','w') as f:
        for y in range(s,e+1): f.write(f"{y} "+' '.join(rows[y])+"\n")
# checks
nodes="Helm Shield Lore Stewards Craft Hands Archive Flow".split()
v=lambda c: None if c=='N' else (10 if c=='X' else int(c))
for y in range(1801,2026):
    moved=0
    for n in range(8):
        a,b=rows[y-1][n],rows[y][n]
        if a!=b: moved+=1
        for d in range(4):
            x,z=v(a[d]),v(b[d])
            if x is not None and z is not None and abs(x-z)>=2:
                print(f"BIG {y} {nodes[n]} {'CKSA'[d]} {x}->{z}")
    if moved>=6: print(f"MANY {y} {moved} nodes moved")
