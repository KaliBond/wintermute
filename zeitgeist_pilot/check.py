"""Validate narrator reports, extract the prediction matrix, audit packet independence.
Usage: python3 -I check.py PACKET_DIR"""
import csv,re,sys,collections
from pathlib import Path
H=Path(__file__).resolve().parent; P=Path(sys.argv[1])
F=['material','competence','fairness','solidarity','threat','identity']
rows={};vec={}
for i in range(1,7):
    c=f'P0{i}'; t=(H/'raw'/f'{c}.md').read_text()
    body=re.split(r'\n## \(2\)',re.split(r'## \(1\)[^\n]*\n',t)[1])[0]
    n=len(re.findall(r"[A-Za-z0-9][^\s]*",body))
    tab=re.findall(r'^\| (\d) \| (\d) \| (\d) \| (\d) \| (\d) \| (\d) \| (\d) \| (.+?) \|$',t,re.M)
    assert [r[0] for r in tab]==list('12345') and all(x in '012' for r in tab for x in r[1:7]),c
    conf=int(re.search(r'Confidence: (\d+)',t)[1])
    print(c,'words',n,'OK' if 120<=n<=200 else 'OUT OF RANGE','confidence',conf)
    for r in tab: rows[c,int(r[0])]=(list(map(int,r[1:7])),r[7],conf)
    d=collections.defaultdict(list)
    for r in csv.DictReader(open(P/f'{c}.csv')):
        d[int(r['relative_year'])]+=[float(r[k]) for k in('Coherence','Capacity','Stress','Abstraction')]
    for y,v in d.items(): assert len(v)==32; vec[c,y]=tuple(v)
with open(H/'predictions.csv','w',newline='') as f:
    w=csv.writer(f); w.writerow(['case','relative_year',*F,'case_confidence','justification'])
    for (c,y),(r,j,k) in rows.items(): w.writerow([c,y,*r,k,j])
print('\nRating counts 0/1/2 over 30 case-years')
for k,f in enumerate(F):
    n=collections.Counter(r[0][k] for r in rows.values()); print(f'  {f:11}',n[0],n[1],n[2])
g=collections.defaultdict(list)
for k,v in vec.items(): g[v].append(k)
print('\nDistinct score profiles:',len(g),'of',len(vec))
for v,ks in g.items():
    if len(ks)>1:
        print('  identical profile:',' '.join(f'{c}y{y}' for c,y in ks))
        for m in sorted({tuple(rows[k][0]) for k in ks}): print('     ',m,[f'{c}y{y}' for c,y in ks if tuple(rows[c,y][0])==m])
print('\nNearest cross-case end-to-start joins (mean absolute gap over 32 scores)')
j=[(sum(abs(a-b) for a,b in zip(vec[a_,5],vec[b_,1]))/32,a_,b_) for a_ in {k[0] for k in vec} for b_ in {k[0] for k in vec} if a_!=b_]
for x in sorted(j)[:7]: print('  %.3f %s y5 -> %s y1'%x)
