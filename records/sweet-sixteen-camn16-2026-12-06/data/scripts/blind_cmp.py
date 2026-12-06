import json,glob,csv,numpy as np,pandas as pd
M=['C1','C2','C3','C4','K1','K2','K3','K4','A1','A2','A3','A4','S1','S2','S3','S4','K1a','K2a','K4a']; R=M[:16]
key=json.load(open('/home/claude/blindkey/key.json'))
def rd(f):
    rows=list(csv.reader(open(f,newline=''))); h=rows[0]; n=len(h)
    return pd.DataFrame([r[:n-1]+[';'.join(r[n-1:])] for r in rows[1:] if r],columns=h)
b=pd.concat([rd(f) for f in sorted(glob.glob('/home/claude/blind/blind_pass*.csv'))])
for f in sorted(glob.glob('/home/claude/blind/blind_pass*.csv')): print(f.split('/')[-1],len(rd(f)))
b=b[b.Score.str.upper()!='NA']; b['Score']=b.Score.astype(float); b['Case']=b.Case.str.strip(); b['Metric']=b.Metric.str.strip()
bm=b.groupby(['Case','Metric']).Score.mean().unstack()[M]
named={}
for emp,fn in [('Rome','/home/claude/emp/out/Rome_CAMN16_spawn_27BCE_476_ENS.csv'),('Abbasid','/home/claude/emp/out/Abbasid_CAMN16_spawn_750_1258_ENS.csv')]:
    named[emp]=pd.read_csv(fn).set_index('Year')
rows=[]
for c,(emp,y) in key.items():
    n=named[emp].loc[y,M]; bl=bm.loc[c,M]
    for m in M: rows.append(dict(Case=c,Society=emp,Year=y,Metric=m,named=n[m],blind=bl[m]))
d=pd.DataFrame(rows); d['gap']=d.named-d.blind
dim={'C':R[0:4],'K':R[4:8],'A':R[8:12],'S':R[12:16]}
print('\nNamed minus blind, mean gap (all 8 cases):',round(d[d.Metric.isin(R)].gap.mean(),2))
for k,v in dim.items(): print(f'  {k}: {d[d.Metric.isin(v)].gap.mean():+.2f}', end='')
print()
# bootstrap CI on mean gap across cases (case-level)
cg=d[d.Metric.isin(R)].groupby('Case').gap.mean(); rng=np.random.default_rng(1)
bs=[rng.choice(cg.values,len(cg)).mean() for _ in range(5000)]; print('case-level mean gap',round(cg.mean(),2),'90% CI',np.percentile(bs,[5,95]).round(2),'TOST margin ±0.75')
# per case MM
def mm(s): return s[R[4:8]].mean()-s[R[12:16]].mean()
print('\nCase  Society Year  MM_named MM_blind  C_named C_blind  S_named S_blind')
for c,(emp,y) in sorted(key.items(),key=lambda t:(t[1][0],t[1][1])):
    n=named[emp].loc[y]; bl=bm.loc[c]
    print(f'{c}  {emp:7s} {y:5d}  {mm(n):+6.2f}  {mm(bl):+6.2f}   {n[R[:4]].mean():5.2f}  {bl[R[:4]].mean():5.2f}   {n[R[12:16]].mean():5.2f}  {bl[R[12:16]].mean():5.2f}')
# Rome trajectory amplitude
rc=[c for c,(e,y) in key.items() if e=='Rome']
nm=np.array([mm(named['Rome'].loc[key[c][1]]) for c in rc]); blm=np.array([mm(bm.loc[c]) for c in rc])
print('\nRome 6 slices: MM range named',round(nm.max()-nm.min(),2),' blind',round(blm.max()-blm.min(),2),' SD named',round(nm.std(),2),' blind',round(blm.std(),2),' r(named,blind)',round(np.corrcoef(nm,blm)[0,1],2))
# dimensionality on Rome 6 slices x 16, named vs blind (illustrative)
def pc1(X): Z=(X-X.mean())/X.std(); Z=Z.loc[:,X.std()>0]; ev=np.linalg.eigvalsh(np.corrcoef(Z.T.values))[::-1]; return ev[0]/ev.sum()
Xn=pd.DataFrame([named['Rome'].loc[key[c][1],R] for c in rc]).astype(float); Xb=bm.loc[rc,R]
print('PC1 on 6 Rome slices (unstable, n=6): named',round(pc1(Xn),2),' blind',round(pc1(Xb),2))
print('corr S vs C across 8 cases: named',round(np.corrcoef([named[e].loc[y,R[12:16]].mean() for c,(e,y) in key.items()],[named[e].loc[y,R[:4]].mean() for c,(e,y) in key.items()])[0,1],2),' blind',round(np.corrcoef(bm[R[12:16]].mean(axis=1),bm[R[:4]].mean(axis=1))[0,1],2))
# guesses
g=pd.concat([rd(f).assign(P=f[-5]) for f in sorted(glob.glob('/home/claude/blind/guess_pass*.csv'))]); g['Case']=g.Case.str.strip()
print('\nRe-identification guesses:')
for c,(emp,y) in sorted(key.items()):
    gg=g[g.Case==c]; print(f' {c} ({emp} {y}):',' | '.join(f"{r.Guess.strip()} ({r.Confidence.strip()})" for r in gg.itertuples()))
d.to_csv('/home/claude/blindkey/blind_vs_named.csv',index=False)
