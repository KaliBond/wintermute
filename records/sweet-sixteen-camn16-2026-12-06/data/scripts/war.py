import pandas as pd, numpy as np, re, warnings; warnings.filterwarnings('ignore')
from scipy.stats import spearmanr, pearsonr
d=pd.read_excel('cc.xlsx'); d['End']=d.EndYear.fillna(d.StartYear)
def core(n): return re.sub(r',\s*[\d\-–/ ?c.]+$','',str(n)).strip()
d['core']=d.Name.map(core)
ENT={'China':(710,r'\bChina|Chinese|Ming\b|Qing|Manchu|Taiping'),'Ottoman':(640,r'Ottoman|Turkey|Turks?\b'),'Mughal':(750,r'Mughal|Mogul|Delhi|India\b|Marathas?'),'Russia':(365,r'Russia|Muscovy|USSR|Soviet')}
def tag(row,code,pat): return (row.CountryCode==code) or bool(re.search(pat,str(row.Name)))
def kind(c,pat):
    # internal if the entity appears with parenthetical domestic actors and no '-' dyad to another named party
    parts=[p for p in re.split(r'\s*[-–]\s*',c) if p]
    if len(parts)>=2 and sum(bool(re.search(pat,p)) for p in parts)<len(parts): return 'external'
    return 'internal'
rows=[]
for e,(code,pat) in ENT.items():
    s=d[d.apply(lambda r: tag(r,code,pat),axis=1)].copy(); s['kind']=s.core.map(lambda c: kind(c,pat)); s['ent']=e; rows.append(s)
W=pd.concat(rows); print(W.groupby(['ent','kind']).size().unstack())
print('\nSample China external:',W[(W.ent=='China')&(W.kind=='external')].Name.head(6).tolist())
print('Sample China internal:',W[(W.ent=='China')&(W.kind=='internal')].Name.head(6).tolist())
W.to_csv('war_tagged.csv',index=False)
# CAMS slices
ens=[]
c16=pd.read_csv('/home/claude/china16/out/China_CAMN16_ENS.csv'); c16=c16[(c16.Group=='unified')&(c16.Year>=1400)]; c16['ent']='China'; ens.append(c16)
for e,f in [('Ottoman','Ottoman_CAMN16_spawn_1299_1922_ENS.csv'),('Mughal','Mughal_CAMN16_spawn_1526_1857_ENS.csv'),('Russia','Russia_CAMN16_spawn_1721_1917_ENS.csv')]:
    t=pd.read_csv('/home/claude/emp/out/'+f); t=t[t.Year>=1412]; t['ent']=e; ens.append(t)
E=pd.concat(ens,ignore_index=True)
def count(e,y,k,h=12):
    s=W[(W.ent==e)&(W.kind==k)]; return int(((s.StartYear<=y+h)&(s.End>=y-h)).sum())
E['war_ext']=[count(e,y,'external') for e,y in zip(E.ent,E.Year)]
E['war_int']=[count(e,y,'internal') for e,y in zip(E.ent,E.Year)]
E['war_all']=E.war_ext+E.war_int
M=['C1','C2','C3','C4','K1','K2','K3','K4','A1','A2','A3','A4','S1','S2','S3','S4','K1a','K2a','K4a']
print('\nslices per entity',E.groupby('ent').size().to_dict())
def report(df,label):
    print(f'\n== {label} (n={len(df)}) ==')
    for series,target in [('war_ext','S3'),('war_int','S1'),('war_all','S')]:
        rs={m:spearmanr(df[series],df[m])[0] for m in M+['S','MM','C']}
        rk=pd.Series({m:abs(v) for m,v in rs.items() if m in M}).rank(ascending=False)
        top=sorted(((m,v) for m,v in rs.items() if m in M),key=lambda t:-abs(t[1]))[:5]
        print(f'  {series} vs {target}: rho={rs[target]:+.2f}' + (f' (rank {int(rk[target])}/19)' if target in rk else '') + '; top: '+', '.join(f'{m} {v:+.2f}' for m,v in top))
report(E,'pooled, raw')
D=E.copy()
for c in M+['S','MM','C','war_ext','war_int','war_all']: D[c]=D[c]-D.groupby('ent')[c].transform('mean')
report(D,'pooled, within-entity (demeaned)')
for e,g in E.groupby('ent'):
    print(f'  {e}: rho(war_ext,S3)={spearmanr(g.war_ext,g.S3)[0]:+.2f}  rho(war_int,S1)={spearmanr(g.war_int,g.S1)[0]:+.2f}  n={len(g)}')
print(E[['ent','Year','war_ext','war_int','S3','S1']].to_string(index=False))
E.to_csv('war_vs_cams.csv',index=False)
