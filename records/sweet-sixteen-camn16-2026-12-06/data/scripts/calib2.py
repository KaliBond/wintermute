import json, numpy as np, pandas as pd
from scipy.stats import spearmanr, pearsonr
M=['C1','C2','C3','C4','K1','K2','K3','K4','A1','A2','A3','A4','S1','S2','S3','S4','K1a','K2a','K4a']; DIM=['C','K','A','S','MM','Kabs']
C=pd.read_csv('/home/claude/china16/out/China_CAMN16_ENS.csv')
O=pd.read_csv('/home/claude/origins/out/Origins_CAMN16_ENS.csv')
def matrix(df,series,target,label):
    out=[]
    for m in M+DIM:
        ok=df[[m,series]].dropna()
        if len(ok)<6: continue
        r=pearsonr(ok[m],ok[series])[0]; rho=spearmanr(ok[m],ok[series])[0]; out.append((m,r,rho,len(ok)))
    t=pd.DataFrame(out,columns=['metric','r','rho','n']).set_index('metric')
    t['abs_r']=t.r.abs(); pool=M+([target] if target not in M else []); rk=t.loc[pool].abs_r.rank(ascending=False)
    print(f'\n=== {label}: target {target} (n={int(t.loc[target,"n"])}) ===')
    print(f'target r={t.loc[target,"r"]:+.2f} rho={t.loc[target,"rho"]:+.2f}; rank of |r| among the 19 metrics (plus target): {int(rk[target])}')
    print('top 6 by |r|:',', '.join(f'{i} {t.loc[i,"r"]:+.2f}' for i in t.loc[M].sort_values('abs_r',ascending=False).index[:6]))
    print('dimensions:',', '.join(f'{d} {t.loc[d,"r"]:+.2f}' for d in DIM if d in t.index))
    return t
# 1 Temperature (Ge et al. 2003, 30-yr winter half-year anomalies, east-central China)
T={15:0.2,45:-0.2,75:0.1,105:0.4,135:0.3,165:0.2,195:0,225:-0.3,255:0,285:-0.7,315:-0.5,345:-0.8,375:0,405:-0.2,435:-0.3,465:-0.7,495:-1,525:-0.8,555:-0.3,585:0.3,615:0,645:0.2,675:0.3,705:0.5,735:0.3,765:0,795:-0.6,825:-0.7,855:-0.1,885:-0.6,915:-0.5,945:0,975:0.3,1005:0.1,1035:0.3,1065:0.4,1095:0.5,1125:-0.3,1155:-0.5,1185:-0.2,1215:0.1,1245:0.9,1275:0.7,1305:0,1335:-0.6,1365:-0.5,1395:0.1,1425:-0.6,1455:-0.7,1485:-0.5,1515:0.1,1545:0,1575:-0.3,1605:-0.26,1635:-0.1,1665:-1.1,1695:-0.2,1725:0,1755:0.1,1785:-0.4,1815:-0.8,1845:-0.7,1875:-0.9,1905:-0.5,1935:0.1,1965:0,1995:0.5}
ty=np.array(sorted(T)); C['temp']=[T[ty[np.abs(ty-y).argmin()]] if y>=0 and np.abs(ty-y).min()<=15 else np.nan for y in C.Year]
pre=C[(C.Year<1900)].copy()   # pre-industrial: climate should matter for agrarian pressure
t1=matrix(pre,'temp','S2','Temperature vs S2, China slices 15-1890 CE (expect negative)')
t1b=matrix(C,'temp','S2','Temperature vs S2, all China slices 15-2020 CE')
# 2 Urbanisation (Xu, van Leeuwen & van Zanden, Inner China, cities 2,000+; NBS for 1978, 1990/2000 midpoint, 2020)
U={1110:11,1200:12,1290:12,1400:10,1635:12,1760:7,1830:7,1890:7,1915:13,1975:17.9,1995:31.3,2020:60}
C['urban']=C.Year.map(U)
u=C.dropna(subset=['urban']).drop_duplicates('Year')
t2=matrix(u,'urban','K1a','Urbanisation vs K1a, 12 China slices 1110-2020')
t2b=matrix(u[u.Year<1950],'urban','K1a','Urbanisation vs K1a, 9 pre-1950 slices')
print(u[['Polity','Year','urban','K1a','K1','Kabs']].to_string(index=False))
# 3 Seshat SPC
S=json.load(open('/home/claude/kalibond/wintermute/seshat_data.json'))['nga']
def spc(nga,y):
    t=np.array(S[nga]['time']); i=np.abs(t-y).argmin(); return S[nga]['spc'][i] if abs(t[i]-y)<=50 else np.nan
north=C[(C.Group!='division')|C.Polity.str.contains('Wei|Later|Former Qin|Jin \\(Jurchen|Liao|Western Xia')].copy()
north['spc']=[spc('Middle Yellow River Valley',y) for y in north.Year]
t3=matrix(north,'spc','Kabs','Seshat SPC (Middle Yellow River) vs Kabs, China northern and unified slices')
nmap={'China':'Middle Yellow River Valley','Mesopotamia':'Southern Mesopotamia','Egypt':'Upper Egypt','Indus':'Kachi Plain'}
O['spc']=[spc(nmap[r],y) for r,y in zip(O.Region,O.Year)]
O.loc[O.Polity.str.contains('Liangzhu'),'spc']=spc('Southern China Hills',-3000)
t4=matrix(O,'spc','Kabs','Seshat SPC vs Kabs, 22 early polities (four regions)')
print(O[['Region','Year','spc','Kabs','K2a','K4a']].to_string(index=False))
# within-region check
for r,g in O.groupby('Region'):
    g=g.dropna(subset=['spc'])
    if len(g)>=4: print(f'  {r}: within-region r(SPC,Kabs)={pearsonr(g.spc,g.Kabs)[0]:+.2f} n={len(g)}')
