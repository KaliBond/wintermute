import pandas as pd, numpy as np
from scipy.stats import spearmanr
# Rome fineness (%), matched to CAMN16 slice years; sources: worldhistory.org (Augustus 95-98%), klio.uoregon.edu table (64-274)
fine={-27:96.5,-2:96.5,23:96.5,48:96.5,73:90.0,98:93.5,123:89.0,148:83.5,173:79.0,198:56.5,223:43.0,248:47.0,273:2.5}
R=pd.read_csv('/home/claude/emp/out/Rome_CAMN16_spawn_27BCE_476_ENS.csv').set_index('Year')
I=pd.read_csv('/home/claude/work/rome/out/Roman Empire_CAMN16_27BCE_476_ENS.csv').set_index('Year')
P=pd.read_csv('/home/claude/emp/out/Rome_CAMN16_spawn_27BCE_476_passes.csv')
d=pd.DataFrame({'fine':pd.Series(fine)}); d['debase']=100-d.fine
yrs=sorted(fine); prev={y:yrs[i-1] for i,y in enumerate(yrs) if i}
d['debase_step']=[ (d.loc[prev[y],'fine']-d.loc[y,'fine']) if y in prev else np.nan for y in d.index]
for c in ['S4','S1','S2','S3','C2','K1','K4','A3','MM']: d[c]=R.loc[d.index,c]
d['S4_inline']=I.loc[d.index,'S4']
print(d.round(2).to_string())
print('\nSpearman / Pearson with debasement level (100 - fineness), n=13:')
for c in ['S4','S4_inline','S1','S2','S3','C2','K1','K4','A3','MM']:
    rs=spearmanr(d.debase,d[c]); print(f'  {c:9s} rho={rs[0]:+.2f} p={rs[1]:.3f}  r={np.corrcoef(d.debase,d[c])[0,1]:+.2f}')
dd=d.dropna(subset=['debase_step'])
print('\nWith debasement in the preceding step (n=12):')
for c in ['S4','S1','S3']:
    rs=spearmanr(dd.debase_step,dd[c]); print(f'  {c} rho={rs[0]:+.2f} p={rs[1]:.3f}')
# per rater
P=P[(P.Metric=='S4')&(P.Year.isin(fine))&(P.Score.astype(str).str.upper()!='NA')].copy(); P['Score']=P.Score.astype(float)
print('\nPer-rater rho(S4, debasement):')
for (p,m),g in P.groupby(['Pass','Model']):
    g=g.set_index('Year').Score.reindex(d.index); print(f'  pass {p} {m}: rho={spearmanr(d.debase,g)[0]:+.2f}')
# partial: S4 beyond general decline (control MM)
import numpy.linalg as la
X=np.c_[np.ones(13),d.MM]; res=lambda v: v-X@la.lstsq(X,v,rcond=None)[0]
print('\nPartial r(S4, debasement | MM):',round(np.corrcoef(res(d.S4.values),res(d.debase.values))[0,1],2))
print('Partial r(S1, debasement | MM):',round(np.corrcoef(res(d.S1.values),res(d.debase.values))[0,1],2))
# SONG
S=pd.read_csv('/home/claude/emp/out/Song_CAMN16_spawn_960_1279_ENS.csv').set_index('Year')
print('\nSong S4 trajectory:',S.S4.round(2).to_dict())
huizi={1160:None,1210:115.6,1235:329.0}
print('Song S4 at 1160/1185/1210/1235/1260:',[round(S.loc[y,'S4'],2) for y in [1160,1185,1210,1235,1260]])
C=pd.read_csv('/home/claude/china16/out/China_CAMN16_ENS.csv').set_index('Polity')
print('China run Southern Song S4 (1140,1200,1260):',C.loc['Southern Song','S4'].round(2).tolist())
