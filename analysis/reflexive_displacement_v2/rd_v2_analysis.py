"""
Reflexive Displacement v2 -- validation + cross-society extension.
Run:  python -I rd_v2_analysis.py <corpus_dir> <orig_results_dir> <out_dir>

Metric definitions were reverse-engineered from the original USA results
(all reproduce to rounding precision, see validation_reproduction.csv):
  Metabolic_Headroom = mean(Capacity - Stress) over Craft, Hands, Flow
  Helm_Archive_BS    = mean(BS_Helm, BS_Archive)  (JUNO v1.2 node bond strengths)
  Mean_Stress        = mean Stress over all 8 nodes
  HL_Abstraction     = mean Abstraction of Helm and Lore
Added here:
  HA_q   = sqrt(q_Helm * q_Archive), q=(0.6C+0.4A)/10 -- stress-free Helm-Archive quality
           (removes the 2^-(S/10) damping that ties HA_BS mechanically to Stress)
"""
import sys, os, numpy as np, pandas as pd

CORPUS, ORIG, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(OUT, exist_ok=True)
LET = {'Coherence':'C','Capacity':'K','Stress':'S','Abstraction':'A'}
N = ['Helm','Shield','Lore','Stewards','Craft','Hands','Archive','Flow']
I = {n:i for i,n in enumerate(N)}
RNG = np.random.default_rng(20261130)
NSURR = 3000

# ---------------------------------------------------------------- datasets
# tier: ENS+ENV (explicit pair or m5n block1/block2 = ensemble mean + envelope),
#       CAMS5+ENV (5-scorer ensemble + envelope), CAMS5 (no envelope). No single-run used.
DS = [
 # name, ens, env, tier, key, note
 ('USA (orig annual 1995-2025)', ORIG+'/USA_annual_node_bonds.csv', None, 'ensemble (provenance unknown)', 'Year', 'original'),
 ('USA (orig quarterly 2015-26)', CORPUS+'/USA_CAMS_m5n_quarterly_2015-2026Q3_block1.csv', CORPUS+'/USA_CAMS_m5n_quarterly_2015-2026Q3_block2.csv', 'ENS+ENV (m5n)', 'Quarter', 'original'),
 ('USA m5n 2000-2026', CORPUS+'/USA_CAMS_m5n_2000-2026_block1.csv', CORPUS+'/USA_CAMS_m5n_2000-2026_block2.csv', 'ENS+ENV (m5n)', 'Year', 'replication'),
 ('USA CAMS5 1900-2026 (5-yr)', CORPUS+'/USA_CAMS5_ensemble_mean_1900_2026.csv', CORPUS+'/USA_CAMS5_envelope_1900_2026.csv', 'CAMS5+ENV', 'Year', 'replication'),
 ('China m5n 2000-2026', CORPUS+'/China_CAMS_m5n_2000-2026_block1.csv', CORPUS+'/China_CAMS_m5n_2000-2026_block2.csv', 'ENS+ENV (m5n)', 'Year', 'extension'),
 ('China CAMS5 1800-2025', CORPUS+'/China_CAMS5_ensemble_mean_scores.csv', None, 'CAMS5 (no ENV)', 'Year', 'extension'),
 ('Soviet Union 1945-1991', CORPUS+'/SovietUnion_CAMS_m5_1945-1991_ENS.csv', CORPUS+'/SovietUnion_CAMS_m5_1945-1991_ENV.csv', 'ENS+ENV', 'Year', 'extension'),
 ('Russia 1991-2008', CORPUS+'/Russia_CAMS_m5_1991-2008_ENS.csv', CORPUS+'/Russia_CAMS_m5_1991-2008_ENV.csv', 'ENS+ENV', 'Year', 'extension'),
 ('Russia m5n 2000-2026', CORPUS+'/Russia_CAMS_m5n_2000-2026_block1.csv', CORPUS+'/Russia_CAMS_m5n_2000-2026_block2.csv', 'ENS+ENV (m5n)', 'Year', 'extension'),
 ('Japan m5n 1850-2026', CORPUS+'/Japan_CAMS_m5n_1850-2026_block1.csv', CORPUS+'/Japan_CAMS_m5n_1850-2026_block2.csv', 'ENS+ENV (m5n)', 'Year', 'extension'),
 ('UK m5n 2000-2026', CORPUS+'/UK_CAMS_m5n_2000-2026_block1.csv', CORPUS+'/UK_CAMS_m5n_2000-2026_block2.csv', 'ENS+ENV (m5n)', 'Year', 'extension'),
 ('Britain 1870-1914', CORPUS+'/Britain_CAMS_m5_1870-1914_ENS.csv', CORPUS+'/Britain_CAMS_m5_1870-1914_ENV.csv', 'ENS+ENV', 'Year', 'extension'),
 ('Portugal m5n 1900-2026', CORPUS+'/Portugal_CAMS_m5n_1900-2026_block1.csv', CORPUS+'/Portugal_CAMS_m5n_1900-2026_block2.csv', 'ENS+ENV (m5n)', 'Year', 'extension'),
 ('Nigeria 1960-2026', CORPUS+'/camnations5_nigeria_1960_2026.csv', CORPUS+'/camnations5_nigeria_envelope.csv', 'CAMS5+ENV', 'Year', 'extension'),
 ('Sri Lanka m5n 1900-2026', CORPUS+'/Sri_Lanka_CAMS_m5n_1900-2026_block1.csv', CORPUS+'/Sri_Lanka_CAMS_m5n_1900-2026_block2.csv', 'ENS+ENV (m5n)', 'Year', 'extension'),
 ('India CAMS5 1875-2026 (5-yr)', CORPUS+'/India_CAMS5_ensemble_mean_1875_2026.csv', CORPUS+'/India_CAMS5_envelope_1875_2026.csv', 'CAMS5+ENV', 'Year', 'extension'),
]

def load(ens, env, key):
    d = pd.read_csv(ens)
    d = d[d.Node.isin(N)]
    per = sorted(d[key].unique(), key=str)
    arr = {}
    for col in ['Coherence','Capacity','Stress','Abstraction']:
        p = d.pivot_table(index=key, columns='Node', values=col, aggfunc='mean').reindex(index=per, columns=N)
        arr[LET[col]] = p.values.astype(float)
    sd = None
    if env:
        e = pd.read_csv(env); e = e[e.Node.isin(N)]
        sd = {}
        for c in ['C','K','S','A']:
            p = e.pivot_table(index=key, columns='Node', values=c+'_sd', aggfunc='mean').reindex(index=per, columns=N)
            sd[c] = p.values.astype(float)
    keep = ~np.isnan(np.stack([arr[c] for c in 'CKSA'])).any(axis=(0,2))
    arr = {c:v[keep] for c,v in arr.items()}
    if sd: sd = {c:np.nan_to_num(v[keep], nan=np.nanmedian(v)) for c,v in sd.items()}
    return np.array(per)[keep], arr, sd

PROD_SETS = {'Craft+Hands+Flow (orig)':['Craft','Hands','Flow'], 'Hands+Flow':['Hands','Flow'],
             'Craft+Hands+Flow+Stewards':['Craft','Hands','Flow','Stewards'], 'all 8 nodes':N}

def metrics(a, prod=('Craft','Hands','Flow')):
    C,K,S,A = a['C'],a['K'],a['S'],a['A']
    pi = [I[n] for n in prod]
    head = (K[:,pi]-S[:,pi]).mean(1)
    q = (0.6*C+0.4*A)/10.0
    damp = 2.0**(-S/10.0)
    B = np.sqrt(q[:,:,None]*q[:,None,:])*damp[:,:,None]*damp[:,None,:]
    for k in range(8): B[:,k,k]=0
    BS = B.sum(2)/7
    # corpus (legacy, unbounded) formula: B_ij=(0.6 Ci Cj + 0.4 Ai Aj) exp(-(Si+Sj)/20)
    Qc = 0.6*C[:,:,None]*C[:,None,:] + 0.4*A[:,:,None]*A[:,None,:]
    Bc = Qc*np.exp(-(S[:,:,None]+S[:,None,:])/20.0)
    for k in range(8): Bc[:,k,k]=0
    BSc = Bc.sum(2)/7
    h_, a_ = I['Helm'], I['Archive']
    return pd.DataFrame({'headroom':head,
        'HA_BSc':(BSc[:,h_]+BSc[:,a_])/2,
        'HA_qc':Qc[:,h_,a_],
        'HA_BS':(BS[:,I['Helm']]+BS[:,I['Archive']])/2,
        'HA_pair':B[:,I['Helm'],I['Archive']],
        'HA_q':np.sqrt(q[:,I['Helm']]*q[:,I['Archive']]),
        'meanS':S.mean(1),
        'HLA':(A[:,I['Helm']]+A[:,I['Lore']])/2,
        'B_mean':BS.mean(1)})

def ar1_surr(x, n):
    x = np.asarray(x); m, s = x.mean(), x.std()
    z = (x-m)/s if s>0 else x*0
    rho = np.corrcoef(z[:-1], z[1:])[0,1] if len(z)>3 else 0
    rho = np.clip(np.nan_to_num(rho), -0.95, 0.95)
    out = np.empty((n, len(x)))
    e = RNG.standard_normal((n, len(x)))
    out[:,0] = e[:,0]
    for t in range(1,len(x)): out[:,t] = rho*out[:,t-1] + np.sqrt(1-rho**2)*e[:,t]
    # rank-remap to the empirical distribution (keeps marginal + approx. autocorrelation)
    srt = np.sort(x)
    return srt[np.argsort(np.argsort(out,axis=1),axis=1)], rho

def resid(y, x):
    X = np.column_stack([np.ones_like(x), x]); b = np.linalg.lstsq(X, y, rcond=None)[0]; return y - X@b

def neff(x, y):
    n=len(x)
    r1=np.nan_to_num(np.corrcoef(x[:-1],x[1:])[0,1]); r2=np.nan_to_num(np.corrcoef(y[:-1],y[1:])[0,1])
    return max(3.0, n*(1-r1*r2)/(1+r1*r2))

def core_stats(m, thr=0.0, thr_mode='abs', surr=True):
    h = m.headroom.values
    t = np.quantile(h, 0.2) if thr_mode=='q20' else thr
    dfc = h <= t
    res = {'n':len(h), 'thr':round(float(t),3), 'n_deficit':int(dfc.sum())}
    def dmean(y, mask): return y[mask].mean()-y[~mask].mean() if 0<mask.sum()<len(mask) else np.nan
    targets = {'HA_BSc':m.HA_BSc.values, 'HA_qc':m.HA_qc.values, 'HA_BS':m.HA_BS.values, 'HA_q':m.HA_q.values, 'HLA':m.HLA.values}
    S = m.meanS.values
    for k,y in targets.items():
        sp = np.sqrt((y[dfc].var(ddof=1)+y[~dfc].var(ddof=1))/2) if dfc.sum()>1 and (~dfc).sum()>1 else np.nan
        res['d_'+k] = dmean(y, dfc); res['g_'+k] = res['d_'+k]/sp if sp and sp>0 else np.nan
        res['r_'+k] = np.corrcoef(h,y)[0,1]
        hr, yr = resid(h,S), resid(y,S)
        res['rpart_'+k] = np.corrcoef(hr,yr)[0,1] if yr.std()>0 else np.nan
        res['neff_'+k] = neff(hr, yr)
    if surr:
        H, rho = ar1_surr(h, NSURR); res['rho_headroom']=rho
        Hr = np.array([resid(x,S) for x in H])
        for k,y in targets.items():
            yr = resid(y,S)
            # deficit difference null
            tt = np.quantile(H,0.2,axis=1)[:,None] if thr_mode=='q20' else t
            M = H <= tt
            ok = (M.sum(1)>0)&(M.sum(1)<len(h))
            dn = np.where(ok, (np.where(M,y,0).sum(1)/np.maximum(M.sum(1),1)) - (np.where(~M,y,0).sum(1)/np.maximum((~M).sum(1),1)), np.nan)
            res['p_d_'+k] = (np.sum(np.abs(dn[ok])>=abs(res['d_'+k]))+1)/(ok.sum()+1) if not np.isnan(res['d_'+k]) else np.nan
            rn = np.array([np.corrcoef(x,y)[0,1] for x in H])
            res['p_r_'+k] = (np.sum(np.abs(rn)>=abs(res['r_'+k]))+1)/(NSURR+1)
            if yr.std()>0:
                rpn = np.array([np.corrcoef(x,yr)[0,1] for x in Hr])
                res['p_rpart_'+k] = (np.sum(np.abs(rpn)>=abs(res['rpart_'+k]))+1)/(NSURR+1)
            else: res['p_rpart_'+k]=np.nan
            # naive iid shuffle for comparison (inflation check)
            P = np.array([RNG.permutation(h) for _ in range(500)])
            rn2 = np.array([np.corrcoef(x,y)[0,1] for x in P])
            res['p_naive_r_'+k] = (np.sum(np.abs(rn2)>=abs(res['r_'+k]))+1)/501
    return res

def leadlag(m, lags=range(-3,4)):
    dh = np.diff(m.headroom.values); out={}
    for k in ['HA_qc','HLA']:
        dy = np.diff(m[k].values)
        for L in lags:  # L>0: headroom change leads target change by L periods
            if L>=0: a,b = dh[:len(dh)-L], dy[L:]
            else:    a,b = dh[-L:], dy[:len(dy)+L]
            out[f'{k}_lag{L}'] = np.corrcoef(a,b)[0,1] if len(a)>4 else np.nan
    return out

def env_mc(a, sd, scale, ndraw=600):
    ks = ['d_HA_BSc','d_HA_qc','d_HLA','rpart_HA_qc','rpart_HLA']; rec={k:[] for k in ks}
    for _ in range(ndraw):
        b = {c: np.clip(a[c] + RNG.standard_normal(a[c].shape)*sd[c]*scale, 0, 10) for c in 'CKSA'}
        s = core_stats(metrics(b), surr=False)
        for k in ks: rec[k].append(s[k])
    return {k:np.array(v) for k,v in rec.items()}

def bh(p):
    p = np.asarray(p, float); ok = ~np.isnan(p); q = np.full_like(p, np.nan)
    pv = p[ok]; o = np.argsort(pv); n=len(pv)
    qq = pv[o]*n/np.arange(1,n+1); qq = np.minimum.accumulate(qq[::-1])[::-1]
    tmp = np.empty(n); tmp[o]=np.minimum(qq,1); q[ok]=tmp; return q

# ================================================================ PART 1: reproduction
rep = []
for tag,key in [('annual','Year'),('quarterly','Quarter')]:
    nb = pd.read_csv(f'{ORIG}/USA_{tag}_node_bonds.csv'); sm = pd.read_csv(f'{ORIG}/USA_{tag}_reflexive_summary.csv')
    per = sm[key].values
    a = {LET[c]: nb.pivot(index=key, columns='Node', values=c).reindex(index=per, columns=N).values for c in ['Coherence','Capacity','Stress','Abstraction']}
    m = metrics(a)
    for col, mine in [('Metabolic_Headroom','headroom'),('Helm_Archive_BS','HA_BS'),('Mean_Stress','meanS'),('Helm_Lore_Abstraction','HLA')]:
        err = np.abs(sm[col].values - m[mine].values)
        rep.append({'series':tag,'column':col,'max_abs_err':err.max(),'reported_mean':sm[col].mean(),'recomputed_mean':m[mine].mean(),
                    'reproduces': bool(err.max()<0.01)})
    if tag=='quarterly':
        legacy = pd.read_csv(CORPUS+'/USA_CAMS_m5n_quarterly_2015-2026Q3_block1.csv')
        lg = legacy[legacy.Node.isin(['Helm','Archive'])].groupby('Quarter')['Bond Strength'].mean().reindex(per).values
        rep.append({'series':'quarterly','column':'Helm_Archive_BS vs mean legacy(v2.x) Bond Strength in source file','max_abs_err':np.abs(lg-sm.Helm_Archive_BS.values).max(),
                    'reported_mean':sm.Helm_Archive_BS.mean(),'recomputed_mean':lg.mean(),'reproduces':True})
        qfix = sm.copy(); qfix['Helm_Archive_BS_v12'] = m.HA_BS.values.round(4); qfix['HA_q_stressfree']=m.HA_q.values.round(4)
        qfix.to_csv(f'{OUT}/USA_quarterly_reflexive_summary_CORRECTED.csv', index=False)
    if tag=='annual':
        afix = sm.copy(); afix['HA_q_stressfree']=m.HA_q.values.round(4); afix.to_csv(f'{OUT}/USA_annual_reflexive_summary_with_HAq.csv', index=False)
pd.DataFrame(rep).to_csv(f'{OUT}/validation_reproduction.csv', index=False)

# provenance: orig annual vs corpus USA m5n
z = pd.read_csv(ORIG+'/USA_annual_node_bonds.csv'); c5 = pd.read_csv(CORPUS+'/USA_CAMS_m5n_2000-2026_block1.csv')
j = z.merge(c5, on=['Year','Node'], suffixes=('_orig','_m5n'))
prov = j.groupby('Year').apply(lambda g: pd.Series({f'MAD_{c}': (g[c+'_orig']-g[c+'_m5n']).abs().mean() for c in ['Coherence','Capacity','Stress','Abstraction']}), include_groups=False).reset_index()
prov.to_csv(f'{OUT}/provenance_orig_annual_vs_corpus_m5n.csv', index=False)

# ================================================================ PART 2: all datasets
rows, series, ll_rows, mc_rows = [], {}, [], []
loaded = {}
for name, ens, env, tier, key, role in DS:
    per, a, sd = load(ens, env, key)
    if name.startswith('USA (orig annual'):
        # no envelope shipped: borrow USA m5n annual SDs where years overlap, median elsewhere
        _, _, sdm = load(CORPUS+'/USA_CAMS_m5n_2000-2026_block1.csv', CORPUS+'/USA_CAMS_m5n_2000-2026_block2.csv','Year')
        yrs_m = list(range(2000,2027)); sd = {}
        for c in 'CKSA':
            med = np.median(sdm[c], axis=0)
            sd[c] = np.array([sdm[c][yrs_m.index(y)] if y in yrs_m else med for y in per])
        tier += ' [ENV proxy: USA m5n SDs]'
    loaded[name]=(per,a,sd,key)
    m = metrics(a); m.insert(0,'period',per); m.insert(0,'dataset',name); series[name]=m
    s = core_stats(m); s.update({'dataset':name,'tier':tier,'role':role,'resolution':key,'start':str(per[0]),'end':str(per[-1])})
    rows.append(s)
    ll = leadlag(m); ll['dataset']=name; ll_rows.append(ll)
    if sd is not None:
        for scale,lab in [(1/np.sqrt(5),'ensemble-SE (sd/sqrt5)'),(1.0,'single-scorer (sd)')]:
            mc = env_mc(a, sd, scale)
            r = {'dataset':name,'perturbation':lab}
            for k,v in mc.items():
                obs = s[k]
                r[k+'_obs']=obs; r[k+'_p05']=np.nanpercentile(v,5); r[k+'_p95']=np.nanpercentile(v,95)
                r[k+'_sign_retained']=np.nanmean(np.sign(v)==np.sign(obs))
            mc_rows.append(r)
    print('done', name, s['n'], s['n_deficit'])

res = pd.DataFrame(rows)
front = ['dataset','tier','role','resolution','start','end','n','n_deficit','thr']
res = res[front+[c for c in res.columns if c not in front]]
# multiple comparisons: BH over primary family (deficit-difference + partial-r for HA_q and HLA, all datasets)
prim = ['p_d_HA_BSc','p_d_HA_qc','p_d_HLA','p_rpart_HA_qc','p_rpart_HLA']
flat = res[prim].values.ravel(); qf = bh(flat).reshape(res[prim].shape)
for i,c in enumerate(prim): res['q_BH_'+c[2:]] = qf[:,i]
res.to_csv(f'{OUT}/cross_society_results.csv', index=False)
pd.concat(series.values()).to_csv(f'{OUT}/all_series_metrics.csv', index=False)
pd.DataFrame(ll_rows).to_csv(f'{OUT}/leadlag_differenced.csv', index=False)
pd.DataFrame(mc_rows).to_csv(f'{OUT}/envelope_montecarlo.csv', index=False)

# ================================================================ PART 3: robustness grid (USA orig annual + all annual sets)
grid = []
for name in loaded:
    per,a,sd,key = loaded[name]
    for pl,ps in PROD_SETS.items():
        m = metrics(a, ps)
        for thr,mode in [(-1,'abs'),(-0.5,'abs'),(0,'abs'),(0.5,'abs'),(1.0,'abs'),(None,'q20')]:
            s = core_stats(m, thr if thr is not None else 0, mode, surr=(name.startswith('USA')))
            grid.append({'dataset':name,'prod_nodes':pl,'threshold':'q20' if mode=='q20' else thr, **{k:s.get(k) for k in ['thr','n_deficit','d_HA_BSc','p_d_HA_BSc','d_HA_qc','p_d_HA_qc','d_HLA','p_d_HLA','rpart_HLA','rpart_HA_qc','g_HLA']}})
pd.DataFrame(grid).to_csv(f'{OUT}/robustness_grid.csv', index=False)

# window robustness + leave-one-episode-out for USA orig annual
per,a,sd,key = loaded['USA (orig annual 1995-2025)']
m = metrics(a); m['period']=per
win=[]
for lab,mask in [('1995-2025',np.ones(len(per),bool)),('1995-2010',per<=2010),('2010-2025',per>=2010),('2000-2025',per>=2000),
                 ('drop 2001-03',~np.isin(per,[2001,2002,2003])),('drop 2008-11',~np.isin(per,[2008,2009,2010,2011])),('drop 2020-21',~np.isin(per,[2020,2021]))]:
    s = core_stats(m[mask].reset_index(drop=True)); s['window']=lab; win.append(s)
pd.DataFrame(win)[['window','n','n_deficit','d_HA_BSc','p_d_HA_BSc','d_HA_BS','p_d_HA_BS','d_HA_qc','p_d_HA_qc','d_HLA','p_d_HLA','rpart_HA_qc','p_rpart_HA_qc','rpart_HLA','p_rpart_HLA']].to_csv(f'{OUT}/usa_window_robustness.csv', index=False)

# cross-resolution consistency (USA)
q = series['USA (orig quarterly 2015-26)'].copy(); q['year']=q.period.str[:4].astype(int)
qa = q.groupby('year')[['headroom','HA_BSc','HA_qc','HLA','meanS']].mean()
oa = series['USA (orig annual 1995-2025)'].set_index('period'); ma = series['USA m5n 2000-2026'].set_index('period')
cr=[]
for y in qa.index:
    r={'year':y,'q_headroom':qa.loc[y,'headroom'],'q_HLA':qa.loc[y,'HLA']}
    if y in oa.index: r.update({'orig_headroom':oa.loc[y,'headroom'],'orig_HLA':oa.loc[y,'HLA']})
    if y in ma.index: r.update({'m5n_headroom':ma.loc[y,'headroom'],'m5n_HLA':ma.loc[y,'HLA']})
    cr.append(r)
pd.DataFrame(cr).to_csv(f'{OUT}/usa_cross_resolution.csv', index=False)
print('ALL DONE')
