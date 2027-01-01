"""PR-GAP-2 rerun on the December 2026 Claude m5n ten-society data.
Usage: python3 -I prgap2_rerun.py OUTDIR
"""
import sys; sys.path.insert(0,'/home/user/work')
import os, json, numpy as np, pandas as pd
from cams_lr import fit_lr, predict, auc, ttest_1samp
from features import system_features
OUT=sys.argv[1]; os.makedirs(OUT,exist_ok=True)
W='/home/claude/wintermute/'; A=W+'analysis/'
SRC={'USA':'USA_ENS_1800_2026_claude_m5n.csv','China':'China_ENS_1800_2026_claude_m5n.csv','Vietnam':'Vietnam_ENS_1800_2026_claude_m5n.csv',
'Australia':'Australia_ENS_1800_2026_claude_m5n.csv','Russia':'Russia_ENS_1800_2026_claude_m5n.csv','Germany':'Germany_ENS_1800_2026_claude_m5n.csv',
'Türkiye':'Turkiye_ENS_1800_2026_claude_m5n.csv','Iran':'Iran_ENS_1800_2026_claude_m5n_r2.csv','Egypt':'Egypt_ENS_1800_2026_claude_m5n.csv',
'South Africa':'SouthAfrica_ENS_1800_2026_claude_m5n.csv'}
FEATS=['B_t_canonical','SK_Ratio','Reactivity_Ratio','Cog_Gap']
RNG=np.random.default_rng(20270101); NPERM=2000; NBOOT=10000

raw=[]
for soc,f in SRC.items():
    d=pd.read_csv(W+'cleaned_datasets/'+f,comment='#')
    d=d.rename(columns={'Coherence':'C','Capacity':'K','Stress':'S','Abstraction':'A'})[['Year','Node','C','K','S','A']]
    d['Society']=soc; raw.append(d)
raw=pd.concat(raw); raw=raw[pd.to_numeric(raw.Year,errors='coerce').notna()]; raw['Year']=raw.Year.astype(int)
feat=system_features(raw)
feat.to_csv(f'{OUT}/new_panel_system_features_1800_2026.csv',index=False)

rup=pd.read_csv(A+'pr_gap2_ruptures_classified.csv')
def classify(rup,feat):
    fi=feat.set_index(['Society','Year']).Mean_P; out=[]
    for _,r in rup.iterrows():
        v=[fi.get((r.Society,r.Rupture_Year-k)) for k in (3,2,1)]; v=[x for x in v if x is not None and not np.isnan(x)]
        m=np.mean(v) if len(v)>=2 else np.nan
        t='unknown' if np.isnan(m) else ('deficit_crisis' if m<0 else 'coordination_transition')
        out.append((m,np.mean([x<0 for x in v]) if v else np.nan,t))
    r=rup.copy(); r['New_Window_Mean_P'],r['New_Window_Frac_Deficit'],r['New_P_Type']=zip(*out); return r

def make_panel(feat,socs,y0,y1,rupc,typecol):
    p=feat[feat.Society.isin(socs)&feat.Year.between(y0,y1)].dropna(subset=FEATS).reset_index(drop=True)
    idx={k:i for i,k in enumerate(zip(p.Society,p.Year))}
    def lab(rr,win):
        y=np.zeros(len(p),int)
        for s,yr in zip(rr.Society,rr.Rupture_Year):
            for d in win:
                i=idx.get((s,yr+d))
                if i is not None: y[i]=1
        return y
    rr=rupc[rupc.Society.isin(socs)]
    p['y_all']=lab(rr,(-3,-2,-1))
    p['y_def_stored']=lab(rr[rr[typecol]=='deficit_crisis'],(-2,-1,0))   # as stored in pr_gap2_ev_canonical.csv
    p['y_def_t31']=lab(rr[rr[typecol]=='deficit_crisis'],(-3,-2,-1))      # consistent with the pooled window
    p['y_coord_t31']=lab(rr[rr[typecol]=='coordination_transition'],(-3,-2,-1))
    return p

def loso(p,y,feats=FEATS):
    X=p[feats].values.astype(float); S=p.Society.values; res={}; oof=np.full(len(p),np.nan)
    for s in pd.unique(S):
        te=S==s
        w=fit_lr(X[~te],y[~te]); oof[te]=predict(w,X[te])
        if 0<y[te].sum()<te.sum(): res[s]=auc(y[te],oof[te])
    return pd.Series(res,dtype=float),oof

def circ_shift_labels(p,y):
    y2=y.copy()
    for s,ix in p.groupby('Society').indices.items():
        if len(ix)>1: y2[ix]=np.roll(y[ix],RNG.integers(1,len(ix)))
    return y2

def summarise(p,ycol,name,null=True):
    y=p[ycol].values; f,oof=loso(p,y)
    r=dict(analysis=name,outcome=ycol,n_rows=len(p),n_societies=p.Society.nunique(),n_pos_years=int(y.sum()),
           evaluable_folds=len(f))
    if len(f)==0: return r,f
    t,pt=ttest_1samp(f.values) if len(f)>1 else (np.nan,np.nan)
    bs=RNG.choice(f.values,(NBOOT,len(f)),replace=True).mean(1)
    r.update(mean_fold_auc=f.mean(),median_fold_auc=f.median(),ci95_lo=np.percentile(bs,2.5),ci95_hi=np.percentile(bs,97.5),
             folds_above_half=int((f>0.5).sum()),t=t,t_df=len(f)-1,t_p=pt,pooled_oof_auc=auc(y,oof) if 0<y.sum()<len(y) else np.nan)
    if null:
        nulls=[]
        for _ in range(NPERM):
            f2,_=loso(p,circ_shift_labels(p,y)); nulls.append(f2.mean() if len(f2) else np.nan)
        nulls=np.array(nulls); nulls=nulls[~np.isnan(nulls)]
        r.update(null_mean=nulls.mean(),null_p95=np.percentile(nulls,95),perm_p=(1+(nulls>=f.mean()).sum())/(1+len(nulls)),n_perm=len(nulls))
    return r,f

def type_shuffle_null(p0_builder,rupc,typecol,obs,ycol):
    """Reassign deficit/coordination labels at random among classified events (counts kept)."""
    rr=rupc.copy(); m=rr[typecol].isin(['deficit_crisis','coordination_transition']); vals=rr.loc[m,typecol].values
    out=[]
    for _ in range(NPERM):
        rr.loc[m,typecol]=RNG.permutation(vals); p=p0_builder(rr)
        f,_=loso(p,p[ycol].values); out.append(f.mean() if len(f) else np.nan)
    out=np.array(out); out=out[~np.isnan(out)]
    return dict(type_shuffle_null_mean=out.mean(),type_shuffle_null_p95=np.percentile(out,95),type_shuffle_p=(1+(out>=obs).sum())/(1+len(out)),n_type_perm=len(out))

rupn=classify(rup,feat)
NINE=['USA','China','Australia','Russia','Germany','Türkiye','Iran','Egypt','South Africa']
rupn[rupn.Society.isin(NINE)].to_csv(f'{OUT}/ruptures_nine_societies_reclassified_new_data.csv',index=False)

results=[]; folds={}
# 0. Original PR-GAP-2 reproduction (stored panel, 44 societies)
ev=pd.read_csv(A+'pr_gap2_ev_canonical.csv')
ev0=ev.dropna(subset=FEATS).reset_index(drop=True)
evd=ev0.rename(columns={'Rupture_Incoming':'y_all','Rupture_Deficit':'y_def_stored'})
r0=rup[rup.P_Type=='deficit_crisis']; s=set((a,b+d) for a,b in zip(r0.Society,r0.Rupture_Year) for d in (-3,-2,-1))
evd['y_def_t31']=[int((a,b) in s) for a,b in zip(evd.Society,evd.Year)]
for yc in ['y_all','y_def_stored','y_def_t31']:
    r,f=summarise(evd,yc,'A_original_44_societies_stored_panel',null=(yc!='y_all' or True)); results.append(r); folds[('A',yc)]=f
# 1. Original stored panel, same nine societies
ev9=evd[evd.Society.isin(NINE)].reset_index(drop=True)
for yc in ['y_all','y_def_stored','y_def_t31']:
    r,f=summarise(ev9,yc,'B_original_panel_same_nine_societies'); results.append(r); folds[('B',yc)]=f
# 2. New Claude m5n data, nine societies, 1900-2025 (primary)
build=lambda rr: make_panel(feat,NINE,1900,2025,rr,'New_P_Type')
pn=build(rupn); pn.to_csv(f'{OUT}/new_panel_nine_1900_2025_with_labels.csv',index=False)
for yc in ['y_all','y_def_stored','y_def_t31','y_coord_t31']:
    r,f=summarise(pn,yc,'C_new_claude_nine_1900_2025')
    if yc in ('y_def_stored','y_def_t31'): r.update(type_shuffle_null(build,rupn,'New_P_Type',r.get('mean_fold_auc',np.nan),yc))
    results.append(r); folds[('C',yc)]=f
# 3. New data, nine societies, 1976-2025 (the bound panel window)
build76=lambda rr: make_panel(feat,NINE,1976,2025,rr,'New_P_Type')
p76=build76(rupn)
for yc in ['y_all','y_def_stored','y_def_t31']:
    r,f=summarise(p76,yc,'D_new_claude_nine_1976_2025'); results.append(r); folds[('D',yc)]=f
# 4. New data with the ORIGINAL P_Type labels (CAMS split from the old scores), 1900-2025
buildo=lambda rr: make_panel(feat,NINE,1900,2025,rr,'P_Type')
po=buildo(rupn)
for yc in ['y_def_stored','y_def_t31']:
    r,f=summarise(po,yc,'E_new_claude_nine_1900_2025_original_split_labels'); results.append(r); folds[('E',yc)]=f

res=pd.DataFrame(results); res.to_csv(f'{OUT}/results_summary.csv',index=False)
fl=pd.concat({f'{k[0]}|{k[1]}':v for k,v in folds.items()},names=['analysis_outcome','Society']).rename('fold_auc').reset_index()
fl.to_csv(f'{OUT}/fold_aucs.csv',index=False)
# circularity context: how well the defining variable itself separates deficit windows (no model)
ctx=[]
for nm,p in [('C_new_1900_2025',pn),('A_original_44',evd.assign(Mean_P=evd.P_i))]:
    for yc in ['y_def_stored','y_def_t31']:
        f={}
        for s_,g in p.groupby('Society'):
            if 0<g[yc].sum()<len(g): f[s_]=auc(g[yc].values,-g.Mean_P.values)
        ctx.append(dict(panel=nm,outcome=yc,score='minus_Mean_P_same_year',folds=len(f),mean_fold_auc=np.mean(list(f.values()))))
pd.DataFrame(ctx).to_csv(f'{OUT}/circularity_context.csv',index=False)
json.dump(dict(seed=20270101,n_perm=NPERM,n_boot=NBOOT,feats=FEATS,model='L2 logistic regression C=1.0, unscaled, intercept unpenalised (numpy Newton solver standing in for sklearn lbfgs)',
  bond='JUNO v1.2-Final canonical B_t recomputed from raw C,K,S,A; stored Bond Strength columns not used',
  sources=SRC,wintermute_head=os.popen('git -C /home/claude/wintermute rev-parse HEAD').read().strip()),open(f'{OUT}/run_metadata.json','w'),indent=1,ensure_ascii=False)
pd.set_option('display.width',250); print(res.round(3).to_string())
print(pd.DataFrame(ctx).round(3))
