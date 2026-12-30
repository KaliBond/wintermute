import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
from numpy.linalg import solve
P=argparse.ArgumentParser();P.add_argument('data');P.add_argument('--out',default='.');a=P.parse_args()
out=Path(a.out);out.mkdir(exist_ok=True,parents=True)
src=Path(a.data); sha=hashlib.sha256(src.read_bytes()).hexdigest()
d=pd.read_csv(src,low_memory=False)
C=['Coherence','Capacity','Stress','Abstraction']
N=['Archive','Craft','Flow','Hands','Helm','Lore','Shield','Stewards']
assert not d.duplicated(['Society','Year','Node']).any()
assert d.groupby(['Society','Year']).size().eq(8).all()
assert set(d.Node)==set(N)
assert d[C].notna().all().all() and ((d[C]>=0)&(d[C]<=10)).all().all()
d=d.sort_values(['Society','Node','Year']).reset_index(drop=True)
d['V']=d.Coherence+d.Capacity+.5*d.Abstraction-d.Stress
d['M']=d.Capacity-d.Stress
assert np.max(np.abs(d.V-d.Node_Value_Calc))<1e-10
d['psi']=d.Coherence*d.Abstraction
grp=d.groupby(['Society','Node'],sort=False)
yr=d.Year
current=d[C].to_numpy()
for j,c in enumerate(C):
    d['other_'+c]=(d.groupby(['Society','Year'])[c].transform('sum')-d[c])/7
for lag in [1,3]:
    for c in C: d[f'd_{c}_{lag}']=d[c]-grp[c].shift(lag)
d['prev_M']=grp.M.shift(1)
past=(yr-grp.Year.shift(3)==3)
# fixed scalings, not learned from test folds
core=(current-5)/5
parts=[np.ones((len(d),1)),core,core**2,core**3,
       d[[f'd_{c}_{lag}' for lag in [1,3] for c in C]].to_numpy()/5,
       (d[['other_'+c for c in C]].to_numpy()-5)/5,
       ((yr.to_numpy()-1900)/100)[:,None],
       np.column_stack([(d.Node==n).to_numpy(float) for n in N[1:]])]
X=np.column_stack(parts); Xlin=np.column_stack([parts[i] for i in [0,1,4,5,6,7]])
interaction=(core[:,0]*core[:,3])[:,None]
def run(mask,y,alpha=.05,linear=False,seed=20261221):
    X0=(Xlin if linear else X)[mask];X1=np.column_stack([X0,interaction[mask]])
    y=np.array(y[mask],float);g=d.loc[mask,'Society'].to_numpy(); societies=np.unique(g)
    n=len(societies);rng=np.random.default_rng(seed)
    mats=[];vecs=[]; xy=[]
    for s in societies:
        m=g==s;xx=X1[m];yy=y[m];nn=len(yy)
        mats.append(xx.T@xx/nn);vecs.append(xx.T@yy/nn);xy.append((xx,yy))
    A=np.array(mats);b=np.array(vecs); AA=A.sum(0); bb=b.sum(0)
    p=X1.shape[1];pen=np.eye(p)*alpha;pen[0,0]=0
    fit=solve(AA+pen,bb)
    loss=[]; per=[]
    for i,(xx,yy) in enumerate(xy):
        b1=solve(AA-A[i]+pen,bb-b[i]);b0=solve((AA-A[i]+pen)[:-1,:-1],(bb-b[i])[:-1])
        l0=np.mean((yy-xx[:,:-1]@b0)**2);l1=np.mean((yy-xx@b1)**2)
        loss.append([l0,l1]);per.append((societies[i],len(yy),l0,l1,l0-l1,b1[-1]))
    loss=np.array(loss);delta=loss[:,0]-loss[:,1]
    W=rng.multinomial(n,np.ones(n)/n,size=2000)
    boots_loss=W@delta/n
    boots_beta=[]
    for w in W:
        boots_beta.append(solve(np.einsum('i,ijk->jk',w,A)+pen,w@b)[-1])
    ci=lambda v: np.quantile(v,[.025,.975])
    l0,l1=loss.mean(0);bl,bh=ci(boots_beta);dl,dh=ci(boots_loss)
    return dict(n=len(y),societies=n,mean_outcome=y.mean(),interaction_coef=fit[-1],
        beta_lo=bl,beta_hi=bh,baseline_rmse=np.sqrt(l0),augmented_rmse=np.sqrt(l1),
        delta_mse=l0-l1,d_mse_lo=dl,d_mse_hi=dh,
        percent_rmse_improvement=100*(1-np.sqrt(l1/l0)),societies_improved=int((delta>0).sum())),per
results=[];per_rows=[]
for h in [1,3,5]:
    complete=past & (grp.Year.shift(-h)-yr==h)
    mask=complete & (d.M<0)
    outcomes={'delta_M':grp.M.shift(-h)-d.M,'delta_V':grp.V.shift(-h)-d.V,
              'delta_K':grp.Capacity.shift(-h)-d.Capacity,'minus_delta_S':d.Stress-grp.Stress.shift(-h)}
    runs=[('main',m,k,.05,False) for k,m in [(k,mask) for k in outcomes] if h==3 or k in ['delta_M','delta_V']]
    if h==3:
      runs += [('onset',mask&(d.prev_M>=0),'delta_M',.05,False),
            ('nonstatic_prior',mask&(d[[f'd_{c}_3' for c in C]].abs().sum(axis=1)>0),'delta_M',.05,False),
            ('positive_margin',complete&(d.M>0),'delta_M',.05,False),
            ('weak_ridge',mask,'delta_M',.005,False),('strong_ridge',mask,'delta_M',.5,False),
            ('linear_baseline',mask,'delta_M',.05,True)]
    for variant,m,k,alpha,linear in runs:
        res,per=run(m.to_numpy(),outcomes[k],alpha,linear)
        tag=dict(horizon=h,variant=variant,outcome=k,alpha=alpha)
        print(tag,res,flush=True);results.append({**tag,**res})
        for s,n,l0,l1,dd,beta in per:per_rows.append({**tag,'society':s,'n':n,'mse_baseline':l0,'mse_augmented':l1,'delta_mse':dd,'heldout_model_beta':beta})
pd.DataFrame(results).to_csv(out/'adaptation_results.csv',index=False)
pd.DataFrame(per_rows).to_csv(out/'adaptation_by_society.csv',index=False)
audit={'sha256':sha,'n_rows':len(d),'n_societies':d.Society.nunique(),'society_years':len(d)//8,'min_year':int(d.Year.min()),'max_year':int(d.Year.max()),'negative_margin_rows':int((d.M<0).sum()),'max_v_discrepancy':float((d.V-d.Node_Value_Calc).abs().max()),'input':'Wintermute juno/JUNO_Unified_Dataset.csv','commit':'592ab7fed57593771b9b3852fe349b300aa1383c'}
(out/'input_audit.json').write_text(json.dumps(audit,indent=2))
# Post hoc diagnostic: raw association on exactly the same eligible observations.
unadjusted=[]
for h in [1,3,5]:
    m=past & (grp.Year.shift(-h)-yr==h) & (d.M<0)
    for outcome in ['M','V']:
        dy=grp[outcome].shift(-h)-d[outcome]
        unadjusted.append({'horizon':h,'outcome':'delta_'+outcome,'n':int(m.sum()),
                           'pearson_r':d.loc[m,'psi'].corr(dy[m]),
                           'spearman_r':d.loc[m,'psi'].corr(dy[m],method='spearman')})
pd.DataFrame(unadjusted).to_csv(out/'adaptation_unadjusted_posthoc.csv',index=False)
