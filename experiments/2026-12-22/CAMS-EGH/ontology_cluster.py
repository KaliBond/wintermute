from pathlib import Path
import argparse,hashlib,json
import pandas as pd,numpy as np
from scipy.cluster.hierarchy import linkage,fcluster
from scipy.spatial.distance import squareform
from sklearn.metrics import silhouette_score,adjusted_rand_score
p=argparse.ArgumentParser();p.add_argument('data');p.add_argument('--out',default='.');a=p.parse_args();out=Path(a.out);out.mkdir(exist_ok=True,parents=True)
d=pd.read_excel(a.data);d['v']=d.Variable.str.lower().str.strip().str.replace(r'\s+',' ',regex=True);d['val']=d['Value From'].astype(str).str.strip().str.lower()
ix=['NGA','Polity']; d=d[d['Value Note'].isin(['simple','range'])].copy()
all_keys=pd.MultiIndex.from_frame(d[ix].drop_duplicates())
scalevars=['polity population','polity territory','population of the largest settlement']
num=d[d.v.isin(scalevars)].copy();num['num']=pd.to_numeric(num['Value From'],errors='coerce');num['end']=pd.to_numeric(num['Value To'],errors='coerce');num.loc[(num['Value Note']=='range')&num.end.notna(),'num']=(num.num+num.end)/2
num=num[(num.num>0)&num.num.notna()]
# discard conflicting numeric values
g=num.groupby(ix+['v']).num.agg(['first','nunique']);g.loc[g['nunique']!=1,'first']=np.nan
scale=np.log10(g['first'].unstack('v').reindex(all_keys)[scalevars])
ngas=np.array(all_keys.get_level_values('NGA')); unique=np.unique(ngas)
weights=np.zeros(len(all_keys))
for r in unique: weights[ngas==r]=1/(ngas==r).sum()
def prep(strict):
 vals={'present':1,'absent':0}
 if not strict: vals.update({'inferred present':1,'inferred absent':0})
 b=d[d.val.isin(vals)].copy();b['binary']=b.val.map(vals)
 g=b.groupby(ix+['v']).binary.agg(['first','nunique'])
 g.loc[g['nunique']!=1,'first']=np.nan
 M=g['first'].unstack('v').reindex(all_keys)
 threshold=.45 if strict else .6
 observed=M.notna().mean();frac=M.mean()
 keep=(observed>=threshold)&(frac>=.1)&(frac<=.9)
 M=M.loc[:,keep]
 return M
def resid(M, W, controls):
 Y=M.copy(); S=scale[['polity population']].to_numpy() if controls=='population' else scale.to_numpy()
 goodscale=np.isfinite(S).all(1)
 if not controls: return Y
 for j in range(Y.shape[1]):
  m=goodscale&np.isfinite(Y[:,j])&(W>0)
  X=np.column_stack([np.ones(m.sum()),S[m]])
  sw=np.sqrt(W[m]);coef=np.linalg.lstsq(X*sw[:,None],Y[m,j]*sw,rcond=None)[0]
  Y[:,j]=np.nan
  Y[m,j]=M[m,j]-X@coef
 return Y
def corr(Y,W):
 m=np.isfinite(Y).astype(float);z=np.nan_to_num(Y,nan=0)
 n=m[W>0].T@m[W>0]
 w=m.T@(W[:,None]*m)
 sx=z.T@(W[:,None]*m); s2=(z*z).T@(W[:,None]*m);c=z.T@(W[:,None]*z)
 with np.errstate(divide='ignore',invalid='ignore'):
  cov=c-sx*sx.T/w; var=s2-sx*sx/w
  r=cov/np.sqrt(var*var.T)
 r=np.clip(r,-1,1);np.fill_diagonal(r,1)
 # do not substitute guesses for undefined pair correlations
 if np.any(n<50) or not np.isfinite(r).all():return None,n
 return r,n
def cluster(r,k=None):
 dist=np.clip(1-r,0,2);np.fill_diagonal(dist,0)
 Z=linkage(squareform(dist,checks=False),method='average')
 vals=[]
 for i in range(2,min(12,len(r)-1)+1):
  lab=fcluster(Z,i,criterion='maxclust')
  if len(np.unique(lab))>1: vals.append((i,float(silhouette_score(dist,lab,metric='precomputed'))))
 if k is None:k=max(vals,key=lambda z:z[1])[0]
 return fcluster(Z,k,criterion='maxclust'),vals,k,Z
summaries=[];members=[];silhouettes=[];rng=np.random.default_rng(20261221)
for strict,controls in [(False,False),(False,True),(True,False),(True,True),(False,"population"),(True,"population")]:
 M=prep(strict);names=M.columns.tolist();Y=M.to_numpy(); print('strict',strict,'features',len(names),'complete scale',scale.notna().all(1).sum(),flush=True)
 title=('explicit' if strict else 'inferred_included')+('_population_adjusted_posthoc' if controls=='population' else ('_scale_adjusted' if controls else '_raw'))
 R,n=corr(resid(Y,weights,controls),weights)
 if R is None:
  print(title,'failed pairwise coverage',int(n.min()),flush=True)
  summaries.append(dict(analysis=title,features=len(names),failure='undefined pair correlation or n<50',min_pair_n=int(n.min())));continue
 lab,vals,k,Z=cluster(R);lab8,_,_,_=cluster(R,8)
 ari=[];boot_k=[];valid=0; co=np.zeros_like(R)
 for trial in range(200):
  c=rng.multinomial(len(unique),np.ones(len(unique))/len(unique));W=weights*np.array([c[np.searchsorted(unique,x)] for x in ngas])
  rr,_=corr(resid(Y,W,controls),W)
  if rr is None:continue
  l,_,_,_=cluster(rr,k);ari.append(adjusted_rand_score(lab,l));co+=(l[:,None]==l[None,:]);valid+=1
  _,_,bk,_=cluster(rr);boot_k.append(bk)
 summaries.append(dict(analysis=title,features=len(names),polity_NGA_units=len(all_keys),complete_scale=int(scale.notna().all(1).sum()),min_pair_n=int(n.min()),selected_k=k,selected_silhouette=dict(vals)[k],k8_silhouette=dict(vals).get(8),bootstrap_valid=valid,median_ARI=float(np.median(ari)) if ari else None,ARI_lo=float(np.quantile(ari,.025)) if ari else None,ARI_hi=float(np.quantile(ari,.975)) if ari else None,boot_selected_k_mode=int(pd.Series(boot_k).mode().iloc[0]) if boot_k else None))
 for i,v in enumerate(names):members.append(dict(analysis=title,variable=v,cluster=int(lab[i]),forced_k8=int(lab8[i]),coverage=float(M[v].notna().mean())))
 for i,s in vals:silhouettes.append(dict(analysis=title,k=i,silhouette=s))
 pd.DataFrame(R,index=names,columns=names).to_csv(out/f'{title}_correlation.csv')
 if valid: pd.DataFrame(co/valid,index=names,columns=names).to_csv(out/f'{title}_coassignment.csv')
 print(summaries[-1],flush=True)
 for j in sorted(set(lab)): print(j,[names[i] for i in range(len(names)) if lab[i]==j],flush=True)
pd.DataFrame(summaries).to_csv(out/'ontology_summary.csv',index=False);pd.DataFrame(members).to_csv(out/'ontology_memberships.csv',index=False);pd.DataFrame(silhouettes).to_csv(out/'ontology_silhouette.csv',index=False)
(out/'ontology_input_audit.json').write_text(json.dumps({'sha256':hashlib.sha256(Path(a.data).read_bytes()).hexdigest(),'original_rows':int(pd.read_excel(a.data).shape[0]),'polity_NGA_units':len(all_keys),'NGA_count':len(unique),'source':'datasets/seshat sc_dataset.12.2017.xlsx','commit':'ba0cdc943c7f938662afb29807c65a37478941bc'},indent=2))
