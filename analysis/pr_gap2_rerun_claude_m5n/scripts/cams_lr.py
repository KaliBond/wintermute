"""Numpy stand-ins for the sklearn/scipy pieces PR-GAP-2 used.
LogisticRegression(C=1.0), lbfgs semantics: minimise 0.5*||w||^2 + C*sum(logloss); intercept unpenalised.
"""
import numpy as np, math
def fit_lr(X, y, C=1.0, iters=100):
    X=np.asarray(X,float); y=np.asarray(y,float)
    n,k=X.shape; Z=np.hstack([X,np.ones((n,1))]); w=np.zeros(k+1)
    R=np.eye(k+1)/C; R[-1,-1]=0.0
    for _ in range(iters):
        eta=Z@w; pr=1/(1+np.exp(-eta))
        g=Z.T@(pr-y)+R@w
        H=(Z*(pr*(1-pr))[:,None]).T@Z+R+1e-10*np.eye(k+1)
        step=np.linalg.solve(H,g); w-=step
        if np.max(np.abs(step))<1e-10: break
    return w
def predict(w,X):
    Z=np.hstack([np.asarray(X,float),np.ones((len(X),1))]); return 1/(1+np.exp(-(Z@w)))
def auc(y,s):
    y=np.asarray(y); s=np.asarray(s,float)
    order=np.argsort(s,kind='mergesort'); ranks=np.empty(len(s)); 
    ss=s[order]; i=0; rk=np.empty(len(s))
    while i<len(s):
        j=i
        while j+1<len(s) and ss[j+1]==ss[i]: j+=1
        rk[i:j+1]=(i+j)/2+1; i=j+1
    ranks[order]=rk
    n1=y.sum(); n0=len(y)-n1
    return (ranks[y==1].sum()-n1*(n1+1)/2)/(n1*n0)
def _betacf(a,b,x):
    MAXIT=300; EPS=3e-14; FPMIN=1e-300
    qab=a+b; qap=a+1; qam=a-1; c=1.0; d=1-qab*x/qap
    d=FPMIN if abs(d)<FPMIN else d; d=1/d; h=d
    for m in range(1,MAXIT+1):
        m2=2*m; aa=m*(b-m)*x/((qam+m2)*(a+m2))
        d=1+aa*d; d=FPMIN if abs(d)<FPMIN else d; c=1+aa/c; c=FPMIN if abs(c)<FPMIN else c; d=1/d; h*=d*c
        aa=-(a+m)*(qab+m)*x/((a+m2)*(qap+m2))
        d=1+aa*d; d=FPMIN if abs(d)<FPMIN else d; c=1+aa/c; c=FPMIN if abs(c)<FPMIN else c; d=1/d; de=d*c; h*=de
        if abs(de-1)<EPS: break
    return h
def betainc(a,b,x):
    if x<=0: return 0.0
    if x>=1: return 1.0
    bt=math.exp(math.lgamma(a+b)-math.lgamma(a)-math.lgamma(b)+a*math.log(x)+b*math.log(1-x))
    return bt*_betacf(a,b,x)/a if x<(a+1)/(a+b+2) else 1-bt*_betacf(b,a,1-x)/b
def t_sf2(t,df):
    """two-sided p for t statistic"""
    x=df/(df+t*t); return betainc(df/2,0.5,x)
def ttest_1samp(v,mu=0.5):
    v=np.asarray(v,float); n=len(v); m=v.mean(); sd=v.std(ddof=1)
    if n<2 or sd==0: return float('nan'),float('nan')
    t=(m-mu)/(sd/math.sqrt(n)); return t, t_sf2(t,n-1)
