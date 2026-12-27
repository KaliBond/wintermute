"""Aggregate the 35 passes (camnationsm5n steps A-F) and recompute derivatives. Usage: aggregate.py OUT
Block 1/2 follow the skill (mean of 1-decimal means; exponential bond). derived/ uses JUNO v1.2-Final from the raw means."""
import csv,sys,math,statistics as st,numpy as np
from decimal import Decimal,ROUND_HALF_UP
O=sys.argv[1].rstrip('/')
RUN={'Denmark':'dk b4 f9 m2 r7 w5','Netherlands':'nl c8 h3 p6 t1 z5','Latvia':'lv b3 g8 k1 q6 v9','Lithuania':'lt a7 d2 j5 n8 s4','Ireland':'ie c1 f6 l9 r3 y7','Spain':'es b8 g4 h1 m7 x3','Portugal':'pt d6 h9 k3 s1 w8'}
N=['Helm','Shield','Lore','Stewards','Craft','Hands','Archive','Flow'];D=['Coherence','Capacity','Stress','Abstraction'];Y=range(1800,2027)
r=lambda x,n:float(Decimal(repr(x)).quantize(Decimal(1).scaleb(-n),rounding=ROUND_HALF_UP))
f=lambda x:'NA' if x is None else str(x)
def load(p,soc):
    rows=list(csv.reader(open(p))); assert rows[0]==['Society','Year','Node']+D,p
    d={}
    want=[(y,n) for y in Y for n in N]; assert [(int(x[1]),x[2]) for x in rows[1:]]==want,p
    for x in rows[1:]:
        assert x[0]==soc and len(x)==7; v=[None if t=='NA' else int(t) for t in x[3:]]; assert all(t is None or 1<=t<=10 for t in v); d[int(x[1]),x[2]]=v
    return d
def regime(V,Vn,s,B):
    V,Vn,s,B=[round(float(x),6) for x in(V,Vn,s,B)]
    if V<0 and Vn<-3 and B<.15:return 'Freeze/Collapse'
    if V<6 and Vn<0 and B<.2:return 'Systemic Crisis'
    if s<-.65:return 'Phantom Type II'
    if Vn<4:return 'Local Node Failure'
    if V>10 and Vn>5 and B>.28 and s>-.25:return 'Stable Adaptive'
    return 'Strained' if V>=4 else 'Unclassified'
def juno(M):
    C,K,S,A=M.T;V=C+K-S+.5*A;dl=K-S;s=A*C/100*np.sign(dl)*np.maximum(abs(dl),.1);q=(.6*C+.4*A)/10;w=np.sqrt(q)*2**(-S/10)
    B=np.outer(w,w);np.fill_diagonal(B,0);g=B.sum(1);l=np.linalg.eigvalsh(np.diag(g)-B)[1];bs=g/7
    return V,s,q,bs,l,regime(V.mean(),V.min(),s.min(),bs.mean())
NM=[];YM=[];PY=[]
for soc,spec in RUN.items():
    c,*ids=spec.split();ids=[f'{c}_{i}' for i in ids];data={i:load(f'{O}/raw/{i}/1800_2026.csv',soc) for i in ids}
    m={};b1=[];b2=[]
    for y in Y:
        for n in N:
            cols=list(zip(*[data[i][y,n] for i in ids]));mm=[];sd=[];ne=[]
            for v in cols:
                v=[x for x in v if x is not None];ne.append(len(v));ok=len(v)>=3
                mm.append(r(st.mean(v),1) if ok else None);sd.append(r(st.stdev(v),2) if ok else None)
            m[y,n]=mm;Vs=[a+k-s+.5*b for a,k,s,b in (data[i][y,n] for i in ids) if None not in(a,k,s,b)]
            e=[max(Vs)-min(Vs),min(Vs),max(Vs)] if len(Vs)>=3 else [None]*3
            nv=None if None in mm else r(mm[0]+mm[1]-mm[2]+.5*mm[3],1)
            b1.append([y,n]+mm+[nv]);b2.append([y,n]+sd+e+[min(ne),r((20-sum(ne))/20,2)])
    def bond(y,n):
        a=m[y,n]
        if None in(a[0],a[2],a[3]):return None,0
        B=[(.6*a[0]*b[0]+.4*a[3]*b[3])*math.exp(-(a[2]+b[2])/20) for j in N if j!=n for b in[m[y,j]] if None not in(b[0],b[2],b[3])]
        return (r(st.mean(B),3) if len(B)>=4 else None),len(B)
    for t,h,bb,k in(('ENS','Society,Year,Node,Coherence,Capacity,Stress,Abstraction,Node Value,Bond Strength',b1,0),('ENV','Society,Year,Node,C_sd,K_sd,S_sd,A_sd,V_range,V_min,V_max,n_eff,NA_rate,bond_n',b2,1)):
        open(f'{O}/aggregated/{soc}_{t}_1800_2026_claude_m5n_opus56_revised_setup.csv','w').write(h+'\n'+''.join(','.join([soc]+[f(x) for x in q]+[f(bond(q[0],q[1])[k])])+'\n' for q in bb))
    for x in b2: assert (x[-2]<5)==(x[-1]>0)
    for y in Y:
        M=[m[y,n] for n in N]
        if any(None in x for x in M):continue
        M=np.array(M,float);V,s,q,bs,l,R=juno(M)
        for i,n in enumerate(N):NM.append([soc,y,n,*M[i],V[i],s[i],q[i],bs[i]])
        YM.append([soc,y,*M.mean(0),V.mean(),V.min(),N[V.argmin()],s.min(),bs.mean(),l,R])
        for i in ids:
            P=[data[i][y,n] for n in N]
            if any(None in x for x in P):continue
            v,s2,_,b_,l2,R2=juno(np.array(P,float));PY.append([soc,i,y,v.mean(),v.min(),b_.mean(),l2,R2])
def w(p,h,X):
    with open(f'{O}/derived/{p}','w',newline='') as g:
        z=csv.writer(g);z.writerow(h.split(','));z.writerows([[round(float(t),6) if isinstance(t,(float,np.floating)) else t for t in x] for x in X])
w('node_metrics.csv','Society,Year,Node,Coherence,Capacity,Stress,Abstraction,Node_Value,Activation_s,Quality_q,Bond_Strength',NM)
w('year_metrics.csv','Society,Year,C_mean,K_mean,S_mean,A_mean,V_mean,V_min,V_min_node,s_min,B_mean,lambda2,Regime',YM)
w('pass_year_metrics.csv','Society,Pass,Year,V_mean,V_min,B_mean,lambda2,Regime',PY)
print('years complete:',{s:sum(x[0]==s for x in YM) for s in RUN})
