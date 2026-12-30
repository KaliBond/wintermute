"""Figures for the ten-country report. Run after metrics.py, from the repo root:
    python reports/ten-countries-2026-12/plots.py"""
import pandas as pd,numpy as np,matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.gridspec import GridSpec
import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
os.makedirs('figures',exist_ok=True)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'font.family':'DejaVu Sans'})
M=pd.read_csv('data/country_metrics.csv');N=pd.read_csv('data/country_nodes.csv')
RC={'Stable Adaptive':'#2e8b57','Strained':'#f0c419','Local Node Failure':'#f28e2b','Phantom Type II':'#b07aa1','Systemic Crisis':'#d62728','Freeze/Collapse':'#3a0d0d'}
order=[n for n in ['Helm','Shield','Lore','Stewards','Craft','Hands','Archive','Flow'] if n in set(N.Node)]
assert len(order)==8,set(N.Node)
EV={'Sweden':[(1917,'1917'),(1932,'1932'),(1962,'1962 peak'),(1992,'1992 krona\ncrisis')],
'USA':[(1814,'1814 Washington\nburned'),(1861,'1861\nCivil War'),(1932,'1932\nDepression'),(1964,'1964 peak'),(2020,'2020')],
'China':[(1860,'1860 Opium War'),(1911,'1911'),(1948,'1948 civil war'),(1967,'1967 Cultural\nRevolution'),(2017,'2017 peak')],
'Russia':[(1917,'1917\nrevolutions'),(1941,'1941'),(1973,'1973 peak'),(1998,'1998'),(2022,'2022')],
'Thailand':[(1893,'1893'),(1944,'1944'),(1976,'1976\ncoup'),(1987,'1987 peak'),(1997,'1997 baht\ncrisis')],
'Iraq':[(1941,'1941'),(1979,'1979 peak'),(2003,'2003 invasion'),(2014,'2014 IS')],
'Iran':[(1871,'1870–72'),(1918,'1918'),(1941,'1941'),(1973,'1973 peak'),(1980,'1980 war\nwith Iraq'),(2026,'2026')],
'Israel':[(2013.75,'2013Q4 peak'),(2020.0,'2020Q1'),(2023.0,'2023Q1'),(2023.75,'2023Q4 low')],
'Saudi Arabia':[(2016.5,'2016Q3'),(2018.75,'2018Q4'),(2023.25,'2023Q2 peak'),(2026.0,'2026Q1')],
'UAE':[(2020.25,'2020Q2'),(2025.5,'2025Q3 peak'),(2026.0,'2026Q1')]}
def runs(d):
    s=0;r=d.Regime.values
    for i in range(1,len(r)+1):
        if i==len(r) or r[i]!=r[s]: yield s,i-1,r[s]; s=i
def panel(c):
    d=M[M.Series==c].sort_values('t').reset_index(drop=True);n=N[N.Series==c]
    q=np.median(np.diff(d.t))<.9;st=.25 if q else 1;t=d.t.values
    f=plt.figure(figsize=(13,14));g=GridSpec(4,2,height_ratios=[2.5,1.7,1.15,1.5],hspace=.42,wspace=.24,left=.085,right=.93,top=.925,bottom=.05)
    a=f.add_subplot(g[0,:])
    for i,j,r in runs(d): a.axvspan(t[i]-st/2,t[j]+st/2,color=RC[r],alpha=.28 if r!='Freeze/Collapse' else .55,lw=0)
    e=d.dropna(subset=['V_lo'])
    h=[]
    if len(e): h.append(a.fill_between(e.t,e.V_lo,e.V_hi,color='#1f4e79',alpha=.22,lw=0,label='Range between scoring passes'))
    h+=a.plot(t,d.Vbar,color='#12304d',lw=2,label='Average node score V̄');h+=a.plot(t,d.Vmin,color='#a3182b',lw=1.1,label='Weakest node score')
    if c=='Iran':
        r=M[M.Series=='Iran (run 1)'].sort_values('t');h+=a.plot(r.t,r.Vbar,color='#555',lw=1,ls=':',label='V̄, earlier run 1')
    a.axhline(0,color='k',lw=.6);lo=min(d.Vmin.min(),-1);hi=max(d.Vbar.max(),e.V_hi.max() if len(e) else 0)
    a.set_ylim(lo-.8,hi+5);a.set_xlim(t[0]-st/2,t[-1]+st/2)
    span=t[-1]-t[0];last=[-1e9,-1e9]
    for x,s in EV[c]:
        y=d.Vbar[np.argmin(abs(t-x))];lvl=0 if x-last[0]>span*.12 else 1
        last[lvl]=x;yt=hi+(3.4 if lvl==0 else 1.2)
        ha='right' if x>t[0]+span*.95 else 'left' if x<t[0]+span*.04 else 'center'
        a.annotate(s,(x,y),(x,yt),ha=ha,va='center',fontsize=9,arrowprops=dict(arrowstyle='-',color='#333',lw=.7))
    a.set_ylabel('Score');a.set_title('Average and weakest-node score, shaded by regime',loc='left',fontsize=11,fontweight='bold')
    leg=[Patch(color=RC[r],alpha=.5,label=r) for r in RC if r in set(d.Regime)]
    a.legend(handles=h+leg,loc='upper center',bbox_to_anchor=(.5,-.07),ncol=5,frameon=False,fontsize=9)
    b=f.add_subplot(g[1,:]);P=n.pivot_table(index='Node',columns='t',values='V').reindex(index=order,columns=t)
    im=b.imshow(np.ma.masked_invalid(P.values),aspect='auto',cmap='RdYlBu',vmin=-5,vmax=20,extent=[t[0]-st/2,t[-1]+st/2,8,0],interpolation='nearest');b.set_facecolor('#bbb')
    b.set_yticks(np.arange(8)+.5,order);b.set_title('Score of each node over time',loc='left',fontsize=11,fontweight='bold')
    cx=b.inset_axes([1.01,0,.012,1]);f.colorbar(im,cax=cx,label='Node score V')
    k=f.add_subplot(g[2,:]);l1,=k.plot(t,d.Bbar,color='#0b7a75',lw=1.6,label='Mean bond strength B̄ (left)');k.set_ylabel('B̄');k.set_xlim(t[0]-st/2,t[-1]+st/2)
    k2=k.twinx();k2.spines['right'].set_visible(True);l2,=k2.plot(t,d.lam2,color='#c26a00',lw=1.1,label='Network cohesion λ₂ (right)');k2.set_ylabel('λ₂')
    k.set_ylim(0,d.Bbar.max()*1.3);k2.set_ylim(0,d.lam2.max()*1.3)
    k.set_title('How strongly the nodes are tied together',loc='left',fontsize=11,fontweight='bold');k.legend(handles=[l1,l2],loc='upper right',ncol=2,frameon=False,fontsize=9,bbox_to_anchor=(1,1.2))
    w=f.add_subplot(g[3,0]);v=(d.Vmin_node.value_counts(normalize=True)*100).reindex(order).fillna(0)
    w.barh(order,v,color='#a3182b',alpha=.8);w.invert_yaxis();w.set_xlim(0,max(v)*1.15)
    for i,x in enumerate(v): w.text(x+max(v)*.015,i,f'{x:.0f}%',va='center',fontsize=9)
    w.set_title(f"How often each node is the weakest\n(% of {'quarters' if q else 'years'})",loc='left',fontsize=11,fontweight='bold')
    z=f.add_subplot(g[3,1]);L=n[n.t==t[-1]].set_index('Node').V.reindex(order)
    back=2016 if not q else 2016.75;lab='2016' if not q else '2016Q4'
    O=n[abs(n.t-back)<.01].set_index('Node').V.reindex(order);assert O.notna().all()
    y=np.arange(8);z.hlines(y,O,L,color='#999',lw=2,zorder=1);z.scatter(O,y,color='white',edgecolor='#333',s=45,zorder=2,label=lab);z.scatter(L,y,color='#12304d',s=50,zorder=3,label=str(d.Period.iloc[-1]))
    z.set_yticks(y,order);z.invert_yaxis();z.set_xlim(min(-2,L.min()-1),max(20,O.max()+1));z.axvline(0,color='k',lw=.6);z.grid(axis='x',alpha=.3);z.set_xlabel('Node score V')
    z.set_title(f'Node scores now compared with {lab}',loc='left',fontsize=11,fontweight='bold',pad=20);z.legend(loc='lower right',bbox_to_anchor=(1,.98),frameon=False,ncol=2,fontsize=9)
    nm={'USA':'United States','UAE':'United Arab Emirates'}.get(c,c)
    f.suptitle(f"{nm}, {d.Period.iloc[0]}–{d.Period.iloc[-1]}",x=.085,ha='left',fontsize=18,fontweight='bold',y=.975)
    f.savefig(f"figures/{c.lower().replace(' ','_')}.png",dpi=130);plt.close(f)
C=list(EV)
for c in C: panel(c)
# overview
f,ax=plt.subplots(2,1,figsize=(13,12),gridspec_kw={'height_ratios':[1.2,1],'hspace':.35});a=ax[0]
for i,c in enumerate(C):
    d=M[M.Series==c].sort_values('t').reset_index(drop=True);h=(d.Regime.value_counts(normalize=True)*100).reindex(RC).fillna(0);x=0
    for r in RC:
        a.barh(i,h[r],left=x,color=RC[r])
        if h[r]>=5:a.text(x+h[r]/2,i,f'{h[r]:.0f}',ha='center',va='center',fontsize=9,color='black' if r in('Strained','Local Node Failure') else 'white')
        x+=h[r]
a.set_yticks(range(10),[f"{c} ({M[M.Series==c].Period.iloc[0]}–{str(M[M.Series==c].Period.iloc[-1])})" for c in C]);a.invert_yaxis();a.set_xlim(0,100);a.set_xlabel('% of scored periods')
a.set_title('Share of time in each regime (periods differ, so compare with care)',loc='left',fontweight='bold');a.legend(handles=[Patch(color=RC[r],label=r) for r in RC],ncol=6,frameon=False,loc='upper center',bbox_to_anchor=(.4,-.1),fontsize=9)
b=ax[1];rows=[]
for c in C:
    l=M[M.Series==c].sort_values('t').iloc[-1];rows.append((c,l.Period,l.Vbar,l.Vmin,l.Vmin_node,l.Regime))
rows.sort(key=lambda r:-r[2])
for i,r in enumerate(rows):
    b.hlines(i,r[3],r[2],color='#bbb',lw=2);b.scatter(r[2],i,s=110,color=RC[r[5]],edgecolor='#222',zorder=3);b.scatter(r[3],i,s=60,marker='D',color='white',edgecolor=RC[r[5]],lw=2,zorder=3);b.text(16.2,i,f'{r[5]}; weakest: {r[4]}',va='center',fontsize=9)
b.set_yticks(range(10),[f'{r[0]} ({r[1]})' for r in rows]);b.invert_yaxis();b.set_xlim(-6,23);b.set_xticks(range(-5,16,5));b.axvline(0,color='k',lw=.6);b.set_xlabel('Score (circle = average V̄, diamond = weakest node)')
b.set_title('Latest reading, provisional 2026',loc='left',fontweight='bold')
f.subplots_adjust(left=.2,right=.97,top=.96,bottom=.06);f.savefig('figures/overview.png',dpi=130)
for r in rows:print(r)
