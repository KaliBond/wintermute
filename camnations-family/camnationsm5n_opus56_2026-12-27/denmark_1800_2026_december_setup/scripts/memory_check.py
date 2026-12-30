"""10-year memory by dimension in the 20 December societies and today's seven, raw and with each society's linear trend removed; and opening Abstraction by start year. Usage: memory_check.py STANDALONE SEVEN"""
import sys,pandas as pd,numpy as np
A=pd.read_csv(sys.argv[1]+'/year_metrics.csv');P=['C_mean','K_mean','S_mean','A_mean']
def ac(s,L,deg):
    if deg:s=s-np.polyval(np.polyfit(s.index-1900,s,deg),s.index-1900)
    return s.corr(s.shift(L))
for nm,Z in(('December 20 (primary)',A[A.Role=='primary']),('today 7',pd.read_csv(sys.argv[2]+'/derived/year_metrics.csv'))):
    g={s:x.set_index('Year')[P].reindex(range(x.Year.min(),x.Year.max()+1)) for s,x in Z.groupby('Society') if x.Year.diff().median()==1 and len(x)>40}
    print(nm,'annual societies',len(g))
    for d in(0,1,2):print('  trend order',d,{p:round(float(np.mean([ac(x[p].dropna() if False else x[p].interpolate(),10,d) for x in g.values()])),2) for p in P},'Abstraction first in',sum(max(P,key=lambda p:ac(x[p].interpolate(),10,d))=='A_mean' for x in g.values()))
f=A.sort_values('Year').groupby(['Role','Society']).first()[['Year','A_mean']];print(f.sort_values('Year').round(1).to_string())
