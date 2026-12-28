import pickle,pandas as pd,numpy as np
import os
HERE=os.path.dirname(os.path.abspath(__file__))
REPO=os.path.abspath(os.path.join(HERE,'..','..'))

pd.set_option('display.width',250); pd.set_option('display.max_columns',40); pd.set_option('display.max_rows',200)
D=pickle.load(open(os.path.join(HERE,'_divdata.pkl'),'rb'))
NODES=['Helm','Shield','Lore','Stewards','Craft','Hands','Archive','Flow']
def per_v(y):
    if y<=1945: return '1945 division'
    if y<=1953: return '1946-53 war with France'
    if y==1954: return '1954 Geneva'
    if y<=1959: return '1955-59 two states'
    if y<=1964: return '1960-64 insurgency'
    if y<=1972: return '1965-72 US combat war'
    if y<=1974: return '1973-74 after Paris'
    return '1975 end'
def per_k(y):
    if y<=1947: return '1945-47 occupation'
    if y<=1949: return '1948-49 two states'
    if y<=1953: return '1950-53 Korean War'
    if y<=1960: return '1954-60 reconstruction'
    if y<=1979: return '1961-79'
    if y<=1990: return '1980-90'
    if y<=1999: return '1991-99'
    if y<=2011: return '2000-11'
    return '2012-26'
for pair,(n,s,pf) in {'vietnam':('NV','SV',per_v),'korea':('NK','SK',per_k)}.items():
    nn,ns=D[n]; sn,ss=D[s]
    m=ns.merge(ss,on='Year',suffixes=('_N','_S'),how='outer').sort_values('Year')
    m.insert(1,'Period',m.Year.map(pf))
    m['Vmean_gap_N_minus_S']=(m.V_mean_N-m.V_mean_S).round(3)
    m['Bmean_gap_N_minus_S']=(m.B_mean_N-m.B_mean_S).round(4)
    m=m.drop(columns=['Society_N','Society_S'])
    m.to_csv(f'{HERE}/{pair}_system_aligned.csv',index=False)
    nd=nn.merge(sn,on=['Year','Node'],suffixes=('_N','_S'),how='outer').sort_values(['Year','Node'])
    nd['Node']=pd.Categorical(nd.Node,NODES,ordered=True); nd=nd.sort_values(['Year','Node'])
    nd.insert(1,'Period',nd.Year.map(pf))
    for c in ['Coherence','Capacity','Stress','Abstraction','NodeValue','BondStrength_v12']:
        nd[f'{c}_gap']=(nd[f'{c}_N']-nd[f'{c}_S']).round(4)
    nd=nd.drop(columns=['Society_N','Society_S'])
    nd.to_csv(f'{HERE}/{pair}_nodes_aligned.csv',index=False)
    sh=m.dropna(subset=['V_mean_N','V_mean_S'])
    print('\n=====',pair,'shared',sh.Year.min(),sh.Year.max())
    print(m.groupby('Period',sort=False)[['V_mean_N','V_mean_S','Vmean_gap_N_minus_S','B_mean_N','B_mean_S','lam2_N','lam2_S','sigma_V_N','sigma_V_S']].mean().round(2))
    print(sh[['Year','V_mean_N','V_mean_S','Vmean_gap_N_minus_S','B_mean_N','B_mean_S','Vmean_pass_min_N','Vmean_pass_max_N','Vmean_pass_min_S','Vmean_pass_max_S','Attractor_N','Attractor_S']].to_string(index=False))
    shn=nd.dropna(subset=['NodeValue_N','NodeValue_S'])
    print('node V gap by period'); print(shn.pivot_table(index='Period',columns='Node',values='NodeValue_gap',sort=False,observed=False).round(1))
    print('node dims gap by period, all shared'); print(shn.groupby('Node',observed=False)[['Coherence_gap','Capacity_gap','Stress_gap','Abstraction_gap','NodeValue_gap']].mean().round(2))
    print('dims gap by period'); print(shn.groupby('Period',sort=False)[['Coherence_gap','Capacity_gap','Stress_gap','Abstraction_gap']].mean().round(2))
    print('corr V_mean N vs S over shared',round(sh.V_mean_N.corr(sh.V_mean_S),2),'; first diff corr',round(sh.V_mean_N.diff().corr(sh.V_mean_S.diff()),2))
    print('top gap years:'); print(sh.reindex(sh.Vmean_gap_N_minus_S.abs().sort_values(ascending=False).index)[['Year','Vmean_gap_N_minus_S']].head(8).to_string(index=False))
    print('mean node V_range N',sh.mean_node_V_range_N.mean().round(2),'S',sh.mean_node_V_range_S.mean().round(2))
