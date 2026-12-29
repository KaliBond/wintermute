import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import os
O=os.path.dirname(os.path.abspath(__file__))
NODES=['Helm','Shield','Lore','Stewards','Craft','Hands','Archive','Flow']
NC,SC='#257de0','#f47230'; TP,TS='#191919','#666666'
cmap=LinearSegmentedColormap.from_list('d',[SC,'#efefef',NC])
plt.rcParams.update({'font.size':10,'axes.edgecolor':'#bbbbbb','axes.labelcolor':TS,'xtick.color':TS,'ytick.color':TS,'axes.spines.top':False,'axes.spines.right':False})
CFG={'vietnam':dict(N='North Vietnam',S='South Vietnam',x=(1945,1975),
        wars=[(1946,1954,'War with France'),(1960,1964.99,'Insurgency'),(1965,1972.99,'US combat war'),(1973,1975,'After Paris')],
        note='North Vietnam = DRV only (NLF and PRG excluded). South Vietnam = whole southern zone, with the NLF and PRG scored as a rival layer inside it.\nThat difference in society definition lowers the South\'s Coherence and raises its Stress by design. North Vietnam evidence was thin. 1975 South = post-April administration.'),
     'korea':dict(N='North Korea',S='South Korea',x=(1945,2026),
        wars=[(1950,1953,'Korean War')],
        note='Both series 1945-2026; 1945-47 are the Soviet and US occupation zones. North Korea evidence is thin for the 1960s to 1990s, and passes carried many\nyears forward. 2026 is provisional for both. Pass agreement reflects a shared source base, not independent confirmation.')}
for pair,c in CFG.items():
    s=pd.read_csv(f'{O}/{pair}_system_aligned.csv'); n=pd.read_csv(f'{O}/{pair}_nodes_aligned.csv')
    fig,ax=plt.subplots(3,1,figsize=(13,11),gridspec_kw=dict(height_ratios=[3,2,2.4]),sharex=True)
    for a in ax[:2]:
        for (x0,x1,lab) in c['wars']: a.axvspan(x0-0.5,x1+0.5,color='#e9e9e9',zorder=0,lw=0)
        a.grid(axis='y',color='#eeeeee',lw=0.8); a.set_axisbelow(True)
    for (x0,x1,lab) in c['wars']: ax[0].text((x0+x1)/2,1.0,lab,transform=ax[0].get_xaxis_transform(),ha='center',va='bottom',fontsize=9,color=TS)
    for side,col,name in [('N',NC,c['N']),('S',SC,c['S'])]:
        d=s.dropna(subset=[f'V_mean_{side}'])
        ax[0].fill_between(d.Year,d[f'Vmean_pass_min_{side}'],d[f'Vmean_pass_max_{side}'],color=col,alpha=0.18,lw=0)
        ax[0].plot(d.Year,d[f'V_mean_{side}'],color=col,lw=2,label=name)
        ax[0].text(d.Year.iloc[-1]+0.4,d[f'V_mean_{side}'].iloc[-1],name,color=TP,va='center',fontsize=9)
        ax[1].plot(d.Year,d[f'B_mean_{side}'],color=col,lw=2,label=name)
    ax[0].axhline(0,color='#999999',lw=0.8)
    ax[0].set_ylabel('System mean Node Value\n(line: ensemble; band: range of the 5 passes)')
    ax[0].legend(frameon=False,loc='lower left',ncol=2)
    ax[0].set_title(f"{c['N']} and {c['South'] if 'South' in c else c['S']}: CAMS comparison over the division",loc='left',color=TP,fontsize=13,pad=22)
    ax[1].set_ylabel('System bond B_mean\n(JUNO v1.2, recomputed)')
    sh=n.dropna(subset=['NodeValue_N','NodeValue_S'])
    pv=sh.pivot(index='Node',columns='Year',values='NodeValue_gap').reindex(NODES)
    lim=np.nanmax(np.abs(pv.values))
    im=ax[2].imshow(pv.values,aspect='auto',cmap=cmap,norm=TwoSlopeNorm(0,-lim,lim),extent=(pv.columns.min()-0.5,pv.columns.max()+0.5,len(NODES)-0.5,-0.5),interpolation='nearest')
    ax[2].set_yticks(range(8)); ax[2].set_yticklabels(NODES)
    ax[2].set_ylabel('Node Value gap\n(North minus South)')
    for (x0,x1,lab) in c['wars']:
        for xx in (x0-0.5,x1+0.5):
            if pv.columns.min()-0.5<=xx<=pv.columns.max()+0.5: ax[2].axvline(xx,color='#555555',lw=0.8,ls=':')
    cb=fig.colorbar(im,ax=ax[2],orientation='horizontal',fraction=0.06,pad=0.18,aspect=50)
    cb.set_label('blue: North higher    grey: level    orange: South higher',color=TS)
    ax[2].set_xlim(c['x'][0]-0.5,c['x'][1]+(4 if pair=='korea' else 2.5))
    ax[2].set_xlabel('Year (condition at 31 December)')
    fig.text(0.01,0.005,c['note'],fontsize=8,color=TS,va='bottom')
    fig.tight_layout(rect=(0,0.05,1,1))
    fig.savefig(f'{O}/{pair}_north_south_comparison.png',dpi=150); plt.close(fig)
print('ok')
