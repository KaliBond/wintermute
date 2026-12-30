"""Figures + comparison table for Reflexive Displacement v2.  python -I rd_v2_figures.py <out_dir>"""
import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
O = sys.argv[1]
res = pd.read_csv(f'{O}/cross_society_results.csv'); ser = pd.read_csv(f'{O}/all_series_metrics.csv')
mc = pd.read_csv(f'{O}/envelope_montecarlo.csv'); grid = pd.read_csv(f'{O}/robustness_grid.csv')
win = pd.read_csv(f'{O}/usa_window_robustness.csv'); cr = pd.read_csv(f'{O}/usa_cross_resolution.csv')
qfix = pd.read_csv(f'{O}/USA_quarterly_reflexive_summary_CORRECTED.csv')
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})

# ---------- comparison table
def verdict(r):
    if r.n_deficit==0: return 'untestable (no deficit periods)'
    up = r.d_HLA>0
    sig = r.q_BH_d_HLA<0.05
    if up and sig: return 'displacement pattern (Lore/Helm abstraction UP in deficit), FDR-significant'
    if up: return 'displacement-signed but not FDR-significant'
    if sig: return 'OPPOSITE: abstraction DOWN in deficit, FDR-significant'
    return 'opposite-signed, not significant'
tab = res[['dataset','tier','resolution','start','end','n','n_deficit','d_HA_BSc','p_d_HA_BSc','q_BH_d_HA_BSc','r_HA_BSc',
           'rpart_HA_qc','p_rpart_HA_qc','q_BH_rpart_HA_qc','d_HLA','g_HLA','p_d_HLA','q_BH_d_HLA','rpart_HLA','p_rpart_HLA','q_BH_rpart_HLA']].copy()
ss = mc[mc.perturbation.str.startswith('single')].set_index('dataset')
tab['HLA_sign_retained_single_scorer'] = tab.dataset.map(ss['d_HLA_sign_retained'])
tab['verdict_HLA'] = res.apply(verdict, axis=1)
tab.round(4).to_csv(f'{O}/comparison_table.csv', index=False)

# ---------- F1 USA original: reproduction + quarterly formula bug
a = ser[ser.dataset=='USA (orig annual 1995-2025)']; yrs = a.period.astype(int).values
fig, ax = plt.subplots(2,2, figsize=(11,6.5))
def shade(axx, x, h):
    for xi, hi in zip(x, h):
        if hi<=0: axx.axvspan(xi-0.5, xi+0.5, color='#d9534f', alpha=0.12, lw=0)
ax[0,0].plot(yrs, a.headroom, 'k-o', ms=3); ax[0,0].axhline(0, color='grey', lw=.6); shade(ax[0,0], yrs, a.headroom)
ax[0,0].set_title('A. Metabolic headroom, mean(K−S) of Craft/Hands/Flow\n(original annual series; red = headroom ≤ 0)')
ax2 = ax[0,1]; ax2.plot(yrs, a.HA_BS, 'b-o', ms=3, label='HA bond, v1.2 (as published)'); shade(ax2, yrs, a.headroom)
ax2b = ax2.twinx(); ax2b.plot(yrs, a.HLA, 'g-s', ms=3, label='Helm/Lore Abstraction'); ax2.set_title('B. Helm–Archive bond (blue) and Helm/Lore A (green)')
ax2.set_ylabel('HA bond (v1.2)', color='b'); ax2b.set_ylabel('A', color='g')
q = qfix; x = np.arange(len(q))
ax[1,0].plot(x, q.Helm_Archive_BS, 'r-', label='reported (legacy unbounded formula)')
ax[1,0].set_ylabel('reported', color='r'); axq = ax[1,0].twinx(); axq.plot(x, q.Helm_Archive_BS_v12, 'b-', label='recomputed v1.2'); axq.set_ylabel('v1.2 (0–1)', color='b')
ax[1,0].set_xticks(x[::4]); ax[1,0].set_xticklabels(q.Quarter[::4], rotation=60, fontsize=7)
ax[1,0].set_title('C. Quarterly Helm_Archive_BS: reported column uses a different\nbond formula (~66× scale) from the annual file')
c = cr.dropna(subset=['orig_headroom'])
ax[1,1].plot(cr.year, cr.q_HLA, 'g-o', ms=3, label='quarterly (annualised)'); ax[1,1].plot(c.year, c.orig_HLA, 'g--s', ms=3, label='original annual')
ax[1,1].plot(cr.year, cr.m5n_HLA, 'g:^', ms=3, label='corpus USA m5n annual'); ax[1,1].legend(fontsize=7)
ax[1,1].set_title('D. Helm/Lore Abstraction in three USA scoring runs\n(levels and crisis responses disagree)')
fig.tight_layout(); fig.savefig(f'{O}/F1_usa_reproduction_and_formula_issue.png', dpi=160); plt.close()

# ---------- F2 mechanical coupling
dsets = [d for d in res.dataset if d!='Britain 1870-1914']
fig, ax = plt.subplots(1,2, figsize=(11,4.6))
cmap = plt.get_cmap('tab20')
for i,d in enumerate(res.dataset):
    s = ser[ser.dataset==d]; z = lambda v:(v-v.mean())/v.std()
    ax[0].scatter(z(s.headroom), z(s.HA_BSc), s=6, color=cmap(i%20), alpha=.5, label=d)
ax[0].set_xlabel('headroom (z)'); ax[0].set_ylabel('Helm–Archive bond, corpus formula (z)')
ax[0].set_title('A. HA bond tracks headroom in every society\n(r = 0.64–0.98): both contain Stress by construction')
ax[0].legend(fontsize=5, ncol=2, loc='lower right')
y = np.arange(len(res))
def fisher_ci(r, n):
    zc = np.arctanh(np.clip(r,-.999,.999)); se = 1/np.sqrt(max(n-3,1)); return np.tanh(zc-1.96*se), np.tanh(zc+1.96*se)
for i,(k,col) in enumerate([('rpart_HA_qc','tab:blue'),('rpart_HLA','tab:green')]):
    nk = 'neff_'+k.replace('rpart_','')
    for j,r in res.iterrows():
        lo,hi = fisher_ci(r[k], r[nk]); yy = j + (i-0.5)*0.3
        ax[1].plot([lo,hi],[yy,yy], color=col, lw=1); ax[1].plot(r[k], yy, 'o', color=col, ms=4, label=(k if j==0 else None))
ax[1].axvline(0,color='grey',lw=.6); ax[1].set_yticks(y); ax[1].set_yticklabels(res.dataset, fontsize=7); ax[1].invert_yaxis()
ax[1].set_xlabel('partial r with headroom | mean Stress  (95% CI, AR(1)-adjusted n)')
ax[1].set_title('B. Stress-free components: signs split by society')
ax[1].legend(['stress-free HA quality','Helm/Lore Abstraction'], fontsize=7, loc='lower left')
fig.tight_layout(); fig.savefig(f'{O}/F2_mechanical_coupling_and_partials.png', dpi=160); plt.close()

# ---------- F3 forest: Helm/Lore Abstraction in deficit
fig, ax = plt.subplots(figsize=(7.5,5.5))
for j,r in res.iterrows():
    if r.n_deficit==0: ax.text(0, j, '  no deficit periods', va='center', fontsize=7, color='grey'); continue
    se = np.sqrt(1/max(r.n_deficit,1)+1/max(r.n-r.n_deficit,1))*1.0
    col = '#c0392b' if r.d_HLA>0 else '#2c7fb8'
    ax.plot([r.g_HLA-1.96*se, r.g_HLA+1.96*se],[j,j], color=col); ax.plot(r.g_HLA, j, 's', color=col, ms=6 if r.q_BH_d_HLA<0.05 else 4,
            mfc=col if r.q_BH_d_HLA<0.05 else 'white')
ax.axvline(0,color='grey',lw=.6); ax.set_yticks(range(len(res))); ax.set_yticklabels(res.dataset, fontsize=7); ax.invert_yaxis()
ax.set_xlabel("Hedges' g: Helm/Lore Abstraction, deficit minus non-deficit periods\n(red = displacement-signed; filled = BH-FDR q<0.05; naive iid CI)")
ax.set_title('F3. Does abstraction rise when metabolic headroom ≤ 0?')
fig.tight_layout(); fig.savefig(f'{O}/F3_forest_HLA_deficit.png', dpi=160); plt.close()

# ---------- F4 USA robustness
u = grid[grid.dataset=='USA (orig annual 1995-2025)'].copy(); u['threshold']=u.threshold.astype(str)
fig, ax = plt.subplots(1,2, figsize=(11,3.8), gridspec_kw={'width_ratios':[1.2,1]})
pv = u.pivot(index='prod_nodes', columns='threshold', values='p_d_HLA'); dv = u.pivot(index='prod_nodes', columns='threshold', values='d_HLA')
im = ax[0].imshow(pv.values, cmap='RdYlGn_r', vmin=0, vmax=0.2, aspect='auto')
for (i,j),v in np.ndenumerate(pv.values): ax[0].text(j,i,f'{dv.values[i,j]:+.2f}\np={v:.3f}', ha='center', va='center', fontsize=6.5)
ax[0].set_xticks(range(pv.shape[1])); ax[0].set_xticklabels(pv.columns); ax[0].set_yticks(range(pv.shape[0])); ax[0].set_yticklabels(pv.index, fontsize=7)
ax[0].set_xlabel('deficit threshold on headroom'); ax[0].set_title('A. Original USA annual: d(Helm/Lore A), AR(1)-surrogate p')
plt.colorbar(im, ax=ax[0], fraction=.03)
ax[1].barh(win.window, win.d_HLA, color=['#c0392b' if p<0.05 else '#f5b7b1' for p in win.p_d_HLA]); ax[1].invert_yaxis()
for i,(d,p) in enumerate(zip(win.d_HLA, win.p_d_HLA)): ax[1].text(d, i, f' p={p:.3f}', va='center', fontsize=7)
ax[1].set_title('B. Window / leave-one-episode-out (dark = p<0.05)'); ax[1].set_xlabel('d(Helm/Lore A)')
fig.tight_layout(); fig.savefig(f'{O}/F4_usa_robustness.png', dpi=160); plt.close()

# ---------- F5 envelope MC sign retention
m = mc.copy(); fig, ax = plt.subplots(figsize=(8,5))
for k,(lab,off) in {'single-scorer (sd)':('single-scorer SD',0.2),'ensemble-SE (sd/sqrt5)':('ensemble SE',-0.2)}.items():
    s = m[m.perturbation==k].set_index('dataset').reindex(res.dataset)
    ax.barh(np.arange(len(s))+off, s.d_HLA_sign_retained, height=0.38, label=lab)
ax.axvline(0.95, color='k', ls='--', lw=.6); ax.set_yticks(range(len(res))); ax.set_yticklabels(res.dataset, fontsize=7); ax.invert_yaxis()
ax.set_xlabel('share of envelope Monte-Carlo draws keeping the observed sign of d(Helm/Lore A)'); ax.legend(fontsize=7)
ax.set_title('F5. Sensitivity to scorer variance (ENV envelopes)')
fig.tight_layout(); fig.savefig(f'{O}/F5_envelope_sign_retention.png', dpi=160); plt.close()

# ---------- F6 small multiples
show = ['USA (orig annual 1995-2025)','USA m5n 2000-2026','China m5n 2000-2026','Soviet Union 1945-1991','Russia 1991-2008','Russia m5n 2000-2026',
        'Japan m5n 1850-2026','UK m5n 2000-2026','Portugal m5n 1900-2026','Nigeria 1960-2026','Sri Lanka m5n 1900-2026','India CAMS5 1875-2026 (5-yr)']
fig, axs = plt.subplots(4,3, figsize=(12,10)); axs = axs.ravel()
for axx, d in zip(axs, show):
    s = ser[ser.dataset==d]; x = s.period.astype(int).values
    for xi,h in zip(x, s.headroom):
        if h<=0: axx.axvspan(xi-0.5, xi+0.5, color='#d9534f', alpha=.15, lw=0)
    axx.plot(x, s.headroom, 'k-', lw=.8); axx.set_ylabel('headroom', fontsize=7)
    a2 = axx.twinx(); a2.plot(x, s.HLA, 'g-', lw=.9); a2.tick_params(labelsize=6)
    axx.set_title(d, fontsize=8); axx.tick_params(labelsize=6)
fig.suptitle('F6. Headroom (black, red = ≤0) and Helm/Lore Abstraction (green) across societies', fontsize=10)
fig.tight_layout(); fig.savefig(f'{O}/F6_small_multiples.png', dpi=140); plt.close()
print(tab[['dataset','n_deficit','d_HLA','q_BH_d_HLA','verdict_HLA']].to_string())
