"""Figures for the report. Run differences.py first, then from the repo root:
    python reports/seven-countries-scoring-differences-2026-12/plots.py"""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RUN = os.path.join(HERE, '..', '..', 'camnations-family', 'camnationsm5n_opus56_2026-12-27',
                   'seven_countries_1800_2026_revised_setup')
BLUE, ORANGE, AQUA, YELLOW = '#257de0', '#f47230', '#00b894', '#f2a600'
INK, SOFT, GRID = '#191919', '#666666', '#e4e4e4'
plt.rcParams.update({'font.size': 11, 'axes.edgecolor': GRID, 'axes.labelcolor': SOFT, 'text.color': INK,
                     'xtick.color': SOFT, 'ytick.color': SOFT, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': .7,
                     'axes.axisbelow': True, 'axes.titlelocation': 'left', 'axes.titlesize': 12})
os.makedirs(f'{HERE}/figures', exist_ok=True)


def save(fig, name):
    fig.savefig(f'{HERE}/figures/{name}.png', dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)


yearly = pd.read_csv(f'{HERE}/data/yearly_node_value.csv', index_col=0)

# 1. The seven countries
levels = pd.read_csv(f'{RUN}/derived/year_metrics.csv')
order = ['Denmark', 'Netherlands', 'Ireland', 'Spain', 'Latvia', 'Portugal', 'Lithuania']
fig, axes = plt.subplots(4, 2, figsize=(11, 11), sharex=True, sharey=True)
for ax, country in zip(axes.flat, order):
    y = levels[levels.Society == country].set_index('Year').V_mean.reindex(range(1800, 2027))
    ax.plot(y, color=BLUE, lw=1.8)
    ax.axhline(0, color=SOFT, lw=.8)
    low = y.idxmin()
    ax.plot(low, y[low], 'o', color=BLUE, ms=8, mec='white', mew=2)
    ax.annotate(f'{low}: {y[low]:.1f}'.replace('-', '−'), (low, y[low]), xytext=(9, -3), textcoords='offset points',
                color=INK, fontsize=10)
    ax.set_title(country)
    ax.set_ylim(-4, 17)
axes.flat[-1].axis('off')
axes.flat[-3].tick_params(labelbottom=True)
fig.supylabel('Average Node Value', color=SOFT, fontsize=11)
fig.tight_layout()
save(fig, 'seven')

# 2. Denmark, four runs
runs = [('Denmark, Opus 5.6, revised setup, from 1800', 'C: Opus 5.6, revised setup, from 1800', ORANGE, 2.2),
        ('Denmark, Opus 5.6, December setup, from 1880', 'B: Opus 5.6, December setup, from 1880', BLUE, 1.8),
        ('Denmark, Opus 5.6, December setup, from 1800', 'T: Opus 5.6, December setup, from 1800', AQUA, 1.8),
        ('Denmark, Opus 5.5, December setup, from 1880', 'A: Opus 5.5, December setup, from 1880', YELLOW, 1.8)]
fig, ax = plt.subplots(figsize=(11, 5))
for col, label, colour, width in runs:
    ax.plot(yearly[col].loc[1880:], color=colour, lw=width, label=label)
ax.set_ylabel('Average Node Value')
ax.set_xlim(1880, 2027)
ax.legend(frameon=False, loc='lower right', fontsize=10)
save(fig, 'denmark')

# 3. Gaps with two standard errors
gaps = pd.read_csv(f'{HERE}/data/gaps.csv').set_index('what differs').drop(index='Denmark: all changes')
cols = ['Coherence', 'Capacity', 'Stress', 'Abstraction', 'Node Value']
fig, axes = plt.subplots(1, 5, figsize=(12, 3.4), sharey=True, sharex=True)
rows = range(len(gaps))[::-1]
for ax, c in zip(axes, cols):
    ax.axvline(0, color=SOFT, lw=1)
    ax.errorbar(gaps[c], list(rows), xerr=2 * gaps[c + ' SE'], fmt='o', color=BLUE, ms=8, lw=2)
    ax.set_title(c)
    ax.grid(axis='y', visible=False)
    ax.set_yticks(list(rows), gaps.index, color=INK)
    ax.set_ylim(-.6, len(gaps) - .4)
fig.supxlabel('Points of difference; bars are two standard errors either side', color=SOFT, fontsize=11)
fig.tight_layout()
save(fig, 'gaps')

# 4. China, two models
fig, ax = plt.subplots(figsize=(11, 4.4))
for col, label, colour in [('China, Opus 5.6, December setup', 'Opus 5.6', BLUE),
                           ('China, Opus 5.5, December setup', 'Opus 5.5', ORANGE)]:
    ax.plot(yearly[col], color=colour, lw=1.8, label=label)
ax.axhline(0, color=SOFT, lw=.8)
ax.set_ylabel('Average Node Value')
ax.set_xlim(1800, 2027)
ax.legend(frameon=False, loc='upper left')
save(fig, 'china')
