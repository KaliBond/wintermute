#!/usr/bin/env python3
"""Two audit figures. Usage: python3 -I make_figures.py <work_dir> <repo_root> <out_dir>"""
import sys, os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

work, root, out = sys.argv[1:4]
sys.path.insert(0, work)
from audit_synthetic import run
from audit_realdata import load_corpus
import pandas as pd

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "lines.linewidth": 2,
    "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight", "figure.facecolor": "white"})

# ------------------------------------------------------------------ Figure A
P42, _, _ = run(np.random.default_rng(42), "mean")
S42, _, _ = run(np.random.default_rng(42), "softmin_margin")
S7, _, _ = run(np.random.default_rng(7), "softmin_margin")
ship = dict(system=3, subnode=None, onset=0, mag=1.0)
dg = run(np.random.default_rng(11), "softmin_margin", shock=ship)[0][:, 2] - run(np.random.default_rng(11), "mean", shock=ship)[0][:, 2]
d0 = run(np.random.default_rng(11), "softmin_margin")[0][:, 2] - run(np.random.default_rng(11), "mean")[0][:, 2]
eff = {"mean": [], "softmin_margin": []}
sh = dict(system=2, subnode=3, onset=40, mag=0.10)
for seed in range(100, 140):
    for rt in eff:
        eff[rt].append(run(np.random.default_rng(seed), rt, shock=sh)[0][:, 2] - run(np.random.default_rng(seed), rt)[0][:, 2])
eff = {k: np.array(v) for k, v in eff.items()}

t = np.arange(120)
fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.3))
a = ax[0]
a.plot(t, P42[:, 2], color=BLUE, label="mean map, seed 42")
a.plot(t, S42[:, 2], color=ORANGE, label="soft-min map, seed 42 (same system)")
a.plot(t, S7[:, 2], color=INK2, lw=1.2, ls="--", label="soft-min map, seed 7 (what Fig. 5a plots)")
a.axhline(0, color="#999999", lw=0.8)
a.set_title("(a) Map comparison needs the same system")
a.set_xlabel("time step"); a.set_ylabel("parent σ, node index 2")
a.legend(loc="lower left", fontsize=7.5)
a.text(0.98, 0.97, "same system: r = 0.987\nshipped comparison: r = 0.261", transform=a.transAxes,
       ha="right", va="top", fontsize=7.5, color=INK)

b = ax[1]
b.plot(t, dg, color=ORANGE, label="with the shipped stress")
b.plot(t, d0, color=INK, lw=1.2, ls=(0, (3, 3)), label="with no stress at all")
b.axvline(40, color="#999999", lw=0.8, ls=":")
b.set_title("(b) Shipped gating demo: lines coincide")
b.set_xlabel("time step"); b.set_ylabel("soft-min σ − mean σ, node index 2")
b.legend(loc="lower left", fontsize=7.5)
b.text(0.97, 0.40, "post-t=40 mean: −11.78 in both\n(stress hit system 3, from t=0;\nnode 2 is never stressed)", transform=b.transAxes, ha="right", va="top", fontsize=7.5)

c = ax[2]
for rt, col, lab in (("mean", BLUE, "mean map"), ("softmin_margin", ORANGE, "soft-min map")):
    m, s = eff[rt].mean(0), eff[rt].std(0)
    c.fill_between(t, m - s, m + s, color=col, alpha=0.15, lw=0)
    c.plot(t, m, color=col, label=lab)
c.axvline(40, color="#999999", lw=0.8, ls=":")
c.set_title("(c) Corrected test: one sub-node stressed from t=40")
c.set_xlabel("time step"); c.set_ylabel("σ(stressed) − σ(unstressed twin)")
c.legend(loc="lower left", fontsize=7.5)
c.text(0.03, 0.62, "40 seeds\nband = ±1 SD\nsoft-min ≈ 1.3–1.6×\nthe mean-map\nresponse", transform=c.transAxes,
       ha="left", va="top", fontsize=7.5)
fig.tight_layout()
fig.savefig(os.path.join(out, "figA_synthetic_audit.png"))
plt.close(fig)

# ------------------------------------------------------------------ Figure B
R = json.load(open(os.path.join(work, "audit_realdata_results.json")))
df = load_corpus(root)
agg = pd.read_csv(os.path.join(work, "alignment_by_society_year.csv"))
order = ["Hands", "Shield", "Stewards", "Flow", "Craft", "Archive", "Lore", "Helm"]
fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.4), gridspec_kw={"width_ratios": [1.15, 0.8, 1.3]})
a = ax[0]
y = np.arange(len(order)); h = 0.38
vV = [R["R9"]["V"].get(n, 0) * 100 for n in order]
vS = [R["R9"]["sigma"].get(n, 0) * 100 for n in order]
a.barh(y + h / 2 + 0.01, vV, height=h, color=BLUE, label="lowest V (node value)")
a.barh(y - h / 2 - 0.01, vS, height=h, color=ORANGE, label="lowest σ (activation)")
a.set_yticks(y, order); a.invert_yaxis(); a.grid(axis="y", visible=False)
a.set_xlabel("% of society-years named weakest node")
a.set_title("(a) σ moves the alarm up the hierarchy")
a.legend(loc="lower right", fontsize=7.5)

b = ax[1]
lab = ["V", "K − S", "σ"]
vals = [R["R5"]["kendall_tau_rank_stability_V"], R["R5"]["kendall_tau_rank_stability_margin"],
        R["R5"]["kendall_tau_rank_stability_sigma"]]
b.bar(range(3), vals, color=[BLUE, AQUA, ORANGE], width=0.6)
for i, v in enumerate(vals):
    b.text(i, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
b.set_xticks(range(3), lab); b.set_ylim(0, 0.9); b.grid(axis="x", visible=False)
b.set_ylabel("Kendall τ, year t vs t+1")
b.set_title("(b) Node ranking: σ is least stable")

c = ax[2]
pv = agg.pivot(index="Year", columns="Society", values="align_corr_AC_M")
yrs = pv.index[(pv.index >= 1875)]
q25, q50, q75 = (pv.loc[yrs].quantile(q, axis=1) for q in (0.25, 0.5, 0.75))
c.fill_between(yrs, q25, q75, color="#bbbbbb", alpha=0.45, lw=0, label="corpus middle 50%")
c.plot(yrs, q50, color=INK2, lw=1.2, label="corpus median")
u = agg[agg.Society == "Ukraine"].set_index("Year").align_corr_AC_M
c.plot(u.index, u.values, color=ORANGE, label="Ukraine")
c.axhline(0, color="#999999", lw=0.8)
c.set_ylim(-1, 1); c.set_xlabel("year"); c.set_ylabel("corr across nodes of A·C with K − S")
c.set_title("(c) Cognition–margin alignment (new, cross-node)")
c.legend(loc="lower left", fontsize=7.5)
fig.tight_layout()
fig.savefig(os.path.join(out, "figB_real_corpus.png"))
plt.close(fig)
print("ok")
