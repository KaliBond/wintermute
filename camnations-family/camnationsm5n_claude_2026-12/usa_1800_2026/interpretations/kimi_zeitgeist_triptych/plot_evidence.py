#!/usr/bin/env python3
"""Reproduce the two USA CAMS evidence figures from the repository CSVs.

Canonical operators used:
  V_i = C + K - S + 0.5*A
  q_i = (0.6*C + 0.4*A) / 10
  B_ij = sqrt(q_i*q_j) * 2**(-(S_i+S_j)/10), i != j; B_ii = 1
  B_eff = mean of the off-diagonal upper triangle of B

Run from any directory. PNG and SVG outputs are written beside this script under
assets/. Block 2 may contain README comments after its 1,816 data rows.
"""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.gridspec import GridSpec

BASE = Path(__file__).resolve().parents[2]
BLOCK1 = BASE / "aggregated" / "usa_1800_2026_block1_ensemble.csv"
BLOCK2 = BASE / "aggregated" / "usa_1800_2026_block2_envelope.csv"
OUT = Path(__file__).resolve().parent / "assets"
OUT.mkdir(parents=True, exist_ok=True)
NODES = ["Archive", "Craft", "Flow", "Hands", "Helm", "Lore", "Shield", "Stewards"]


def node_value(C, K, S, A):
    """Return canonical V_i = C + K - S + 0.5*A."""
    return C + K - S + 0.5 * A


def bond_effective(C, K, S, A):
    """Return canonical mean off-diagonal bond strength for one society-year."""
    C, K, S, A = map(lambda x: np.asarray(x, dtype=float), (C, K, S, A))
    q = (0.6 * C + 0.4 * A) / 10.0
    n = len(q)
    B = np.eye(n)
    for i in range(n):
        for j in range(i + 1, n):
            B[i, j] = B[j, i] = np.sqrt(q[i] * q[j]) * 2.0 ** (-(S[i] + S[j]) / 10.0)
    return float(B[np.triu_indices(n, k=1)].mean())


def load_block1(path):
    raw = pd.read_csv(path, low_memory=False)
    out = pd.DataFrame({
        "society": raw["Society"], "year": raw["Year"].astype(int), "node": raw["Node"],
        "C": raw["Coherence"].astype(float), "K": raw["Capacity"].astype(float),
        "S": raw["Stress"].astype(float), "A": raw["Abstraction"].astype(float),
        "Node Value": raw["Node Value"].astype(float),
    })
    return out.sort_values(["society", "year", "node"]).reset_index(drop=True)


def load_block2(path):
    raw = pd.read_csv(path, low_memory=False)
    valid = raw["Society"].eq("USA") & pd.to_numeric(raw["Year"], errors="coerce").notna()
    raw = raw[valid].copy()
    raw["Year"] = raw["Year"].astype(int)
    numeric = ["C_sd", "K_sd", "S_sd", "A_sd", "V_range", "V_min", "V_max",
               "n_eff", "NA_rate", "bond_n"]
    for col in numeric:
        raw[col] = pd.to_numeric(raw[col], errors="raise")
    return raw.sort_values(["Society", "Year", "Node"]).reset_index(drop=True)


def system_metrics(df):
    records = []
    for (society, year), group in df.groupby(["society", "year"]):
        g = group.set_index("node")
        if not all(node in g.index for node in NODES):
            continue
        C = np.array([g.loc[n, "C"] for n in NODES])
        K = np.array([g.loc[n, "K"] for n in NODES])
        S = np.array([g.loc[n, "S"] for n in NODES])
        A = np.array([g.loc[n, "A"] for n in NODES])
        V = node_value(C, K, S, A)
        records.append({"society": society, "year": year, "V_mean": V.mean(),
                        "V_min": V.min(), "B_eff": bond_effective(C, K, S, A)})
    metrics = pd.DataFrame(records).sort_values(["society", "year"]).reset_index(drop=True)
    metrics["dV_mean"] = metrics.groupby("society")["V_mean"].diff()
    return metrics


def save_both(fig, stem):
    fig.savefig(OUT / f"{stem}.png", dpi=220)
    fig.savefig(OUT / f"{stem}.svg")
    plt.close(fig)


d = load_block1(BLOCK1)
d["V"] = node_value(d["C"], d["K"], d["S"], d["A"])
m = system_metrics(d)
e = load_block2(BLOCK2)

# Data and canonical-verification gates.
assert len(d) == len(e) == 1816
assert d["year"].nunique() == 227
assert not d.duplicated(["society", "year", "node"]).any()
assert not e.duplicated(["Society", "Year", "Node"]).any()
assert np.allclose(e["V_range"], e["V_max"] - e["V_min"])
assert ((d["V"] - d["Node Value"]).abs() <= 0.0500001).all()
for input_path in (BLOCK1, BLOCK2):
    print(f"{input_path.name} sha256={hashlib.sha256(input_path.read_bytes()).hexdigest()}")

node_order = ["Helm", "Shield", "Lore", "Stewards", "Craft", "Hands", "Archive", "Flow"]
colours = {
    "Helm": "#B4434D", "Shield": "#476C8A", "Lore": "#B2689B",
    "Stewards": "#5C895D", "Craft": "#D29A32", "Hands": "#8B5E3C",
    "Archive": "#6D5B8E", "Flow": "#31869B",
}
transition_colours = ["#DCE8EC", "#F1E2C7", "#E6DDE8"]
plt.rcParams["svg.fonttype"] = "none"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 14,
    "axes.titleweight": "bold", "axes.labelsize": 10, "axes.edgecolor": "#6B6B6B",
    "axes.linewidth": 0.7, "xtick.color": "#333333", "ytick.color": "#333333",
    "grid.color": "#D9D9D9", "grid.linewidth": 0.6, "grid.alpha": 0.65,
    "legend.frameon": False, "figure.facecolor": "white", "axes.facecolor": "white",
    "savefig.facecolor": "white",
})

# Figure 1: node trajectories behind the three artistic movements.
fig, axes = plt.subplots(1, 3, figsize=(19, 8.6), sharey=True)
panels = [
    (1810, 1820, [1814, 1815], "I  The Broken Passage", "1814–1815: rupture and reconstitution"),
    (1929, 1945, [1932, 1945], "II  The Furnace and the Watch", "1932–1945: damage becoming mobilisation"),
    (2015, 2026, [2020, 2025, 2026], "III  The Unfinished Settlement", "2019–2026: shock and mixed settlement"),
]
for idx, (ax, (start, end, keys, title, subtitle)) in enumerate(zip(axes, panels)):
    ax.set_facecolor(transition_colours[idx])
    sub = d[(d["year"] >= start) & (d["year"] <= end)]
    sm = m[(m["year"] >= start) & (m["year"] <= end)]
    for node in node_order:
        g = sub[sub["node"] == node].sort_values("year")
        ax.plot(g["year"], g["V"], color=colours[node], lw=1.65, alpha=0.92,
                marker="o", ms=2.8 if end - start <= 11 else 2.2, label=node)
    line = ax.plot(sm["year"], sm["V_mean"], color="#151515", lw=3.0,
                   label="System mean", zorder=10)[0]
    line.set_path_effects([pe.Stroke(linewidth=4.8, foreground="white", alpha=0.8), pe.Normal()])
    for year in keys:
        ax.axvline(year, color="#4D4D4D", lw=0.9, ls=(0, (3, 3)), alpha=0.72)
    ax.set_title(title, loc="left", pad=18)
    ax.text(0, 1.015, subtitle, transform=ax.transAxes, ha="left", va="bottom",
            fontsize=10.5, color="#444444")
    ax.set(xlim=(start, end), ylim=(-2.0, 18.2), xlabel="Year")
    ax.grid(True, axis="y")
    ax.grid(False, axis="x")
    ax.set_axisbelow(True)
axes[0].set_ylabel("Canonical node value, $V_i$")
axes[0].set_xticks([1810, 1812, 1814, 1815, 1816, 1818, 1820])
axes[1].set_xticks([1929, 1932, 1935, 1939, 1942, 1945])
axes[2].set_xticks([2015, 2017, 2019, 2020, 2022, 2024, 2025, 2026])
axes[2].tick_params(axis="x", labelrotation=35)
notes = [
    "$\\bar{V}$: 3.875 → 7.700\nFlow: −1.100 → 6.700\nHelm: 0.800 → 8.400\nShield: 3.100 → 8.500",
    "$\\bar{V}$: 4.588 → 13.488\nCraft: 6.800 → 16.600\nShield: 7.200 → 15.500\nHands: 0.400 → 10.900",
    "2020 $\\Delta\\bar{V}$ = −3.013\nHands 2019–20: 11.700 → 4.100\nHelm 2019–20: 3.800 → 2.000\n2026 $\\bar{V}$ = 8.631",
]
for ax, note in zip(axes, notes):
    ax.text(0.025, 0.975, note, transform=ax.transAxes, va="top", ha="left",
            fontsize=9.2, linespacing=1.45,
            bbox=dict(boxstyle="round,pad=0.5", facecolor="white", edgecolor="#B7B7B7", alpha=0.9))
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=9, bbox_to_anchor=(0.5, 0.075),
           handlelength=2.5, columnspacing=1.5, fontsize=9.5)
fig.suptitle("USA CAMS Triptych: evidence for the three movements", x=0.065, y=0.985,
             ha="left", fontsize=20, fontweight="bold")
fig.text(0.065, 0.942, "Node trajectories and the unweighted eight-node system mean",
         ha="left", fontsize=11.5, color="#4A4A4A")
fig.text(0.065, 0.025,
         "$V_i = C + K - S + 0.5A$, recomputed from Block 1. Stored Node Values agree within 0.05 (rounding). "
         "Lines describe the scored series; they do not independently establish historical causes.",
         ha="left", fontsize=9.2, color="#555555")
fig.subplots_adjust(left=0.065, right=0.985, top=0.87, bottom=0.17, wspace=0.09)
save_both(fig, "USA_CAMS_Triptych_Evidence_Panels")

# Figure 2: full-system context, canonical bonds, and closing scorer envelopes.
fig = plt.figure(figsize=(17, 11))
gs = GridSpec(2, 2, figure=fig, height_ratios=[1.05, 1], width_ratios=[1.18, 1],
              left=0.065, right=0.97, top=0.86, bottom=0.12, hspace=0.38, wspace=0.24)
ax0 = fig.add_subplot(gs[0, :])
ax1 = fig.add_subplot(gs[1, 0])
ax2 = fig.add_subplot(gs[1, 1])
windows = [(1814, 1815), (1932, 1945), (2019, 2026)]
for ax in (ax0, ax1):
    for (start, end), colour in zip(windows, transition_colours):
        ax.axvspan(start, end, color=colour, alpha=0.95, zorder=0)
    ax.grid(True, axis="y")
    ax.grid(False, axis="x")
    ax.set_axisbelow(True)
vline = ax0.plot(m["year"], m["V_mean"], color="#202020", lw=2.0, label="System mean, $\\bar{V}$")[0]
vline.set_path_effects([pe.Stroke(linewidth=3.3, foreground="white", alpha=0.75), pe.Normal()])
ax0.plot(m["year"], m["V_min"], color="#A54A50", lw=1.15, alpha=0.85,
         label="Weakest node, $V_{min}$")
ax0.axhline(0, color="#777777", lw=0.8)
ax0.set(xlim=(1800, 2026), ylim=(-2.2, 16.4), ylabel="Value")
ax0.set_title("A  Full-system trajectory, 1800–2026", loc="left", pad=10)
legend_handles, legend_labels = ax0.get_legend_handles_labels()
fig.legend(legend_handles, legend_labels, loc="upper right", bbox_to_anchor=(0.97, 0.93),
           ncol=2, fontsize=10)
for label, year, y in [("I", 1814.5, 15.5), ("II", 1938.5, 15.5), ("III", 2022.5, 15.5)]:
    ax0.text(year, y, label, ha="center", va="center", fontsize=11, fontweight="bold", color="#444444")
for year, value, text, offset in [
    (1814, 3.875, "1814 minimum\n3.875", (14, -48)),
    (1964, 14.2375, "1964 maximum\n14.238", (-72, 12)),
    (2020, 7.5125, "2020\nlargest annual fall", (-88, -46)),
    (2026, 8.63125, "2026\n8.631", (-95, 24)),
]:
    ax0.scatter([year], [value], s=28, color="#202020", zorder=6)
    ax0.annotate(text, xy=(year, value), xytext=offset, textcoords="offset points",
                 fontsize=9, color="#333333", arrowprops=dict(arrowstyle="-", color="#777777", lw=0.8))

ax1.plot(m["year"], m["B_eff"], color="#276B74", lw=1.8)
ax1.set(xlim=(1800, 2026), ylim=(0.14, 0.40), ylabel="$B_{eff}$", xlabel="Year")
ax1.set_title("B  Canonical aggregate bond strength", loc="left", pad=10)
for year, value, text, offset in [
    (1861, float(m.loc[m["year"] == 1861, "B_eff"].iloc[0]), "1861 minimum\n0.161", (12, -34)),
    (1955, float(m.loc[m["year"] == 1955, "B_eff"].iloc[0]), "1955 maximum\n0.381", (-72, -2)),
    (2026, float(m.loc[m["year"] == 2026, "B_eff"].iloc[0]), "2026: 0.216", (-86, 20)),
]:
    ax1.scatter([year], [value], s=25, color="#276B74", zorder=5)
    ax1.annotate(text, xy=(year, value), xytext=offset, textcoords="offset points",
                 fontsize=9, arrowprops=dict(arrowstyle="-", color="#777777", lw=0.8))

close = d[d["year"] == 2026][["node", "V"]].merge(
    e[e["Year"] == 2026][["Node", "V_min", "V_max", "n_eff", "NA_rate"]],
    left_on="node", right_on="Node", validate="one_to_one")
close = close.sort_values("V", ascending=True).reset_index(drop=True)
for i, row in close.iterrows():
    ax2.plot([row["V_min"], row["V_max"]], [i, i], color="#8B8B8B", lw=4.0,
             solid_capstyle="round", zorder=1)
    ax2.scatter(row["V"], i, s=88, color=colours[row["node"]], edgecolor="white", linewidth=1.0, zorder=3)
    ax2.text(14.15, i, f"{row['V']:.2f}", va="center", ha="right", fontsize=9.5, color="#222222")
    ax2.text(14.65, i, f"{int(row['n_eff'])}", va="center", ha="center", fontsize=9.5, color="#555555")
ax2.set_yticks(np.arange(len(close)))
ax2.set_yticklabels(close["node"])
ax2.set(xlim=(3.5, 14.85), ylim=(-0.7, len(close) - 0.3), xlabel="2026 canonical $V_i$ and scorer envelope")
ax2.set_title("C  Closing values and scorer envelopes", loc="left", pad=10)
ax2.grid(True, axis="x")
ax2.grid(False, axis="y")
ax2.set_axisbelow(True)
ax2.text(14.15, len(close) - 0.25, "$V_i$", ha="right", va="bottom", fontsize=9, fontweight="bold")
ax2.text(14.65, len(close) - 0.25, "$n_{eff}$", ha="center", va="bottom", fontsize=9, fontweight="bold")
system_close = float(m.loc[m["year"] == 2026, "V_mean"].iloc[0])
ax2.axvline(system_close, color="#222222", lw=1.1, ls=(0, (3, 3)))
ax2.text(system_close - 0.08, -0.55, "System mean 8.631", rotation=90, ha="right", va="bottom",
         fontsize=8.5, color="#444444")
fig.suptitle("USA CAMS: structural context behind the triptych", x=0.065, y=0.97,
             ha="left", fontsize=20, fontweight="bold")
fig.text(0.065, 0.925, "The selected movements in full-series context, with closing disagreement preserved",
         ha="left", fontsize=11.5, color="#4A4A4A")
fig.text(0.065, 0.04,
         "Shaded windows correspond to the three triptych movements. Envelope bars are observed scorer minima and maxima, "
         "not confidence intervals. $n_{eff}$ is the effective scorer count. Canonical $V$ and $B_{eff}$ are recomputed from C, K, S and A.",
         ha="left", fontsize=9.2, color="#555555")
save_both(fig, "USA_CAMS_Structural_Context_and_2026_Envelopes")

# Expected checkpoints, all computed above from raw C/K/S/A.
expected = {
    "V_mean_1814": (3.875000, float(m.loc[m.year == 1814, "V_mean"].iloc[0])),
    "V_mean_1815": (7.700000, float(m.loc[m.year == 1815, "V_mean"].iloc[0])),
    "V_mean_1932": (4.587500, float(m.loc[m.year == 1932, "V_mean"].iloc[0])),
    "V_mean_1945": (13.487500, float(m.loc[m.year == 1945, "V_mean"].iloc[0])),
    "dV_mean_2020": (-3.012500, float(m.loc[m.year == 2020, "dV_mean"].iloc[0])),
    "V_mean_2026": (8.631250, system_close),
    "B_eff_1955": (0.380569, float(m.loc[m.year == 1955, "B_eff"].iloc[0])),
    "B_eff_2026": (0.215583, float(m.loc[m.year == 2026, "B_eff"].iloc[0])),
}
for name, (target, observed) in expected.items():
    assert abs(observed - target) < 0.000001, (name, target, observed)
    print(f"{name}={observed:.6f}")
print(f"Wrote PNG and SVG figures to {OUT}")
