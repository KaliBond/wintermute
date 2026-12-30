"""Descriptive figures for AB-002 (written after the frozen run; reads results only)."""
import sys, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
R, F = sys.argv[1], sys.argv[2]
M = pd.read_csv(os.path.join(R, "society_mse_main.csv"), index_col=0)
models = ["M1", "M2", "M3", "M4", "M5"]
lab = {"M1": "M1 Biography", "M2": "M2 Collective", "M3": "M3 Architecture", "M4": "M4 Foreign", "M5": "M5 Anonymous"}
fig, ax = plt.subplots(figsize=(8, 4.5))
for i, s in enumerate(M.index):
    ax.plot(range(5), np.sqrt(M.loc[s, models]), color="0.75", lw=0.8, zorder=1)
ax.scatter(np.repeat(range(5), len(M)), np.sqrt(M[models].T.values.ravel()), s=14, color="0.45", zorder=2)
ax.plot(range(5), np.sqrt(M[models].mean()), "o-", color="#2a6f97", lw=2.2, ms=8, zorder=3, label="pooled RMSE")
ax.set_xticks(range(5)); ax.set_xticklabels([lab[m] for m in models], fontsize=9)
ax.set_ylabel("RMSE of hidden Node Value"); ax.set_title("AB-002: reconstructing a hidden Paladin-decade (10 societies, leave one society out)", fontsize=10)
ax.legend(frameon=False); fig.tight_layout(); fig.savefig(os.path.join(F, "fig1_rmse_by_model.png"), dpi=150)

P = pd.read_csv(os.path.join(R, "per_paladin.csv")).set_index("Paladin")
fig, ax = plt.subplots(figsize=(8, 4.5)); x = np.arange(len(P)); w = 0.38
ax.bar(x - w/2, P.skill_M3_vs_M1, w, color="#2a6f97", label="gain from the society (M3 vs M1)")
ax.bar(x + w/2, P.skill_M3_vs_M5, w, color="#e09f3e", label="gain from function identity (M3 vs M5)")
ax.axhline(0, color="k", lw=0.6); ax.set_xticks(x); ax.set_xticklabels(P.index)
ax.set_ylabel("share of squared error removed"); ax.set_title("Which Paladins can be recovered from their society", fontsize=10)
ax.set_ylim(-0.15, 0.92); ax.legend(frameon=False, fontsize=9, loc="upper center", ncol=2); fig.tight_layout(); fig.savefig(os.path.join(F, "fig2_per_paladin.png"), dpi=150)

S = pd.read_csv(os.path.join(R, "per_society_integration.csv"))
fig, ax = plt.subplots(figsize=(6, 4.5))
ax.scatter(S.TC_nats, S.integration_skill_M3_vs_M1, color="#2a6f97")
for _, r in S.iterrows():
    ax.annotate(r.Society, (r.TC_nats, r.integration_skill_M3_vs_M1), fontsize=8, xytext=(4, 2), textcoords="offset points")
ax.set_xlabel("Gaussian multi-information of yearly changes (nats)"); ax.set_ylabel("integration skill (M3 vs M1)")
ax.set_title("Reconstructability tracks multi-information", fontsize=10); fig.tight_layout()
fig.savefig(os.path.join(F, "fig3_integration_vs_multiinformation.png"), dpi=150)
