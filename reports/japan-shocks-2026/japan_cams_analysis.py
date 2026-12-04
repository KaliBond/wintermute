#!/usr/bin/env python3
"""
japan_cams_analysis.py — CAMS/JUNO analysis of Japan, 1850-2026.

Consolidated, reproducible script. Run from anywhere:
    python3 japan_cams_analysis.py <block1_csv> <block2_csv> <outdir>

Reproduces every headline figure quoted in the accompanying lab note:
  - canonical verification (bond-drift check, mandatory)
  - system metrics 1850-2026 (canonical operators from cams_core)
  - LAPH stress episodes, pathology signatures
  - 2020 shock morphology (T-M3 ΔV failure-locus convention) + 2020-26 recovery leaders
  - analogue search: nearest past states to 2023-26 on four distance definitions
  - Block2 envelope (cross-agent contestation) context

Operators are imported from the canonical skill module; nothing is re-derived.
Expected values are asserted inline (annotated per line) so a clean-machine
rerun surfaces any discrepancy immediately.
"""
import sys, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "/app/.user/skills/cams-juno-analysis/scripts")
import cams_core as cc

NODES = cc.NODES
Vcols = [f"V_{n}" for n in NODES]

def main(b1_path, b2_path, outdir):
    os.makedirs(outdir, exist_ok=True)
    rng = np.random.default_rng(20261202)  # seed fixed; no stochastic step uses it yet

    # ---------------- 1. Load + canonical verification ----------------
    b1 = cc.load_cams_csv(b1_path)          # Block1 ensemble MEANS (scores)
    b2 = cc.load_cams_csv(b2_path)          # Block2 envelope (uncertainty only)
    assert len(b1) == 1416 and b1.year.min() == 1850 and b1.year.max() == 2026
    drift = cc.verify_canonical(b1)
    assert drift["within_tol"] and drift["Node Value"] < 1e-9
    print(f"[verify] canonical OK, max drift = {drift['Node Value']:.3e}")  # expect 3.553e-15

    # ---------------- 2. System metrics ----------------
    m = cc.system_metrics(b1)
    m.to_csv(os.path.join(outdir, "japan_cams_metrics.csv"), index=False)

    # headline sanity (exploratory-session values)
    chk = m.set_index("year")
    assert abs(chk.loc[2026, "V_mean"] - 12.06) < 0.02        # 2026 system value
    assert abs(chk.loc[2020, "dV_mean"] + 4.71) < 0.02        # 2020 COVID shock
    assert abs(chk.loc[1945, "V_mean"] + 1.375) < 0.02        # 1945 freeze trough
    print("[metrics] 177 society-years; V_mean 2026 =", round(chk.loc[2026,'V_mean'],2))

    # ---------------- 3. Episodes + pathology signatures ----------------
    ep = cc.extract_stress_episodes(m)
    ep.to_csv(os.path.join(outdir, "japan_stress_episodes.csv"), index=False)
    # expect one LAPH episode: 1941-1943 (V_min trough -0.4); 1945 sits below V_bar<3
    # but is absorbed into the contiguous wartime run under the merge rule.

    s = m.set_index("year")
    sigs = pd.DataFrame({
        "Praetorian":      (s.V_Shield > s.V_Helm) & (s.V_Shield > s.V_Stewards),
        "MythicMaterial":  (s.V_Lore > 8) & (s.V_Hands < 4),
        "ExecDecoupling":  s.V_Helm < 6,
        "FreezeBand":      s.V_mean <= 1.0,
    })
    sigs.to_csv(os.path.join(outdir, "japan_pathology_signatures.csv"))
    # expected: MythicMaterial = {1923, 2011}; FreezeBand = {1945}
    assert set(sigs.index[sigs.MythicMaterial]) == {1923, 2011}
    assert set(sigs.index[sigs.FreezeBand]) == {1945}

    # Praetorian condition: cluster into contiguous runs for reporting
    def runs(mask):
        yrs = sigs.index[mask].tolist()
        out, cur = [], []
        for y in yrs:
            if cur and y - cur[-1] > 1:
                out.append((cur[0], cur[-1])); cur = []
            cur.append(y)
        if cur: out.append((cur[0], cur[-1]))
        return out
    praet = runs(sigs.Praetorian)
    # expect runs including (1931,1945), (1998,2011), (2020,2022), (2025,2026)
    print("[signatures] Praetorian runs:", praet)

    # Shield premium context: 1930s praetorianism vs today's ranking inversion
    s["Shield_minus_Helm"] = s.V_Shield - s.V_Helm
    praet_summary = pd.DataFrame({
        "era": ["1931-1945", "1998-2011", "2020-2022", "2025-2026"],
        "mean_V_Shield_minus_Helm": [
            s.loc[1931:1945, "Shield_minus_Helm"].mean(),
            s.loc[1998:2011, "Shield_minus_Helm"].mean(),
            s.loc[2020:2022, "Shield_minus_Helm"].mean(),
            s.loc[2025:2026, "Shield_minus_Helm"].mean()],
        "mean_V_Helm": [
            s.loc[1931:1945, "V_Helm"].mean(),
            s.loc[1998:2011, "V_Helm"].mean(),
            s.loc[2020:2022, "V_Helm"].mean(),
            s.loc[2025:2026, "V_Helm"].mean()],
        "mean_max_S": [
            s.loc[1931:1945, "max_S"].mean(),
            s.loc[1998:2011, "max_S"].mean(),
            s.loc[2020:2022, "max_S"].mean(),
            s.loc[2025:2026, "max_S"].mean()],
    })
    praet_summary.to_csv(os.path.join(outdir, "japan_praetorian_eras.csv"), index=False)
    print(praet_summary.round(2).to_string(index=False))

    # ---------------- 4. 2020 shock morphology + recovery leaders ----------------
    # T-M3 convention: failure locus = largest ΔV drop from pre-episode baseline.
    # NOTE: s.loc[scalar_year, Vcols] returns object dtype on this mixed-dtype frame
    # (pandas row cross-section quirk); values are exact np.float64 but must be
    # coerced before .round(). Coerce explicitly wherever a scalar-year row is taken.
    row = lambda y: np.asarray(s.loc[y, Vcols], dtype=float)
    dv2020 = pd.Series(row(2020) - row(2019), index=Vcols).sort_values()
    locus_2020 = dv2020.idxmin()[2:]
    # expect Flow (16.1 -> 7.2, dV = -8.9)
    assert locus_2020 == "Flow", dv2020
    rec = pd.Series(row(2026) - row(2020), index=Vcols).sort_values(ascending=False)
    recov_leaders = pd.DataFrame({"dV_2020_2026": rec.values}, index=[i[2:] for i in rec.index])
    recov_leaders.to_csv(os.path.join(outdir, "japan_2020shock_recovery.csv"))
    print("[2020 shock] failure locus:", locus_2020, "| drops:", dv2020.round(2).to_dict())
    print("[recovery 20->26 leaders]:\n", recov_leaders.round(2).to_string())

    # ---------------- 4b. Shock comparison table (report) ----------------
    events = [
        (1904, "Russo-Japanese war onset", "strategic"),
        (1918, "WWI aftermath (rice riots, Siberian intervention)", "strategic-economic"),
        (1923, "Great Kanto earthquake", "physical"),
        (1931, "Showa financial crisis", "economic"),
        (1941, "Pacific war onset", "strategic"),
        (1945, "Surrender and occupation (freeze)", "strategic"),
        (1973, "First oil shock", "economic"),
        (1990, "Asset bubble rupture", "economic"),
        (1995, "Kobe earthquake", "physical"),
        (2007, "Global financial crisis onset", "economic"),
        (2011, "Tohoku earthquake / Fukushima", "physical"),
        (2020, "COVID-19 pandemic", "exogenous systemic"),
    ]
    def rec_lag(y0):
        base = s.V_mean.loc[y0 - 1]
        post = s.V_mean.loc[y0 + 1:]
        hit = post[post >= base]
        return -1 if len(hit) == 0 else int(hit.index[0] - y0)  # -1 = not regained by 2026
    rows = []
    for y, label, typ in events:
        rowv = lambda yr: np.asarray(s.loc[yr, Vcols], dtype=float)
        dv = rowv(y) - rowv(y - 1)
        lag = rec_lag(y)
        rows.append({"year": y, "event": label, "type": typ,
                     "dV_mean": round(float(s.loc[y, "dV_mean"]), 2),
                     "omega": round(float(s.loc[y, "omega"]), 2),
                     "failure_locus": Vcols[int(dv.argmin())][2:],
                     "locus_dV": round(float(dv.min()), 1),
                     "V_min": round(float(s.loc[y, "V_min"]), 1),
                     "years_to_regain_pre_shock_Vmean": lag})
    shock_tbl = pd.DataFrame(rows)
    shock_tbl.to_csv(os.path.join(outdir, "japan_shock_comparison.csv"), index=False)
    # headline asserts (exploratory-session values)
    r2020 = shock_tbl[shock_tbl.year == 2020].iloc[0]
    assert r2020.failure_locus == "Flow" and r2020.locus_dV == -8.9 and r2020.years_to_regain_pre_shock_Vmean == -1
    assert shock_tbl[shock_tbl.year == 1923].iloc[0].years_to_regain_pre_shock_Vmean == 1
    assert shock_tbl[shock_tbl.year == 1990].iloc[0].years_to_regain_pre_shock_Vmean == -1
    print("[shock table]\n", shock_tbl.to_string(index=False))
    return b1, b2, m, s


def analogue_search(b1, m, outdir):
    """Nearest past states to 2023-26. Pool = 1850-2013 (present window excluded).
    Four distances: (A) 8-node V profile, (B) system metrics, (C) 32-dim C/K/S/A,
    (D) V-profile + 5-year momentum (state AND direction). All inputs z-scored
    over the full 1850-2026 history for stable scales."""
    present = m[m.year >= 2023]
    today_V = present[Vcols].mean().values.astype(float)
    today_sys = present[["V_mean","V_std","B_eff","lambda2","eta_floor","omega","max_S"]].mean().values.astype(float)

    pool = m[m.year <= 2013]
    mu_v = m[Vcols].mean().values.astype(float); sd_v = m[Vcols].std(ddof=0).values.astype(float)

    A = np.sqrt((((pool[Vcols].values - today_V)/sd_v)**2).sum(axis=1))

    syscols = ["V_mean","V_std","B_eff","lambda2","eta_floor","omega","max_S"]
    mu_s = m[syscols].mean().values.astype(float); sd_s = m[syscols].std(ddof=0).values.astype(float)
    B = np.sqrt((((pool[syscols].values - today_sys)/sd_s)**2).sum(axis=1))

    # 32-dim raw C/K/S/A, ordered C(8 nodes) K(8) S(8) A(8)
    wide = b1.pivot(index="year", columns="node", values=["C","K","S","A"])
    wide = wide[["C","K","S","A"]].reindex(columns=pd.MultiIndex.from_product([["C","K","S","A"], NODES]))
    wide = wide.loc[wide.index <= 2013]     # align with the analogue pool
    X = wide.values.astype(float)
    today_long = b1[b1.year >= 2023].groupby("node")[["C","K","S","A"]].mean().reindex(NODES)
    X_today = np.concatenate([today_long[c].values for c in ["C","K","S","A"]]).astype(float)
    mu32 = X.mean(axis=0); sd32 = X.std(axis=0)
    Cdist = np.sqrt((((X - X_today)/sd32)**2).sum(axis=1))

    res = pd.DataFrame({"year": pool.year.values, "dVprofile": A, "dSys": B, "dCKSA": Cdist}).set_index("year")
    res["rank_sum"] = res.rank().sum(axis=1)

    # (D) state + momentum: momentum z-scores from 5-yr ΔV history
    s = m.set_index("year")
    hist_mom = s[Vcols].diff(5).dropna().values.astype(float)
    mu_m = hist_mom.mean(axis=0); sd_m = hist_mom.std(axis=0)
    mom_today = (s.loc[2026, Vcols].values - s.loc[2021, Vcols].values).astype(float)
    mom_pool = s[Vcols].diff(5).dropna()
    common = mom_pool.index.intersection(pool.year.values)
    state_c = s.loc[common, Vcols].values.astype(float)
    d_state = np.sqrt((((state_c - today_V)/sd_v)**2).sum(axis=1))
    d_mom = np.sqrt((((mom_pool.loc[common].values.astype(float) - mom_today)/sd_m)**2).sum(axis=1))
    res5 = pd.DataFrame({"year": np.array(common), "dState": d_state, "dMom": d_mom,
                         "dSum": d_state + d_mom}).set_index("year")

    res = res.join(res5[["dState","dMom","dSum"]])
    res.to_csv(os.path.join(outdir, "japan_analogues.csv"))

    # headline asserts (exploratory-session values)
    top_statemom = res5.nsmallest(3, "dSum").index.tolist()
    assert top_statemom == [2003, 2004, 2005], top_statemom
    assert res5.loc[2003, "dSum"].round(3) == 1.425
    top_prof = res.nsmallest(3, "dVprofile").index.tolist()
    assert top_prof == [2002, 2003, 2001], top_prof
    print("[analogues] top state+momentum:", top_statemom, "| top V-profile:", top_prof)
    print(res.nsmallest(12, "dSum").round(3).to_string())
    return res, res5, today_V, today_long


def uncertainty_context(b2, outdir):
    """Block2 envelope: cross-agent V spread (contestation), not scores."""
    e = b2.copy()
    e["decade"] = (e.year // 10) * 10
    ctx = e.groupby("decade")["V_range"].mean().round(2)
    ctx.to_csv(os.path.join(outdir, "japan_block2_vrange_by_decade.csv"))
    key = e[e.year.isin([2019, 2020, 2021, 2023, 2024, 2025, 2026])].groupby("year")["V_range"].mean().round(2)
    print("[block2] mean V_range, 2019-2026:\n", key.to_string())
    print("[block2] decade means (head):\n", ctx.head(8).to_string(), "\n...", ctx.tail(4).to_string())
    return e


def make_figures(b1, m, res, res5, today_V, outdir):
    s = m.set_index("year")
    crisis_runs_years = m.year[m.crisis].tolist()

    # ---- Figure 1: trajectory, 2x3 landscape panels (fits report pages) ----
    fig, axes = plt.subplots(2, 3, figsize=(14, 8.5), sharex=True,
                             gridspec_kw=dict(hspace=0.32, wspace=0.22))
    yrs = s.index.values

    # crisis shading helpers
    def shade_crisis(ax):
        yrs_c = set(crisis_runs_years)
        start = None
        for y in range(1850, 2027):
            if y in yrs_c and start is None: start = y
            if y not in yrs_c and start is not None:
                ax.axvspan(start - 0.5, y - 0.5, color="red", alpha=0.08)
                start = None
        if start is not None: ax.axvspan(start - 0.5, 2026.5, color="red", alpha=0.08)

    ax = axes[0, 0]
    ax.plot(yrs, s.V_mean, color="black", lw=1.2)
    shade_crisis(ax)
    ax.axhline(0, color="grey", lw=0.6, ls="--")
    ax.set_ylabel("V mean")
    ax.set_title("System value V_bar (crisis years shaded)", fontsize=10)
    for y, t in [(1868, "Meiji"), (1945, "1945 freeze"), (1990, "bubble"),
                 (2020, "COVID"), (2026, "2026")]:
        ax.annotate(t, (y, s.V_mean[y]), textcoords="offset points", xytext=(0, 8),
                    ha="center", fontsize=7, color="navy")

    ax = axes[0, 1]
    ax.plot(yrs, s.V_min, color="darkred", lw=1.0)
    ax.axhline(4, color="red", lw=0.8, ls="--")
    ax.axhline(0, color="grey", lw=0.6, ls="--")
    ax.set_ylabel("V min")
    ax.set_title("Weakest node (critical<4; freeze=0)", fontsize=10)

    ax = axes[0, 2]
    ax.plot(yrs, s.B_eff, color="seagreen", lw=1.1, label="B_eff")
    ax.plot(yrs, s.lambda2 / 8.0, color="purple", lw=1.1, label="lambda2 /8")
    ax.legend(loc="upper left", fontsize=8, ncol=2)
    ax.set_ylabel("bond strength")
    ax.set_title("Aggregate bond strength / connectivity", fontsize=10)

    ax = axes[1, 0]
    ax.plot(yrs, s.eta_floor, color="teal", lw=1.1)
    ax.set_ylabel("eta_floor")
    ax.set_title("Library Attractor (floor variant)", fontsize=10)

    ax = axes[1, 1]
    ax.plot(yrs, s.omega, color="darkorange", lw=1.0)
    ax.set_ylabel("omega")
    ax.set_title("Rate dispersion (desynchronisation)", fontsize=10)

    ax = axes[1, 2]
    Vn = s[Vcols].values
    im = ax.imshow(Vn.T, aspect="auto", origin="lower",
                   extent=[1850, 2026, -0.5, 7.5], cmap="viridis", vmin=-2, vmax=16)
    ax.set_yticks(range(8)); ax.set_yticklabels(NODES, fontsize=8)
    ax.set_xlabel("year")
    ax.set_title("Node values (top row = Stewards; bottom = Archive)", fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    fig.savefig(os.path.join(outdir, "japan_cams_figure.png"), dpi=160, bbox_inches="tight")
    plt.close(fig)

    # ---- Figure 2: today vs analogues ----
    groups = {
        "2023-26 today": today_V,
        "2003-05 analogue": s.loc[2003:2005, Vcols].mean().values,
        "1952-54 analogue": s.loc[1952:1954, Vcols].mean().values,
        "1880-81 analogue": s.loc[1880:1881, Vcols].mean().values,
        "1925-27 analogue": s.loc[1925:1927, Vcols].mean().values,
    }
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    x = np.arange(8)
    cols = ["black", "navy", "seagreen", "goldenrod", "darkred"]
    for (lab, vec), c in zip(groups.items(), cols):
        axes[0].plot(x, vec, marker="o", lw=1.6, color=c, label=lab)
    axes[0].set_xticks(x); axes[0].set_xticklabels(NODES, fontsize=9)
    axes[0].set_ylabel("node value V")
    axes[0].legend(fontsize=8)
    axes[0].set_title("State match: today's profile vs nearest historical analogues", fontsize=10)

    top = res5.nsmallest(40, "dSum")
    axes[1].scatter(top.dState, top.dMom, s=28, color="steelblue", alpha=0.7)
    for y in [2003, 2004, 2005, 1954, 1952, 1880, 1927, 1925, 2002]:
        if y in top.index:
            axes[1].annotate(str(y), (top.loc[y, "dState"], top.loc[y, "dMom"]),
                             textcoords="offset points", xytext=(4, 4), fontsize=8)
    axes[1].set_xlabel("state distance (z-scored V profile)")
    axes[1].set_ylabel("momentum distance (5-yr trajectory)")
    axes[1].set_title("State + momentum analogue map (40 nearest by sum)", fontsize=10)
    fig.savefig(os.path.join(outdir, "japan_analogue_profiles.png"), dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("[figures] wrote japan_cams_figure.png, japan_analogue_profiles.png")


if __name__ == "__main__":
    b1p = sys.argv[1] if len(sys.argv) > 1 else "/mnt/agents/upload/Japan_CAMS_m5n_1850-2026_block1.csv"
    b2p = sys.argv[2] if len(sys.argv) > 2 else "/mnt/agents/upload/Japan_CAMS_m5n_1850-2026_block2.csv"
    outdir = sys.argv[3] if len(sys.argv) > 3 else "/mnt/agents/output/japan_cams_out"
    b1, b2, m, s = main(b1p, b2p, outdir)
    res, res5, today_V, today_long = analogue_search(b1, m, outdir)
    uncertainty_context(b2, outdir)
    make_figures(b1, m, res, res5, today_V, outdir)
    print("DONE")
