#!/usr/bin/env python3
"""Real-corpus tests of sigma = A*C*(K-S) on the wintermute CAMS ensemble files.

Corpus: cleaned_datasets/*_ENS_*.csv (five-scorer ensemble means, canonical
eight nodes, positive stress convention). Deduplicated on (Society, Year),
preferring the file with more rows. Matching *_ENV_* files supply scorer SDs.

 R1  primitive ranges; does sign(sigma) carry any A or C information?
 R2  how much of sigma is margin, how much V
 R3  node->society aggregation residual on real data (the paper's own
     proposed future work), with the symmetric cumulant decomposition and
     the cognition-margin alignment Cov_nodes(A*C, K-S)
 R4  is the sign pattern resolvable within scorer disagreement?
 R5  slow observables: year-to-year sign and rank persistence, sigma vs V vs margin
 R6  scale-convention hazards (negative-stress and negative-coherence files)
 R7  four-regime occupancy on real data

Usage: python3 -I audit_realdata.py <repo_root> <out.json> <out_alignment.csv>
"""
import sys, os, glob, json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, kendalltau

NODES = ["Helm", "Shield", "Lore", "Archive", "Stewards", "Craft", "Hands", "Flow"]


def load_corpus(root):
    files = sorted(glob.glob(os.path.join(root, "cleaned_datasets", "*_ENS_*.csv")))
    frames = []
    for f in files:
        d = pd.read_csv(f)
        need = {"Society", "Year", "Node", "Coherence", "Capacity", "Stress", "Abstraction"}
        if not need <= set(d.columns):
            continue
        d = d[list(need)].copy()
        d = d[d["Node"].isin(NODES)]
        for c in ["Coherence", "Capacity", "Stress", "Abstraction", "Year"]:
            d[c] = pd.to_numeric(d[c], errors="coerce")
        d = d.dropna()
        if d["Stress"].min() < 0:
            continue
        d["src"] = os.path.basename(f)
        d["src_rows"] = len(d)
        env = f.replace("_ENS_", "_ENV_")
        if os.path.exists(env):
            e = pd.read_csv(env)
            keep = [c for c in ["Society", "Year", "Node", "C_sd", "K_sd", "S_sd", "A_sd", "n_eff"] if c in e.columns]
            e = e[keep].copy()
            e["Year"] = pd.to_numeric(e["Year"], errors="coerce")
            d = d.merge(e, on=["Society", "Year", "Node"], how="left")
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    # complete 8-node society-years only, dedupe preferring the larger source
    full = df.groupby(["Society", "Year", "src"])["Node"].transform("nunique") == 8
    df = df[full]
    best = (df.groupby(["Society", "Year", "src"])["src_rows"].first().reset_index()
              .sort_values("src_rows", ascending=False).drop_duplicates(["Society", "Year"]))
    df = df.merge(best[["Society", "Year", "src"]], on=["Society", "Year", "src"])
    df = df.drop_duplicates(["Society", "Year", "Node"])
    df = df.rename(columns={"Coherence": "C", "Capacity": "K", "Stress": "S", "Abstraction": "A"})
    df["V"] = df.C + df.K + df.A / 2 - df.S
    df["M"] = df.K - df.S
    df["AC"] = df.A * df.C
    df["sigma"] = df.AC * df.M
    return df.sort_values(["Society", "Year", "Node"]).reset_index(drop=True)


def r2(y, X):
    X = np.column_stack([np.ones(len(y))] + list(X))
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    return float(1 - np.sum((y - X @ b) ** 2) / np.sum((y - y.mean()) ** 2))


def main(root, out_json, out_csv):
    df = load_corpus(root)
    R = {"corpus": {"node_years": int(len(df)),
                    "society_years": int(df.groupby(["Society", "Year"]).ngroups),
                    "societies": int(df.Society.nunique()),
                    "year_range": [int(df.Year.min()), int(df.Year.max())],
                    "with_env_sd": int(df["K_sd"].notna().sum()) if "K_sd" in df else 0}}

    # R1 --------------------------------------------------------------------
    R["R1"] = {"min_A": float(df.A.min()), "min_C": float(df.C.min()),
               "share_sign_sigma_eq_sign_margin": float(np.mean(np.sign(df.sigma) == np.sign(df.M))),
               "share_K_eq_S_exact": float(np.mean(df.M == 0))}

    # R2 --------------------------------------------------------------------
    y = df.sigma.values
    R["R2"] = {
        "spearman_sigma_margin": float(spearmanr(y, df.M).correlation),
        "spearman_sigma_V": float(spearmanr(y, df.V).correlation),
        "spearman_V_margin": float(spearmanr(df.V, df.M).correlation),
        "R2_sigma_on_margin": r2(y, [df.M.values]),
        "R2_sigma_on_V": r2(y, [df.V.values]),
        "R2_sigma_on_margin_and_margin_x_mean_AC": r2(y, [df.M.values, df.M.values * df.AC.mean()]),
        "R2_sigma_on_margin_V_and_margin_x_V": r2(y, [df.M.values, df.V.values, (df.M * df.V).values]),
    }
    sy = df.groupby(["Society", "Year"])
    argmin = sy.apply(lambda g: pd.Series({
        "sig": g.Node.values[np.argmin(g.sigma.values)],
        "M": g.Node.values[np.argmin(g.M.values)],
        "V": g.Node.values[np.argmin(g.V.values)],
        "sig_min": g.sigma.min(), "V_min": g.V.min(), "M_min": g.M.min()}), include_groups=False)
    R["R2"]["weakest_node_sigma_eq_margin"] = float(np.mean(argmin.sig == argmin.M))
    R["R2"]["weakest_node_sigma_eq_V"] = float(np.mean(argmin.sig == argmin.V))
    R["R2"]["spearman_sigma_min_vs_margin_min_society_year"] = float(spearmanr(argmin.sig_min, argmin.M_min).correlation)
    R["R2"]["spearman_sigma_min_vs_V_min_society_year"] = float(spearmanr(argmin.sig_min, argmin.V_min).correlation)

    # R3 --------------------------------------------------------------------
    rows = []
    for (soc, yr), g in sy:
        a, c, m = g.A.values, g.C.values, g.M.values
        da, dc, dm = a - a.mean(), c - c.mean(), m - m.mean()
        mean_child = float((a * c * m).mean())
        parent = float(a.mean() * c.mean() * m.mean())
        rows.append(dict(Society=soc, Year=int(yr), parent_sigma=parent, mean_node_sigma=mean_child,
                         residual=parent - mean_child,
                         t_aCovCM=a.mean() * (dc * dm).mean(), t_cCovAM=c.mean() * (da * dm).mean(),
                         t_mCovAC=m.mean() * (da * dc).mean(), t_k3=(da * dc * dm).mean(),
                         align_corr_AC_M=float(np.corrcoef(a * c, m)[0, 1]) if np.std(m) > 0 and np.std(a * c) > 0 else np.nan,
                         mean_abs_sigma=float(np.abs(a * c * m).mean()), V_mean=float(g.V.mean()),
                         V_min=float(g.V.min()), esch_min=float((a * c * m).min() / 100)))
    agg = pd.DataFrame(rows)
    agg.to_csv(out_csv, index=False, float_format="%.6g")
    rel = (agg.residual.abs() / agg.mean_abs_sigma).replace([np.inf, -np.inf], np.nan)
    tot = agg.mean_node_sigma - agg.parent_sigma
    share = {k: float(np.cov(agg[k], tot)[0, 1] / np.var(tot, ddof=1)) for k in ["t_aCovCM", "t_cCovAM", "t_mCovAC", "t_k3"]}
    R["R3"] = {
        "corr_parent_vs_mean_node_sigma": float(np.corrcoef(agg.parent_sigma, agg.mean_node_sigma)[0, 1]),
        "society_years_all_sigma_zero_excluded": int((agg.mean_abs_sigma == 0).sum()),
        "median_abs_residual_rel_to_mean_abs_sigma": float(np.nanmedian(rel)),
        "p90_abs_residual_rel_to_mean_abs_sigma": float(np.nanquantile(rel, 0.9)),
        "share_parent_overstates (residual>0)": float(np.mean(agg.residual > 0)),
        "sign_flip_rate_parent_vs_mean_node": float(np.mean(np.sign(agg.parent_sigma) != np.sign(agg.mean_node_sigma))),
        "variance_share_of_terms": share,
        "alignment_corr_AC_vs_margin": {
            "median": float(agg.align_corr_AC_M.median()),
            "share_negative": float(np.mean(agg.align_corr_AC_M < 0)),
            "by_society_median": agg.groupby("Society").align_corr_AC_M.median().round(2).sort_values().to_dict()},
    }
    # does alignment carry information beyond V_mean / V_min for the ESCH LNF gate?
    q = agg.dropna(subset=["align_corr_AC_M"])
    R["R3"]["spearman_alignment_vs_V_mean"] = float(spearmanr(q.align_corr_AC_M, q.V_mean).correlation)
    R["R3"]["spearman_alignment_vs_V_min"] = float(spearmanr(q.align_corr_AC_M, q.V_min).correlation)
    R["R3"]["spearman_residual_rel_vs_V_mean"] = float(spearmanr(q.residual / q.mean_abs_sigma, q.V_mean).correlation)

    # R4 --------------------------------------------------------------------
    e = df.dropna(subset=["K_sd", "S_sd"]).copy()
    n = e["n_eff"].fillna(5).clip(lower=1) if "n_eff" in e else 5
    sd_m = np.sqrt(e.K_sd ** 2 + e.S_sd ** 2)
    se_m = sd_m / np.sqrt(n)
    e["unres_se"] = np.abs(e.M) < 1.96 * se_m
    e["unres_sd"] = np.abs(e.M) < sd_m
    sy_e = e.groupby(["Society", "Year"])
    R["R4"] = {
        "node_years_with_sd": int(len(e)),
        "share_node_years_sign_unresolved_95pct_SE": float(e.unres_se.mean()),
        "share_node_years_|margin|<scorer_SD": float(e.unres_sd.mean()),
        "share_society_years_full_sign_pattern_resolved_95pct": float(np.mean(~sy_e.unres_se.any())),
        "share_society_years_weakest_sigma_node_unresolved": float(np.mean(
            sy_e.apply(lambda g: bool(g.unres_se.values[np.argmin(g.sigma.values)]), include_groups=False))),
    }
    nz = e.M != 0
    relse = (np.sqrt((e.A_sd / e.A) ** 2 + (e.C_sd / e.C) ** 2 + (sd_m / e.M.abs()) ** 2) / np.sqrt(n))[nz]
    R["R4"]["median_relative_SE_of_sigma_(K!=S)"] = float(relse.median())
    R["R4"]["share_relative_SE_of_sigma_over_50pct"] = float((relse > 0.5).mean())

    # R5 --------------------------------------------------------------------
    sp, sv, kt_s, kt_v, kt_m = [], [], [], [], []
    for soc, g in df.groupby("Society"):
        piv = {k: g.pivot(index="Year", columns="Node", values=k)[NODES] for k in ["sigma", "V", "M"]}
        yrs = piv["sigma"].index.values
        for i in range(1, len(yrs)):
            if yrs[i] - yrs[i - 1] != 1:
                continue
            s0, s1 = piv["sigma"].iloc[i - 1].values, piv["sigma"].iloc[i].values
            v0, v1 = piv["V"].iloc[i - 1].values, piv["V"].iloc[i].values
            m0, m1 = piv["M"].iloc[i - 1].values, piv["M"].iloc[i].values
            sp.append(np.mean(np.sign(s0) == np.sign(s1)))
            med = np.median(g.V)
            sv.append(np.mean(np.sign(v0 - med) == np.sign(v1 - med)))
            kt_s.append(kendalltau(s0, s1).statistic); kt_v.append(kendalltau(v0, v1).statistic)
            kt_m.append(kendalltau(m0, m1).statistic)
    kt_s, kt_v, kt_m = (np.array(x, dtype=float) for x in (kt_s, kt_v, kt_m))
    # null: shuffle years within society (destroys persistence, keeps marginal mix of signs)
    rng = np.random.default_rng(0)
    nulls = []
    for _ in range(20):
        ps = []
        for soc, g in df.groupby("Society"):
            piv = g.pivot(index="Year", columns="Node", values="sigma")[NODES].values
            piv = piv[rng.permutation(len(piv))]
            ps += [np.mean(np.sign(piv[i]) == np.sign(piv[i - 1])) for i in range(1, len(piv))]
        nulls.append(np.mean(ps))
    R["R5"] = {"consecutive_year_pairs": len(sp),
               "sign_persistence_sigma": float(np.mean(sp)),
               "sign_persistence_null_year_shuffle": float(np.mean(nulls)),
               "persistence_sign_V_minus_society_median": float(np.mean(sv)),
               "kendall_tau_rank_stability_sigma": float(np.nanmean(kt_s)),
               "kendall_tau_rank_stability_V": float(np.nanmean(kt_v)),
               "kendall_tau_rank_stability_margin": float(np.nanmean(kt_m))}

    # R6 --------------------------------------------------------------------
    haz = {}
    for name in ["USA_cleaned.csv", "Saudi_Arabia_cleaned.csv", "WorldCom_cleaned.csv"]:
        p = os.path.join(root, "cleaned_datasets", name)
        if not os.path.exists(p):
            continue
        d = pd.read_csv(p)
        lc = {c.lower(): c for c in d.columns}
        C, K, S, A = (pd.to_numeric(d[lc[k]], errors="coerce") for k in ["coherence", "capacity", "stress", "abstraction"])
        sig = A * C * (K - S)
        haz[name] = {"rows": int(len(d)), "S_range": [float(S.min()), float(S.max())],
                     "C_range": [float(C.min()), float(C.max())],
                     "share_sigma_positive": float(np.mean(sig > 0)),
                     "rows_C<0_and_K<S_giving_sigma>0": int(np.sum((C < 0) & (K < S))),
                     "rows_A<=0_or_C<=0": int(np.sum((A <= 0) | (C <= 0)))}
    R["R6"] = haz

    # R7 --------------------------------------------------------------------
    thr = df.AC.median()
    hi, pos = df.AC >= thr, df.M > 0
    R["R7"] = {"vital": float(np.mean(hi & pos)), "brilliant_but_fragile": float(np.mean(hi & ~pos)),
               "decoupled_anxious": float(np.mean(~hi & ~pos)), "nascent_dim": float(np.mean(~hi & pos)),
               "median_AC_threshold": float(thr),
               "brilliant_but_fragile_share_by_node": df.assign(b=hi & ~pos).groupby("Node").b.mean().round(3).to_dict()}

    # R8 halo / common factor across nodes within a society-year -------------
    X = df[["C", "K", "A", "S"]].copy(); X["S"] = -X["S"]
    Xc = X - X.groupby([df.Society, df.Year]).transform("mean")
    cm = np.corrcoef(Xc.values.T); ev = np.linalg.eigvalsh(cm)[::-1]
    R["R8"] = {"within_society_year_corr_(C,K,A,-S)": np.round(cm, 3).tolist(),
               "PC1_share": float(ev[0] / ev.sum())}

    # R9 which node does each lens call weakest? ----------------------------
    w = sy.apply(lambda g: pd.Series({"sigma": g.Node.values[np.argmin(g.sigma.values)],
                                      "margin": g.Node.values[np.argmin(g.M.values)],
                                      "V": g.Node.values[np.argmin(g.V.values)]}), include_groups=False)
    R["R9"] = {k: w[k].value_counts(normalize=True).round(4).to_dict() for k in w}
    negm = df[df.M < 0]
    R["R9"]["mean_AC_of_deficit_nodes"] = negm.groupby("Node").AC.mean().round(2).to_dict()

    # R10 negative-alignment episodes ----------------------------------------
    q = agg.dropna(subset=["align_corr_AC_M"]).sort_values("align_corr_AC_M")
    R["R10"] = {"top20_most_negative": q.head(20)[["Society", "Year", "align_corr_AC_M", "V_mean", "esch_min"]]
                     .round(3).to_dict(orient="records"),
                "negative_years_by_society": q[q.align_corr_AC_M < 0].Society.value_counts().to_dict(),
                "share_K_eq_S_by_society_top": df.assign(z=df.M == 0).groupby("Society").z.mean()
                     .sort_values(ascending=False).head(6).round(3).to_dict()}

    json.dump(R, open(out_json, "w"), indent=2, default=float)
    print(json.dumps(R, indent=2, default=float))


if __name__ == "__main__":
    main(*sys.argv[1:4])
