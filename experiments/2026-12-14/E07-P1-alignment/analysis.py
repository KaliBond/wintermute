#!/usr/bin/env python3
"""CAMS-E07-P1 — cognition–margin alignment (frozen analysis, v1.0).

Usage: python3 -I analysis.py <repo_root> <out_dir>

Implements PREREG.md (draft v0.1) as settled by the v1.0 freeze addendum in
that file. Every choice that the draft left open is fixed in the addendum and
mirrored in the CONSTANTS block below; nothing here is tuned after outcomes.
"""
import hashlib, json, os, sys, platform
import numpy as np
import pandas as pd

# ---------------------------------------------------------------- CONSTANTS
SEED = 20261214
N_BOOT = 2000
N_PERM = 1000
HORIZON = 3
NODES = ["Helm", "Shield", "Lore", "Stewards", "Craft", "Hands", "Archive", "Flow"]
JUNO = "juno/v3/JUNO_Unified_Dataset_v3_2026-10-19.csv"
VDEM = "juno/vdem_core_v16.csv"
OUTCOME = "v2x_rule"
# Concordance: JUNO society -> V-Dem country_text_id. Identical V-Dem unit name
# unless listed. V-Dem's own unit continuity is accepted (e.g. RUS incl. USSR,
# DEU incl. FRG 1949-90). Palestine excluded: V-Dem splits it into PSB/PSG/PSE.
ALIAS = {"UK": "GBR", "USA": "USA", "Turkey": "TUR"}
EXCLUDED_SOCIETIES = {"Palestine": "no single V-Dem unit (PSB/PSG/PSE)"}
# Society-years whose source rows carry the dataset's own Stress=0 artefact flag
# are not on the positive-stress convention and are excluded.
STRESS_FLAG = "Stress=0 artefact"
# Supplementary sensitivity: all rows the v3 changelog flags for blind rescore.
RESCORE_FLAG = "RESCORE"
MODELS = {
    "M0": ["vdem_t", "vdem_trail"],
    "M1": ["vdem_t", "vdem_trail", "V_mean"],
    "M2": ["vdem_t", "vdem_trail", "V_mean", "m_mean", "S_mean"],
    "M3": ["vdem_t", "vdem_trail", "V_mean", "m_mean", "S_mean", "V_min", "V_sd"],
    "M4": ["vdem_t", "vdem_trail", "V_mean", "m_mean", "S_mean", "V_min", "V_sd", "Omega"],
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------- FEATURES
def build_cams(root, log):
    d = pd.read_csv(os.path.join(root, JUNO))
    d = d.rename(columns={"Coherence": "C", "Capacity": "K", "Stress": "S", "Abstraction": "A"})
    n0 = d.groupby(["Society", "Year"]).ngroups
    flag = d.Source_Note.fillna("").str.contains(STRESS_FLAG, regex=False)
    bad_sy = set(map(tuple, d.loc[flag, ["Society", "Year"]].drop_duplicates().values))
    rescore_sy = set(map(tuple, d.loc[d.Source_Note.fillna("").str.contains(RESCORE_FLAG, regex=False),
                                      ["Society", "Year"]].drop_duplicates().values))
    rows, excl = [], {"not_exactly_8_canonical_nodes": 0, "nonfinite_or_A_C_le_0_or_S_lt_0": 0,
                      "stress_artefact_flag": 0, "constant_g_or_m": 0}
    for (soc, yr), g in d.groupby(["Society", "Year"]):
        if (soc, yr) in bad_sy:
            excl["stress_artefact_flag"] += 1; continue
        if len(g) != 8 or set(g.Node) != set(NODES):
            excl["not_exactly_8_canonical_nodes"] += 1; continue
        g = g.set_index("Node").loc[NODES]
        P = g[["C", "K", "S", "A"]].to_numpy(float)
        if not np.isfinite(P).all() or (g.A <= 0).any() or (g.C <= 0).any() or (g.S < 0).any():
            excl["nonfinite_or_A_C_le_0_or_S_lt_0"] += 1; continue
        C, K, S, A = P.T
        gi, mi = A * C, K - S
        V = C + K + 0.5 * A - S
        if np.ptp(gi) == 0 or np.ptp(mi) == 0:
            excl["constant_g_or_m"] += 1; continue
        rows.append(dict(Society=soc, Year=int(yr), V_mean=V.mean(), V_min=V.min(), V_sd=V.std(ddof=1),
                         m_mean=mi.mean(), S_mean=S.mean(), Omega=np.corrcoef(gi, mi)[0, 1],
                         g=gi.tolist(), m=mi.tolist(), sig=tuple(np.round(P.ravel(), 6)),
                         rescore_flag=(soc, yr) in rescore_sy))
    f = pd.DataFrame(rows).sort_values(["Society", "Year"]).reset_index(drop=True)
    # plateau: identical 32 primitives to the society's previous available year
    f["plateau"] = f.groupby("Society").sig.transform(lambda s: s.eq(s.shift()))
    log["cams"] = {"society_years_in_file": int(n0), "eligible_society_years": int(len(f)), "exclusions": excl,
                   "plateau_prevalence": float(f.plateau.mean())}
    return f


def build_vdem(root):
    v = pd.read_csv(os.path.join(root, VDEM))
    v = v.dropna(subset=[OUTCOME])
    v["year"] = v.year.astype(int)
    if v.duplicated(["country_text_id", "year"]).any():
        raise SystemExit("duplicate V-Dem country-years")
    return v.set_index(["country_text_id", "year"])[OUTCOME], v


def join(f, vser, vfull, log):
    names = dict(zip(vfull.country_name, vfull.country_text_id))
    conc, att = {}, []
    for soc in sorted(f.Society.unique()):
        if soc in EXCLUDED_SOCIETIES:
            att.append(dict(Society=soc, code=None, reason=EXCLUDED_SOCIETIES[soc])); continue
        code = ALIAS.get(soc, names.get(soc))
        if code is None:
            att.append(dict(Society=soc, code=None, reason="no V-Dem unit")); continue
        conc[soc] = code
    out = []
    for r in f.itertuples(index=False):
        code = conc.get(r.Society)
        if code is None:
            continue
        t = r.Year
        try:
            a, b, c = (vser.loc[(code, t + k)] for k in (-HORIZON, 0, HORIZON))
        except KeyError:
            continue
        rr = r._asdict(); rr.update(code=code, vdem_tm3=a, vdem_t=b, vdem_tp3=c,
                                    vdem_trail=b - a, y=c - b, y_rev=a - b, vdem_fwd=c - b)
        out.append(rr)
    j = pd.DataFrame(out).reset_index(drop=True)
    per = (f.groupby("Society").size().rename("cams_eligible").to_frame()
           .join(j.groupby("Society").size().rename("joined")).fillna(0).astype(int))
    per["code"] = [conc.get(s) for s in per.index]
    log["join"] = {"concordance": conc, "excluded": att, "joined_society_years": int(len(j)),
                   "joined_societies": int(j.Society.nunique()), "per_society": per.reset_index().to_dict("records")}
    return j


# ---------------------------------------------------------------- MODELS
def ols_fit(X, y):
    keep = X.std(axis=0, ddof=0) > 0
    mu, sd = X[:, keep].mean(0), X[:, keep].std(0, ddof=0)
    Z = np.column_stack([np.ones(len(X)), (X[:, keep] - mu) / sd])
    beta = np.linalg.lstsq(Z, y, rcond=None)[0]
    return keep, mu, sd, beta


def ols_pred(model, X):
    keep, mu, sd, beta = model
    return np.column_stack([np.ones(len(X)), (X[:, keep] - mu) / sd]) @ beta


def loso(df, cols, ycol="y"):
    X, y, soc = df[cols].to_numpy(float), df[ycol].to_numpy(float), df.Society.to_numpy()
    pred = np.empty(len(df)); dropped = 0
    for s in np.unique(soc):
        te = soc == s
        m = ols_fit(X[~te], y[~te]); dropped += int((~m[0]).sum())
        pred[te] = ols_pred(m, X[te])
    return pred, dropped


def summarise(df, err):
    ae = np.abs(err)
    return dict(MAE=float(ae.mean()), RMSE=float(np.sqrt((err ** 2).mean())),
                MAE_equal_society=float(pd.Series(ae).groupby(df.Society.to_numpy()).mean().mean()))


def omega_from(g, m):
    g, m = np.asarray(g), np.asarray(m)
    gc, mc = g - g.mean(1, keepdims=True), m - m.mean(1, keepdims=True)
    return (gc * mc).sum(1) / np.sqrt((gc ** 2).sum(1) * (mc ** 2).sum(1))


def run_models(df, ycol="y", base=("vdem_t", "vdem_trail")):
    res, preds = {}, {}
    for k, cols in MODELS.items():
        cols = list(base) + cols[2:]
        p, dr = loso(df, cols, ycol)
        preds[k] = p
        res[k] = summarise(df, df[ycol].to_numpy() - p); res[k]["dropped_constant_predictor_fits"] = dr
    return res, preds


def rel(a, b):
    return float("nan") if a == 0 else (a - b) / a


def main(root, out):
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(SEED)
    log = {"seed": SEED, "generator": "numpy.random.default_rng (PCG64)", "numpy": np.__version__,
           "pandas": pd.__version__, "python": platform.python_version(),
           "inputs": {p: sha256(os.path.join(root, p)) for p in (JUNO, VDEM)}}
    f = build_cams(root, log)
    vser, vfull = build_vdem(root)
    df = join(f, vser, vfull, log)
    n_soc, n_obs = df.Society.nunique(), len(df)
    log["feasibility"] = {"societies": int(n_soc), "observations": int(n_obs),
                          "gate_met": bool(n_soc >= 20 and n_obs >= 200)}
    if not log["feasibility"]["gate_met"]:
        log["decision"] = "INCONCLUSIVE (feasibility gate)"
        json.dump(log, open(os.path.join(out, "results.json"), "w"), indent=2, default=str); return

    res, preds = run_models(df)
    y = df.y.to_numpy()
    e3, e4 = np.abs(y - preds["M3"]), np.abs(y - preds["M4"])
    mae3, mae4 = e3.mean(), e4.mean()
    obs_rel = rel(mae3, mae4)

    # cluster bootstrap of held-out paired errors
    socs = df.Society.to_numpy(); us = np.unique(socs)
    idx = {s: np.flatnonzero(socs == s) for s in us}
    boots = np.empty(N_BOOT)
    for b in range(N_BOOT):
        pick = np.concatenate([idx[s] for s in rng.choice(us, size=len(us), replace=True)])
        boots[b] = rel(e3[pick].mean(), e4[pick].mean())
    ci = np.percentile(boots, [2.5, 97.5])

    # pairing permutation null: one fixed node permutation per society per replicate
    G, M = np.array(df.g.tolist()), np.array(df.m.tolist())
    cols4 = MODELS["M4"]
    null = np.empty(N_PERM)
    for r in range(N_PERM):
        Gp = G.copy()
        for s in us:
            Gp[idx[s]] = G[idx[s]][:, rng.permutation(8)]
        dp = df.copy(); dp["Omega"] = omega_from(Gp, M)
        p4, _ = loso(dp, cols4)
        null[r] = rel(mae3, np.abs(y - p4).mean())
    p_perm = (1 + int((null >= obs_rel).sum())) / (1 + N_PERM)

    # coefficient signs (full-sample fit, standardised) and per-fold Omega sign
    full = ols_fit(df[cols4].to_numpy(float), y)
    coefs = dict(zip(["intercept"] + [c for c, k in zip(cols4, full[0]) if k], full[3].tolist()))
    fold_signs = []
    X4 = df[cols4].to_numpy(float)
    for s in us:
        m = ols_fit(X4[socs != s], y[socs != s]); fold_signs.append(float(np.sign(m[3][-1])))
    rank = sorted(res, key=lambda k: res[k]["MAE"])

    if not np.isfinite(obs_rel):
        decision = "INCONCLUSIVE (baseline MAE zero)"
    elif obs_rel <= 0:
        decision = "FAIL"
    elif obs_rel >= 0.05 and ci[0] > 0 and p_perm < 0.05:
        decision = "PASS"
    else:
        decision = "PARTIAL"

    # ---------------- diagnostics and sensitivities (not used for the decision)
    sens = {}
    rv, _ = run_models(df, "y_rev", base=("vdem_t", "vdem_fwd"))
    sens["reverse_time_placebo"] = {k: v["MAE"] for k, v in rv.items()} | {
        "rel_improvement_M4_vs_M3": rel(rv["M3"]["MAE"], rv["M4"]["MAE"])}
    for name, mask in {"t_before_1946": df.Year < 1946, "t_1946_on": df.Year >= 1946,
                       "exclude_rescore_flagged": ~df.rescore_flag,
                       "exclude_plateau_years": ~df.plateau,
                       "every_third_year": (df.Year % 3 == 0)}.items():
        sub = df[mask].reset_index(drop=True)
        if sub.Society.nunique() < 3:
            sens[name] = "too few societies"; continue
        r, _ = run_models(sub)
        sens[name] = {"n": int(len(sub)), "societies": int(sub.Society.nunique()),
                      "MAE_M3": r["M3"]["MAE"], "MAE_M4": r["M4"]["MAE"],
                      "rel_improvement": rel(r["M3"]["MAE"], r["M4"]["MAE"])}
    sens["spearman_Omega_vs_V_mean"] = float(df.Omega.rank().corr(df.V_mean.rank()))
    sens["spearman_Omega_vs_y"] = float(df.Omega.rank().corr(df.y.rank()))
    sens["Omega_quantiles"] = df.Omega.quantile([0, .05, .25, .5, .75, .95, 1]).round(4).to_dict()

    log["results"] = {
        "models": res, "rank_by_MAE": rank,
        "primary": {"MAE_M3": float(mae3), "MAE_M4": float(mae4), "relative_improvement": obs_rel,
                    "bootstrap_95CI": ci.tolist(), "bootstrap_n": N_BOOT,
                    "permutation_p": p_perm, "permutation_n": N_PERM,
                    "permutation_null_quantiles": np.percentile(null, [5, 50, 95, 99]).tolist()},
        "secondary": {"rel_improvement_equal_society_MAE": rel(res["M3"]["MAE_equal_society"], res["M4"]["MAE_equal_society"]),
                      "rel_improvement_RMSE": rel(res["M3"]["RMSE"], res["M4"]["RMSE"])},
        "M4_full_sample_standardised_coefficients": coefs,
        "Omega_coefficient_sign_across_folds": {"positive": fold_signs.count(1.0), "negative": fold_signs.count(-1.0)},
        "sensitivities_and_diagnostics": sens}
    log["decision"] = decision
    json.dump(log, open(os.path.join(out, "results.json"), "w"), indent=2, default=str)
    keep = ["Society", "code", "Year", "V_mean", "V_min", "V_sd", "m_mean", "S_mean", "Omega", "plateau",
            "rescore_flag", "vdem_tm3", "vdem_t", "vdem_tp3", "vdem_trail", "y"]
    o = df[keep].copy()
    for k in MODELS:
        o["pred_" + k] = preds[k]
    o.to_csv(os.path.join(out, "fold_predictions.csv"), index=False)
    pd.DataFrame({"boot_rel_improvement": boots}).to_csv(os.path.join(out, "bootstrap.csv"), index=False)
    pd.DataFrame({"perm_rel_improvement": null}).to_csv(os.path.join(out, "permutation_null.csv"), index=False)
    print(json.dumps({"decision": decision, **log["results"]["primary"], "feasibility": log["feasibility"]}, indent=2))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
