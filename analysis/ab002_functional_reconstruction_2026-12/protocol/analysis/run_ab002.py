#!/usr/bin/env python3
"""AB-002 functional reconstruction. Frozen analysis script.

Can the hidden decade of one Paladin be reconstructed from its own earlier
biography and from the other seven Paladins of its society?

Usage:
  python3 run_ab002.py --panel PANEL_ENS.csv --out RESULTS_DIR [--seeds 200]
  python3 run_ab002.py --synthetic --out DIR --seeds 5      (pre-freeze test only)

Models (all ridge regressions, one per target Paladin, separate weight per input):
  M1 Biography     own anchor level, own drift from pre-block mean, horizon, horizon x drift
  M2 Collective    M1 + mean change of the other seven since the anchor
  M3 Architecture  M1 + each of the other seven changes, in fixed named slots
  M4 Foreign       M1 + the same seven named changes taken from another society
                   (cyclic donor offsets k = 1..9, MSE averaged over the nine)
  M5 Anonymous     M1 + the correct seven changes with slot identities permuted
                   at random for every society-block (MSE averaged over seeds)
  M0 Persistence   descriptive only: hidden values equal the anchor value
"""
import argparse, json, os, sys, hashlib
import numpy as np
import pandas as pd

NODES = ["Helm", "Shield", "Lore", "Stewards", "Craft", "Hands", "Archive", "Flow"]
YEAR0, NYEARS = 1976, 51
BLOCK_ANCHORS = [0, 10, 20, 30, 40]          # 1976, 1986, 1996, 2006, 2016
BLOCK_LEN = 10                                # hidden years anchor+1 .. anchor+10
ALPHAS = np.logspace(-3, 3, 13)
MASTER_SEED = 20261229
CRISIS_DROP = -1.0                            # V_mean year-on-year change <= -1.0


# ---------------------------------------------------------------- data
def load_panel(path):
    d = pd.read_csv(path)
    d = d[~d["Society"].astype(str).str.startswith("#")]
    socs = list(dict.fromkeys(d["Society"]))
    V = np.full((len(socs), NYEARS, 8), np.nan)
    for i, s in enumerate(socs):
        ds = d[d["Society"] == s]
        for j, n in enumerate(NODES):
            dn = ds[ds["Node"] == n].sort_values("Year")
            v = (dn["Coherence"] + dn["Capacity"] - dn["Stress"] + 0.5 * dn["Abstraction"]).to_numpy(float)
            yrs = dn["Year"].to_numpy(int) - YEAR0
            V[i, yrs, j] = v
    assert not np.isnan(V).any(), "panel has gaps"
    return socs, V


def synthetic_panel(seed=1, null=False):
    """Pre-freeze test data. null=True: one common shock with equal loadings and no
    named couplings, so functional identity carries no information (M3 should not beat M5)."""
    rng = np.random.default_rng(seed)
    S = 10
    common = np.cumsum(rng.normal(0, 0.6, (S, NYEARS)), axis=1)
    load = np.full(8, 0.7) if null else rng.uniform(0.3, 1.0, 8)
    idio = np.cumsum(rng.normal(0, 0.5, (S, NYEARS, 8)), axis=1)
    V = 8 + common[:, :, None] * load[None, None, :] + idio
    if not null:
        V[:, :, 1] += 0.5 * idio[:, :, 0]         # a named coupling Helm -> Shield
    return [f"Syn{i}" for i in range(S)], V


# ---------------------------------------------------------------- design rows
def cells(nsoc, drop_years=()):
    """All hidden cells: (society, block, year index, horizon)."""
    out = []
    for s in range(nsoc):
        for b, a in enumerate(BLOCK_ANCHORS):
            for h in range(1, BLOCK_LEN + 1):
                t = a + h
                if t >= NYEARS or (YEAR0 + t) in drop_years:
                    continue
                out.append((s, b, t, h))
    return np.array(out, dtype=int)


def own_features(V, C, p):
    s, b, t, h = C.T
    a = np.array(BLOCK_ANCHORS)[b]
    Va = V[s, a, p]
    pre = np.array([V[si, :ai + 1, p].mean() for si, ai in zip(s, a)])
    dev = Va - pre
    X = np.column_stack([h, Va, dev, h * dev]).astype(float)
    y = V[s, t, p] - Va
    return X, y, Va


def others_delta(V, C, p, src=None):
    """Seven changes since anchor of the other Paladins, columns in canonical order.
    src: array of source society per row (default: own society)."""
    s, b, t, h = C.T
    if src is None:
        src = s
    a = np.array(BLOCK_ANCHORS)[b]
    q = [j for j in range(8) if j != p]
    return V[src[:, None], t[:, None], np.array(q)[None, :]] - V[src[:, None], a[:, None], np.array(q)[None, :]]


def design(model, V, C, p, donor_k=None, perm=None, nsoc=None):
    Xo, y, Va = own_features(V, C, p)
    if model == "M1":
        X = Xo
    elif model == "M2":
        X = np.column_stack([Xo, others_delta(V, C, p).mean(axis=1)])
    elif model == "M3":
        X = np.column_stack([Xo, others_delta(V, C, p)])
    elif model == "M4":
        src = (C[:, 0] + donor_k) % nsoc
        X = np.column_stack([Xo, others_delta(V, C, p, src=src)])
    elif model == "M5":
        D = others_delta(V, C, p)
        idx = perm[C[:, 0], C[:, 1]]                  # (rows, 7) permutation per society-block
        D = np.take_along_axis(D, idx, axis=1)
        X = np.column_stack([Xo, D])
    else:
        raise ValueError(model)
    return X, y, Va


# ---------------------------------------------------------------- ridge
def ridge_path(Xtr, ytr, Xte, alphas):
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd == 0] = 1.0
    Z, Zt = (Xtr - mu) / sd, (Xte - mu) / sd
    ym = ytr.mean()
    U, sv, Vt = np.linalg.svd(Z, full_matrices=False)
    Uy = U.T @ (ytr - ym)
    preds = []
    for al in alphas:
        beta = Vt.T @ (sv / (sv ** 2 + al) * Uy)
        preds.append(ym + Zt @ beta)
    return np.array(preds)


def fit_predict(X, y, groups, train, test, alphas):
    """Choose alpha by grouped inner CV on the training rows only, then refit."""
    if len(alphas) == 1:
        return ridge_path(X[train], y[train], X[test], alphas)[0], alphas[0]
    g = groups[train]
    Xtr, ytr = X[train], y[train]
    sse = np.zeros(len(alphas))
    for gv in np.unique(g):
        itr, iva = g != gv, g == gv
        P = ridge_path(Xtr[itr], ytr[itr], Xtr[iva], alphas)
        sse += ((P - ytr[iva][None, :]) ** 2).sum(1)
    al = alphas[int(np.argmin(sse))]
    return ridge_path(Xtr, ytr, X[test], [al])[0], al


# ---------------------------------------------------------------- one configuration
def run_config(V, socs, cv="LOSO", nseeds=200, drop_years=(), alphas=ALPHAS, seed=MASTER_SEED):
    nsoc = V.shape[0]
    C = cells(nsoc, drop_years)
    rng = np.random.default_rng(seed)
    perms = np.array([[[rng.permutation(7) for _ in BLOCK_ANCHORS] for _ in range(nsoc)]
                      for _ in range(nseeds)])                     # (seeds, soc, block, 7)
    if cv == "LOSO":
        folds = [C[:, 0] == s for s in range(nsoc)]
        groups = C[:, 0]
    else:  # LOBO
        folds = [C[:, 1] == b for b in range(len(BLOCK_ANCHORS))]
        groups = C[:, 1]
    rows = []
    for p in range(8):
        res = {m: np.full(len(C), np.nan) for m in ["M0", "M1", "M2", "M3"]}
        se4 = np.zeros(len(C)); pr4 = np.zeros(len(C))
        se5 = np.zeros(len(C)); pr5 = np.zeros(len(C))
        yfull = V[C[:, 0], C[:, 2], p]
        D = {m: design(m, V, C, p) for m in ["M1", "M2", "M3"]}
        D4 = [design("M4", V, C, p, donor_k=k, nsoc=nsoc) for k in range(1, nsoc)]
        D5 = [design("M5", V, C, p, perm=perms[r]) for r in range(nseeds)]
        for f in folds:
            tr, te = ~f, f
            for m in ["M1", "M2", "M3"]:
                X, y, Va = D[m]
                pred, _ = fit_predict(X, y, groups, tr, te, alphas)
                res[m][te] = Va[te] + pred
            res["M0"][te] = D["M1"][2][te]
            for X, y, Va in D4:
                pred, _ = fit_predict(X, y, groups, tr, te, alphas)
                ph = Va[te] + pred
                se4[te] += (ph - yfull[te]) ** 2 / len(D4)
                pr4[te] += ph / len(D4)
            for X, y, Va in D5:
                pred, _ = fit_predict(X, y, groups, tr, te, alphas)
                ph = Va[te] + pred
                se5[te] += (ph - yfull[te]) ** 2 / nseeds
                pr5[te] += ph / nseeds
        for i, (s, b, t, h) in enumerate(C):
            base = dict(Society=socs[s], Block=b + 1, Year=YEAR0 + t, Horizon=h, Paladin=NODES[p],
                        Actual=yfull[i])
            for m in ["M0", "M1", "M2", "M3"]:
                rows.append({**base, "Model": m, "Pred": res[m][i], "SqErr": (res[m][i] - yfull[i]) ** 2})
            rows.append({**base, "Model": "M4", "Pred": pr4[i], "SqErr": se4[i]})
            rows.append({**base, "Model": "M5", "Pred": pr5[i], "SqErr": se5[i]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- statistics
def signflip_p(d):
    d = np.asarray(d, float)
    n = len(d)
    signs = np.array(np.meshgrid(*[[-1, 1]] * n)).reshape(n, -1).T
    obs = d.mean()
    null = (signs * d).mean(1)
    return float((null >= obs - 1e-12).mean())


def boot_ci(d, B=10000, seed=MASTER_SEED):
    rng = np.random.default_rng(seed)
    d = np.asarray(d, float)
    m = d[rng.integers(0, len(d), (B, len(d)))].mean(1)
    return np.percentile(m, [2.5, 97.5])


def society_mse(df):
    return df.groupby(["Society", "Model"])["SqErr"].mean().unstack()


def comparisons(df, label):
    M = society_mse(df)
    pairs = [("M1", "M2", "H1 M2 beats M1"), ("M2", "M3", "H2 M3 beats M2"),
             ("M4", "M3", "H3 M3 beats M4"), ("M5", "M3", "H4 M3 beats M5"),
             ("M1", "M3", "H5 M3 beats M1"), ("M0", "M1", "desc M1 beats M0"),
             ("M5", "M2", "desc M2 vs M5"), ("M4", "M2", "desc M2 vs M4")]
    out = []
    for worse, better, name in pairs:
        d = np.log(M[worse]) - np.log(M[better])
        lo, hi = boot_ci(d)
        out.append(dict(Config=label, Test=name, Comparator=worse, Model=better,
                        RMSE_comparator=float(np.sqrt(M[worse].mean())),
                        RMSE_model=float(np.sqrt(M[better].mean())),
                        mean_log_MSE_ratio=float(d.mean()),
                        RMSE_reduction_pct=float(100 * (1 - np.exp(-d.mean() / 2))),
                        CI95_low_pct=float(100 * (1 - np.exp(-lo / 2))),
                        CI95_high_pct=float(100 * (1 - np.exp(-hi / 2))),
                        societies_won=int((d > 0).sum()), n_societies=len(d),
                        p_signflip_one_sided=signflip_p(d)))
    return pd.DataFrame(out), M


def gaussian_multi_information(V):
    """Total correlation of year-to-year changes of the eight Paladins, Gaussian estimate."""
    out = []
    for s in range(V.shape[0]):
        D = np.diff(V[s], axis=0)
        R = np.corrcoef(D.T)
        sign, ld = np.linalg.slogdet(R)
        Rinv = np.linalg.inv(R)
        smc = 1 - 1 / np.diag(Rinv)
        out.append(dict(TC_nats=float(-0.5 * ld), mean_SMC=float(smc.mean()),
                        **{f"SMC_{n}": float(x) for n, x in zip(NODES, smc)}))
    return out


def spearman(a, b):
    ra, rb = pd.Series(a).rank(), pd.Series(b).rank()
    return float(np.corrcoef(ra, rb)[0, 1])


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, default=200)
    ap.add_argument("--sens-seeds", type=int, default=50)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--synthetic-null", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.synthetic or a.synthetic_null:
        socs, V = synthetic_panel(null=a.synthetic_null)
    else:
        socs, V = load_panel(a.panel)

    meta = dict(script_sha256=hashlib.sha256(open(__file__, "rb").read()).hexdigest(),
                panel=a.panel, synthetic=a.synthetic, seeds=a.seeds, sens_seeds=a.sens_seeds,
                master_seed=MASTER_SEED, alphas=ALPHAS.tolist(), societies=socs,
                blocks=[f"{YEAR0 + x + 1}-{YEAR0 + x + BLOCK_LEN}" for x in BLOCK_ANCHORS])
    if a.panel:
        meta["panel_sha256"] = hashlib.sha256(open(a.panel, "rb").read()).hexdigest()

    # primary
    main_df = run_config(V, socs, "LOSO", a.seeds)
    main_df.to_csv(os.path.join(a.out, "predictions_main_LOSO.csv.gz"), index=False)
    allcomp, M = comparisons(main_df, "main_LOSO")
    M.to_csv(os.path.join(a.out, "society_mse_main.csv"))

    # sensitivities
    sens = {}
    keep = [i for i, s in enumerate(socs) if s not in ("Russia", "USA")]
    sens["no_RussiaUSA"] = run_config(V[keep], [socs[i] for i in keep], "LOSO", a.sens_seeds)
    sens["no_2026"] = run_config(V, socs, "LOSO", a.sens_seeds, drop_years=(2026,))
    sens["LOBO"] = run_config(V, socs, "LOBO", a.sens_seeds)
    sens["OLS"] = run_config(V, socs, "LOSO", a.sens_seeds, alphas=np.array([1e-8]))
    for k, d in sens.items():
        c, _ = comparisons(d, k)
        allcomp = pd.concat([allcomp, c])
    allcomp.to_csv(os.path.join(a.out, "comparisons.csv"), index=False)

    # primary decision: intersection-union over H2, H3, H4, H5 at 0.05
    prim = allcomp[(allcomp.Config == "main_LOSO") & allcomp.Test.str.startswith(("H2", "H3", "H4", "H5"))]
    decision = bool((prim.p_signflip_one_sided <= 0.05).all())

    # per Paladin
    pal = main_df.groupby(["Paladin", "Model"])["SqErr"].mean().unstack()
    palsoc = main_df.groupby(["Paladin", "Society", "Model"])["SqErr"].mean().unstack()
    prows = []
    for n in NODES:
        ps = palsoc.loc[n]
        d35 = np.log(ps["M5"]) - np.log(ps["M3"])
        d31 = np.log(ps["M1"]) - np.log(ps["M3"])
        prows.append(dict(Paladin=n, RMSE_M1=np.sqrt(pal.loc[n, "M1"]), RMSE_M2=np.sqrt(pal.loc[n, "M2"]),
                          RMSE_M3=np.sqrt(pal.loc[n, "M3"]), RMSE_M4=np.sqrt(pal.loc[n, "M4"]),
                          RMSE_M5=np.sqrt(pal.loc[n, "M5"]),
                          skill_M3_vs_M1=1 - pal.loc[n, "M3"] / pal.loc[n, "M1"],
                          skill_M3_vs_M5=1 - pal.loc[n, "M3"] / pal.loc[n, "M5"],
                          societies_M3_beats_M5=int((d35 > 0).sum()),
                          p_M3_vs_M5=signflip_p(d35),
                          societies_M3_beats_M1=int((d31 > 0).sum())))
    pd.DataFrame(prows).to_csv(os.path.join(a.out, "per_paladin.csv"), index=False)

    # per society integration, multi-information
    mi = gaussian_multi_information(V)
    srows = []
    for i, s in enumerate(socs):
        srows.append(dict(Society=s, RMSE_M1=np.sqrt(M.loc[s, "M1"]), RMSE_M3=np.sqrt(M.loc[s, "M3"]),
                          RMSE_M5=np.sqrt(M.loc[s, "M5"]),
                          integration_skill_M3_vs_M1=1 - M.loc[s, "M3"] / M.loc[s, "M1"],
                          architecture_skill_M3_vs_M5=1 - M.loc[s, "M3"] / M.loc[s, "M5"], **mi[i]))
    sdf = pd.DataFrame(srows)
    sdf.to_csv(os.path.join(a.out, "per_society_integration.csv"), index=False)
    rho_tc = spearman(sdf.integration_skill_M3_vs_M1, sdf.TC_nats)
    rho_smc = spearman(sdf.integration_skill_M3_vs_M1, sdf.mean_SMC)

    # crisis years
    Vm = V.mean(2)
    crisis = {(socs[s], YEAR0 + t): bool(Vm[s, t] - Vm[s, t - 1] <= CRISIS_DROP)
              for s in range(len(socs)) for t in range(1, NYEARS)}
    main_df["Crisis"] = [crisis[(s, y)] for s, y in zip(main_df.Society, main_df.Year)]
    cr = main_df.groupby(["Society", "Crisis", "Model"])["SqErr"].mean().unstack()
    crows = []
    for s in socs:
        if (s, True) not in cr.index:
            crows.append(dict(Society=s, crisis_years=0)); continue
        c, n = cr.loc[(s, True)], cr.loc[(s, False)]
        crows.append(dict(Society=s, crisis_years=int(sum(crisis[(s, y)] for y in range(1977, 2027))),
                          RMSE_M3_crisis=np.sqrt(c["M3"]), RMSE_M3_calm=np.sqrt(n["M3"]),
                          skill_M3_vs_M1_crisis=1 - c["M3"] / c["M1"], skill_M3_vs_M1_calm=1 - n["M3"] / n["M1"],
                          skill_M3_vs_M5_crisis=1 - c["M3"] / c["M5"], skill_M3_vs_M5_calm=1 - n["M3"] / n["M5"]))
    cdf = pd.DataFrame(crows)
    cdf.to_csv(os.path.join(a.out, "crisis.csv"), index=False)
    cc = cdf.dropna()
    crisis_summary = dict(
        societies_with_crisis_years=int(len(cc)),
        p_skill_vs_M1_higher_in_crisis=signflip_p(cc.skill_M3_vs_M1_crisis - cc.skill_M3_vs_M1_calm) if len(cc) else None,
        p_skill_vs_M5_higher_in_crisis=signflip_p(cc.skill_M3_vs_M5_crisis - cc.skill_M3_vs_M5_calm) if len(cc) else None,
        n_higher_vs_M1=int((cc.skill_M3_vs_M1_crisis > cc.skill_M3_vs_M1_calm).sum()),
        n_higher_vs_M5=int((cc.skill_M3_vs_M5_crisis > cc.skill_M3_vs_M5_calm).sum()))
    pcr = main_df.groupby(["Paladin", "Crisis", "Model"])["SqErr"].mean().unstack()
    pcrows = [dict(Paladin=n, skill_M3_vs_M1_crisis=1 - pcr.loc[(n, True), "M3"] / pcr.loc[(n, True), "M1"],
                   skill_M3_vs_M1_calm=1 - pcr.loc[(n, False), "M3"] / pcr.loc[(n, False), "M1"])
              for n in NODES]
    pd.DataFrame(pcrows).to_csv(os.path.join(a.out, "crisis_by_paladin.csv"), index=False)

    # per block (descriptive)
    blk = main_df.groupby(["Block", "Model"])["SqErr"].mean().unstack().pipe(np.sqrt)
    blk.to_csv(os.path.join(a.out, "rmse_by_block.csv"))

    summary = dict(meta=meta, primary_decision_M3_beats_all_four=decision,
                   primary=prim.to_dict("records"),
                   spearman_integration_vs_TC=rho_tc, spearman_integration_vs_meanSMC=rho_smc,
                   crisis=crisis_summary)
    json.dump(summary, open(os.path.join(a.out, "ab002_results.json"), "w"), indent=2, default=float)
    print(allcomp.to_string(index=False))
    print(json.dumps(summary, indent=2, default=float)[:3000])


if __name__ == "__main__":
    main()
