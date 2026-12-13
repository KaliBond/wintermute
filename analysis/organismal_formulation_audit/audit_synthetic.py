#!/usr/bin/env python3
"""Audit of the synthetic instrument in the 'organismal formulation' package.

Mirrors synthetic_generator.py / verify_and_figures.py exactly (asserted
against the shipped .npy), then runs the checks the paper did not:

 T1  residual identity on arbitrary random numbers (is it a tautology?)
 T2  symmetric cumulant decomposition of the residual
 T3  what drives the 0.9998 correlation (pooled vs per-step vs differenced)
 T4  softmin-vs-mean comparison: shipped (seed 7 vs 42) vs same-seed
 T5  gating demo: what the shipped code actually stresses and measures,
     plus a corrected one-sub-node, onset-at-t=40 counterfactual test
 T6  sign-stability 0.95 against nulls; sign(sigma) == sign(K-S)
 T7  heterogeneity sweep: residual vs within-child A~margin correlation

Usage: python3 -I audit_synthetic.py <dir-with-shipped-npy> <out.json>
"""
import sys, json
import numpy as np

N, T = 8, 120
NOISE, MR, COUP, DRIFT = 0.15, 0.08, 0.12, 0.02


def sigma(A, C, K, S):
    return A * C * (K - S)


def init_state(rng, bias=0.0):
    base = 5.5 + bias
    return dict(A=rng.normal(base, 1.2, N), C=rng.normal(base, 1.2, N),
                K=rng.normal(base + 0.5, 1.0, N), S=rng.normal(base - 0.3, 1.0, N))


def step(st, rng, drift=DRIFT):
    A, C, K, S = st["A"], st["C"], st["K"], st["S"]
    mA, mC, mK, mS = A.mean(), C.mean(), K.mean(), S.mean()
    A2 = A + MR * (mA - A) + COUP * (mC - C) * 0.3 + rng.normal(0, NOISE, N)
    C2 = C + MR * (mC - C) + COUP * (mA - A) * 0.3 + rng.normal(0, NOISE, N)
    K2 = K + MR * (mK - K) * 0.7 + rng.normal(0, NOISE * 0.8, N)
    S2 = S + MR * (mS - S) * 0.5 + drift + rng.normal(0, NOISE * 0.8, N)
    cl = lambda x: np.clip(x, 1.0, 10.0)
    return dict(A=cl(A2), C=cl(C2), K=cl(K2), S=cl(S2))


def softmin_margin(K, S, tau=1.5):
    m = K - S
    w = np.exp(-m / tau); w /= w.sum()
    return float(np.sum(w * m))


def realise(ch, r_type):
    A, C, K, S = ch["A"], ch["C"], ch["K"], ch["S"]
    if r_type == "mean":
        return A.mean(), C.mean(), K.mean(), S.mean()
    return A.mean(), C.mean(), K.mean(), K.mean() - softmin_margin(K, S)


def run(rng, r_type="mean", drift=DRIFT, shock=None, steps=T):
    """shock: None or dict(system=i, subnode=j or None, onset=t0, mag=x).
    subnode=None stresses every sub-node of system i (what the shipped code does)."""
    kids = [init_state(rng, bias=rng.normal(0, 0.4)) for _ in range(N)]
    P, M, PR = [], [], []
    for t in range(steps):
        for i in range(N):
            kids[i] = step(kids[i], rng, drift)
            if shock and i == shock["system"] and t >= shock["onset"]:
                S = kids[i]["S"].copy()
                if shock["subnode"] is None:
                    S = S + shock["mag"]
                else:
                    S[shock["subnode"]] += shock["mag"]
                kids[i]["S"] = np.clip(S, 1.0, 10.0)
        par = np.array([realise(ch, r_type) for ch in kids])  # (8,4)
        P.append(sigma(*par.T))
        M.append(np.array([sigma(ch["A"], ch["C"], ch["K"], ch["S"]).mean() for ch in kids]))
        PR.append({k: np.stack([ch[k] for ch in kids]) for k in "ACKS"})
    return np.stack(P), np.stack(M), PR


def corr(a, b):
    return float(np.corrcoef(np.ravel(a), np.ravel(b))[0, 1])


def sign_match(P, window=10):
    sg = np.where(P > 1e-6, 1, np.where(P < -1e-6, -1, 0))
    hit = tot = 0
    for t in range(window, len(sg)):
        modal = np.sign(sg[t - window:t].sum(axis=0))
        hit += np.sum(sg[t] == modal); tot += sg.shape[1]
    return hit / tot


def main(pkg_dir, out_json):
    R = {}
    # ---- reproduce shipped main run -------------------------------------
    rng = np.random.default_rng(42)
    P, M, PR = run(rng, "mean")
    shipped = np.load(f"{pkg_dir}/parent_sigma.npy")
    assert np.array_equal(P, shipped), "mirror does not reproduce shipped parent_sigma"
    R["reproduces_shipped_parent_sigma"] = True

    # ---- T1: identity on arbitrary numbers ------------------------------
    rr = np.random.default_rng(0)
    worst = 0.0
    for _ in range(10000):
        a, c, k, s = (rr.uniform(-50, 50, 8) for _ in range(4))
        m = k - s
        lhs = a.mean() * c.mean() * m.mean() - (a * c * m).mean()
        rhs = -np.cov(a, c, bias=True)[0, 1] * m.mean() - np.cov(a * c, m, bias=True)[0, 1]
        worst = max(worst, abs(lhs - rhs) / max(1.0, abs(lhs)))
    R["T1_identity_on_random_uniform_numbers_max_rel_err"] = worst

    # ---- T2: symmetric cumulant decomposition ---------------------------
    # mean(ACM) = a c m + a Cov(C,M) + c Cov(A,M) + m Cov(A,C) + k3(A,C,M)
    terms = {"abar*Cov(C,M)": [], "cbar*Cov(A,M)": [], "mbar*Cov(A,C)": [], "kappa3": [], "resid": []}
    for t in range(T):
        A, C, K, S = (PR[t][k] for k in "ACKS")
        for i in range(N):
            a, c, m = A[i], C[i], K[i] - S[i]
            da, dc, dm = a - a.mean(), c - c.mean(), m - m.mean()
            terms["abar*Cov(C,M)"].append(a.mean() * (dc * dm).mean())
            terms["cbar*Cov(A,M)"].append(c.mean() * (da * dm).mean())
            terms["mbar*Cov(A,C)"].append(m.mean() * (da * dc).mean())
            terms["kappa3"].append((da * dc * dm).mean())
            terms["resid"].append((a * c * m).mean() - a.mean() * c.mean() * m.mean())
    tot = np.array(terms["resid"])
    parts = {k: np.array(v) for k, v in terms.items() if k != "resid"}
    R["T2_decomposition_closes_max_err"] = float(np.max(np.abs(sum(parts.values()) - tot)))
    R["T2_share_of_residual_variance"] = {
        k: float(np.cov(v, tot)[0, 1] / np.var(tot, ddof=1)) for k, v in parts.items()}
    R["T2_mean_abs_term"] = {k: float(np.mean(np.abs(v))) for k, v in parts.items()}

    # ---- T3: what drives corr 0.9998 -------------------------------------
    per_step = [corr(P[t], M[t]) for t in range(T)]
    dP, dM = np.diff(P, axis=0), np.diff(M, axis=0)
    resid = P - M
    R["T3"] = {
        "pooled_corr": corr(P, M),
        "per_step_cross_section_corr_min": float(np.min(per_step)),
        "per_step_cross_section_corr_median": float(np.median(per_step)),
        "first_difference_corr": corr(dP, dM),
        "residual_sd_over_first_difference_sd": float(np.std(resid) / np.std(dP)),
        "share_of_step_changes_where_residual_change_exceeds_10pct": float(
            np.mean(np.abs(np.diff(resid, axis=0)) > 0.1 * np.abs(dP))),
    }

    # ---- T4: softmin vs mean -----------------------------------------------
    Psm7, _, _ = run(np.random.default_rng(7), "softmin_margin")
    Psm42, _, _ = run(np.random.default_rng(42), "softmin_margin")
    R["T4"] = {
        "shipped_corr_softmin_seed7_vs_mean_seed42": corr(Psm7, P),
        "same_seed42_corr_softmin_vs_mean": corr(Psm42, P),
        "same_seed42_MAE": float(np.mean(np.abs(Psm42 - P))),
        "same_seed42_softmin_always_below_mean": bool(np.all(Psm42 <= P + 1e-9)),
        "corr_two_unrelated_mean_runs_seed42_vs_seed7": corr(run(np.random.default_rng(7), "mean")[0], P),
    }

    # ---- T5: gating demo ---------------------------------------------------
    sh_ship = dict(system=3, subnode=None, onset=0, mag=1.0)   # what shipped code does
    Pg_sm, _, PRg = run(np.random.default_rng(11), "softmin_margin", shock=sh_ship)
    Pg_mn, _, _ = run(np.random.default_rng(11), "mean", shock=sh_ship)
    P0_sm, _, _ = run(np.random.default_rng(11), "softmin_margin")
    P0_mn, _, _ = run(np.random.default_rng(11), "mean")
    S_sys3 = np.array([PRg[t]["S"][3] for t in range(T)])
    R["T5_shipped"] = {
        "reproduced_post40_delta_node2": float((Pg_sm[40:, 2] - Pg_mn[40:, 2]).mean()),
        "same_delta_with_NO_stress_at_all": float((P0_sm[40:, 2] - P0_mn[40:, 2]).mean()),
        "stressed_system_index": 3, "measured_parent_index": 2,
        "stress_onset_in_code": 0,
        "first_step_all_8_subnodes_of_system3_hit_S=10": int(np.argmax(np.all(S_sys3 >= 10.0, axis=1))),
    }
    # corrected: ONE sub-node of system 2, onset t=40, +0.05/step; counterfactual = same seed, no shock
    out = {}
    for mag in (0.05, 0.10):
        sh = dict(system=2, subnode=3, onset=40, mag=mag)
        d = {}
        for rt in ("mean", "softmin_margin"):
            effs = []
            for seed in range(100, 140):
                Ps, _, _ = run(np.random.default_rng(seed), rt, shock=sh)
                Pb, _, _ = run(np.random.default_rng(seed), rt)
                effs.append((Ps[80:, 2] - Pb[80:, 2]).mean())
            d[rt] = (float(np.mean(effs)), float(np.std(effs)))
        d["softmin_to_mean_response_ratio"] = d["softmin_margin"][0] / d["mean"][0]
        out[f"mag_{mag}"] = d
    R["T5_corrected_one_subnode_onset40_effect_t80_120_mean_sd_over_40_seeds"] = out

    # ---- T6: sign stability vs nulls ----------------------------------------
    A_par = np.array([[PR[t]["A"][i].mean() for i in range(N)] for t in range(T)])
    C_par = np.array([[PR[t]["C"][i].mean() for i in range(N)] for t in range(T)])
    Mpar = np.array([[(PR[t]["K"][i] - PR[t]["S"][i]).mean() for i in range(N)] for t in range(T)])
    nod = [run(np.random.default_rng(s), "mean", drift=0.0)[0] for s in range(200, 220)]
    rw = np.cumsum(np.random.default_rng(1).normal(0, 1, (T, N)), axis=0)  # structureless random walk
    shuf = P[np.random.default_rng(2).permutation(T)]
    R["T6"] = {
        "shipped_sign_match": sign_match(P),
        "min_A_C_in_parent": float(min(A_par.min(), C_par.min())),
        "sign_sigma_equals_sign_margin": bool(np.all(np.sign(P) == np.sign(Mpar))),
        "no_drift_runs_sign_match_mean": float(np.mean([sign_match(x) for x in nod])),
        "pure_gaussian_random_walk_sign_match": sign_match(rw),
        "time_shuffled_sigma_sign_match": sign_match(shuf),
    }

    # ---- T7: heterogeneity sweep (static, one child system) ----------------
    sweep = []
    for rho in (-0.8, -0.4, 0.0, 0.4, 0.8):
        rs, rel = [], []
        g = np.random.default_rng(3)
        for _ in range(4000):
            z1, z2 = g.normal(size=8), g.normal(size=8)
            a = np.clip(5.5 + 1.5 * z1, 1, 10)
            c = np.clip(5.5 + 1.2 * g.normal(size=8), 1, 10)
            m = 0.5 + 1.5 * (rho * z1 + np.sqrt(1 - rho ** 2) * z2)
            r = a.mean() * c.mean() * m.mean() - (a * c * m).mean()
            rs.append(r); rel.append(abs(r) / (np.abs(a * c * m).mean()))
        rs = np.array(rs)
        sweep.append(dict(rho_A_margin=rho, mean_residual=float(rs.mean()),
                          mean_abs_residual_rel_to_mean_abs_sigma=float(np.mean(rel)),
                          sign_flip_rate=None))
    # sign flips: parent sigma sign differs from mean-of-children sign
    for row in sweep:
        rho = row["rho_A_margin"]; g = np.random.default_rng(4); flips = 0
        for _ in range(4000):
            z1, z2 = g.normal(size=8), g.normal(size=8)
            a = np.clip(5.5 + 1.5 * z1, 1, 10); c = np.clip(5.5 + 1.2 * g.normal(size=8), 1, 10)
            m = 0.5 + 1.5 * (rho * z1 + np.sqrt(1 - rho ** 2) * z2)
            flips += np.sign(a.mean() * c.mean() * m.mean()) != np.sign((a * c * m).mean())
        row["sign_flip_rate"] = flips / 4000
    R["T7_heterogeneity_sweep"] = sweep

    json.dump(R, open(out_json, "w"), indent=2)
    print(json.dumps(R, indent=2))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
