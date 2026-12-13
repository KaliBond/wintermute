"""Stage 5 supplement for H1: per-run, per-provider, pairwise and exploratory nesting statistics.

Everything is computed from the raw files. Run after analysis/h1.py (the frozen pre-registered script).
Usage: python analysis/stage5_h1_runs.py --data data --out results --perms 10000 --seed 20261213

Pre-registered quantities: ARI against the key with a permutation null (key labels shuffled, group sizes
preserved, one-sided p), mixing, K, pairwise ARI between runs (below 0.20 flagged as weak consensus).
Exploratory (NOT pre-registered): homogeneity and purity of coder groups against each key, each with its own
permutation null, because they are not chance-corrected and K varies from about 10 to about 100.
"""
import argparse
import itertools
import json
import pathlib

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, homogeneity_score

from common import AGIL, CAMS_NODES, MILLER, load_assignments, load_code_map, load_items, load_key
from h1 import ARI_FLOOR, K_PARTIAL, K_PASS, MIX_FLOOR, RELIABILITY_FLOOR, coassignment, consensus_tree, cut, mixing

KEYS = {"CAMS": ("cams", "node", CAMS_NODES), "AGIL": ("agil", "agil", AGIL), "Miller": ("miller", "subsystem", MILLER)}


def codes(labels):
    return np.unique(np.asarray(labels), return_inverse=True)[1]


def stats_from_contingency(c, n):
    """c: (..., Kp, Kk) counts. Returns ARI, homogeneity, purity (arrays over leading dims)."""
    def comb2(x):
        return x * (x - 1) / 2.0
    sum_ij = comb2(c).sum(axis=(-1, -2))
    a = c.sum(axis=-1)  # cluster sizes (..., Kp)
    b = c.sum(axis=-2)  # key class sizes (..., Kk)
    sa = comb2(a).sum(axis=-1)
    sb = comb2(b).sum(axis=-1)
    tot = comb2(float(n))
    exp = sa * sb / tot
    den = 0.5 * (sa + sb) - exp
    with np.errstate(invalid="ignore", divide="ignore"):
        ari = np.where(den == 0, 1.0, (sum_ij - exp) / den)
    # homogeneity = 1 - H(key | cluster) / H(key)
    with np.errstate(invalid="ignore", divide="ignore"):
        pb = b / n
        h_key = -np.where(pb > 0, pb * np.log(pb), 0.0).sum(axis=-1)
        ratio = np.where(c > 0, c / a[..., :, None], 1.0)
        h_cond = -(np.where(c > 0, c / n * np.log(ratio), 0.0)).sum(axis=(-1, -2))
        hom = np.where(h_key == 0, 1.0, 1.0 - h_cond / h_key)
    pur = c.max(axis=-1).sum(axis=-1) / n
    return ari, hom, pur


def contingency(pred, keyperm, kp, kk):
    """pred (n,) ints; keyperm (m, n) ints. Returns (m, kp, kk) counts."""
    m, n = keyperm.shape
    idx = (np.arange(m)[:, None] * kp * kk + pred[None, :] * kk + keyperm).ravel()
    return np.bincount(idx, minlength=m * kp * kk).reshape(m, kp, kk).astype(float)


def observed_and_null(pred_labels, key_labels, perms, rng, chunk=1000):
    pred = codes(pred_labels)
    key = codes(key_labels)
    kp, kk, n = pred.max() + 1, key.max() + 1, len(pred)
    obs = [float(x[0]) for x in stats_from_contingency(contingency(pred, key[None, :], kp, kk), n)]
    nulls = [[], [], []]
    done = 0
    while done < perms:
        m = min(chunk, perms - done)
        kperm = rng.permuted(np.tile(key, (m, 1)), axis=1)
        for lst, arr in zip(nulls, stats_from_contingency(contingency(pred, kperm, kp, kk), n)):
            lst.append(arr)
        done += m
    nulls = [np.concatenate(x) for x in nulls]
    out = {}
    for name, o, nl in zip(("ari", "homogeneity", "purity"), obs, nulls):
        sd = float(nl.std(ddof=1))
        out[name] = {"obs": o, "null_mean": float(nl.mean()), "null_sd": sd, "null_p95": float(np.quantile(nl, 0.95)),
                     "p": float((1 + np.sum(nl >= o)) / (1 + perms)), "z": float((o - nl.mean()) / sd) if sd > 0 else float("nan")}
    return out


def crit_k(k):
    return "pass" if K_PASS[0] <= k <= K_PASS[1] else ("partial" if K_PARTIAL[0] <= k <= K_PARTIAL[1] else "fail")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--perms", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20261213)
    a = ap.parse_args()
    d, out = pathlib.Path(a.data), pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    items = load_items(d)
    ids = items["item_id"].tolist()
    dom = items["domain"].to_numpy()
    keys = {}
    for name, (fn, col, allowed) in KEYS.items():
        k = load_key(d, fn, col, allowed)
        keys[name] = np.array([k[i] for i in ids])
    assign = load_assignments(d, load_code_map(d))
    runs = sorted(assign["coder_run"].unique())
    prov = {r: assign.loc[assign.coder_run == r, "provider"].iloc[0] for r in runs}
    lab = {}
    for r in runs:
        g = assign[assign.coder_run == r]
        assert g["item_id"].nunique() == len(ids) == len(g), f"{r}: coverage or duplicate problem"
        m = dict(zip(g["item_id"], g["group_label"]))
        lab[r] = np.array([m[i] for i in ids])

    # per-run table
    rows = []
    for ri, r in enumerate(runs):
        mix, _ = mixing(lab[r], dom)
        sizes = pd.Series(lab[r]).value_counts()
        base = {"run": r, "provider": prov[r], "K": int(sizes.size), "criterion_C_run": crit_k(int(sizes.size)),
                "mixing": mix, "singleton_groups": int((sizes == 1).sum()), "largest_group": int(sizes.max())}
        for ki, (name, kl) in enumerate(keys.items()):
            rng = np.random.default_rng([a.seed, ri, ki])
            res = observed_and_null(lab[r], kl, a.perms, rng)
            for m_, v in res.items():
                for f, x in v.items():
                    base[f"{m_}_{name}_{f}"] = x
        rows.append(base)
        print(r, "K", base["K"], "ARI CAMS %.3f p=%.4f" % (base["ari_CAMS_obs"], base["ari_CAMS_p"]), flush=True)
    per_run = pd.DataFrame(rows)
    per_run.to_csv(out / "stage5_per_run.csv", index=False)

    # pairwise ARI between runs
    prow = []
    for r1, r2 in itertools.combinations(runs, 2):
        prow.append({"run_a": r1, "run_b": r2, "provider_a": prov[r1], "provider_b": prov[r2],
                     "same_provider": prov[r1] == prov[r2], "ari": float(adjusted_rand_score(lab[r1], lab[r2]))})
    pairs = pd.DataFrame(prow)
    pairs.to_csv(out / "stage5_pairwise_ari.csv", index=False)

    # consensus partitions (same construction as pre-registered h1.py) against each key
    cmat = coassignment(assign, ids)
    z = consensus_tree(cmat)
    cons_rows = []
    for kcut in (6, 8, 10):
        pred = cut(z, kcut)
        for ki, (name, kl) in enumerate(keys.items()):
            rng = np.random.default_rng([a.seed, 1000 + kcut, ki])
            res = observed_and_null(pred, kl, a.perms, rng)
            row = {"consensus_k": kcut, "key": name}
            for m_, v in res.items():
                for f, x in v.items():
                    row[f"{m_}_{f}"] = x
            cons_rows.append(row)
    pd.DataFrame(cons_rows).to_csv(out / "stage5_consensus_vs_keys.csv", index=False)

    # per-provider summary
    prov_rows = []
    for p in sorted(set(prov.values())):
        pr = per_run[per_run.provider == p]
        pp = pairs[(pairs.provider_a == p) & (pairs.provider_b == p)]
        row = {"provider": p, "runs": len(pr), "K_values": ";".join(str(x) for x in pr["K"]), "median_K": float(pr["K"].median()),
               "criterion_C_provider": crit_k(float(pr["K"].median())), "mean_mixing": float(pr["mixing"].mean()),
               "within_provider_mean_pairwise_ari": float(pp["ari"].mean()),
               "weak_consensus": bool(pp["ari"].mean() < RELIABILITY_FLOOR)}
        for name in keys:
            row[f"mean_ari_{name}"] = float(pr[f"ari_{name}_obs"].mean())
            row[f"min_p_{name}"] = float(pr[f"ari_{name}_p"].max())
            row[f"runs_A_pass_{name}"] = int(((pr[f"ari_{name}_p"] < 0.05) & (pr[f"ari_{name}_obs"] >= ARI_FLOOR)).sum())
            row[f"mean_homogeneity_{name}"] = float(pr[f"homogeneity_{name}_obs"].mean())
            row[f"mean_homogeneity_excess_{name}"] = float((pr[f"homogeneity_{name}_obs"] - pr[f"homogeneity_{name}_null_mean"]).mean())
            row[f"mean_purity_{name}"] = float(pr[f"purity_{name}_obs"].mean())
        prov_rows.append(row)
    pd.DataFrame(prov_rows).to_csv(out / "stage5_per_provider.csv", index=False)

    ks = per_run["K"].to_numpy()
    summary = {
        "seed": a.seed, "perms": a.perms, "n_items": len(ids), "n_runs": len(runs),
        "pooled_median_K": float(np.median(ks)), "pooled_criterion_C": crit_k(float(np.median(ks))),
        "K_min": int(ks.min()), "K_max": int(ks.max()),
        "pairwise_all_mean": float(pairs["ari"].mean()), "pairwise_all_n": int(len(pairs)),
        "pairwise_within_provider_mean": float(pairs[pairs.same_provider]["ari"].mean()),
        "pairwise_across_provider_mean": float(pairs[~pairs.same_provider]["ari"].mean()),
        "pairwise_all_weak": bool(pairs["ari"].mean() < RELIABILITY_FLOOR),
        "runs_with_criterion_A_vs_CAMS": int(((per_run["ari_CAMS_p"] < 0.05) & (per_run["ari_CAMS_obs"] >= ARI_FLOOR)).sum()),
        "runs_with_mixing_ge_floor": int((per_run["mixing"] >= MIX_FLOOR).sum()),
        "mean_run_mixing": float(per_run["mixing"].mean()),
        "pairs_below_floor": int((pairs["ari"] < RELIABILITY_FLOOR).sum()),
    }
    (out / "stage5_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
