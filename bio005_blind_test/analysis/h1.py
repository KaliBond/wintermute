"""H1 (BIO-005-H1): do blind coders recover the eight functions, and do the groups cross domains?

Usage: python analysis/h1.py --data DATA_DIR --out RESULTS_DIR [--perms 10000] [--seed 1]
Writes RESULTS_DIR/h1_results.json, consensus partitions and coassignment.npy.
"""
import argparse
import itertools
import pathlib

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import squareform
from sklearn.metrics import adjusted_rand_score

from common import CAMS_NODES, DOMAINS, load_assignments, load_code_map, load_items, load_key, write_json

# Pre-registered thresholds (PREREG.md section 6). Do not change after sealing.
ARI_FLOOR = 0.20
MIX_FLOOR = 0.60
K_PASS = (7, 9)
K_PARTIAL = (6, 10)
RELIABILITY_FLOOR = 0.20


def coassignment(assign, item_ids):
    idx = {i: n for n, i in enumerate(item_ids)}
    n = len(item_ids)
    same = np.zeros((n, n))
    both = np.zeros((n, n))
    for _, g in assign.groupby("coder_run"):
        pos = np.array([idx[i] for i in g["item_id"]])
        lab = g["group_label"].to_numpy()
        present = np.zeros(n, bool)
        present[pos] = True
        both += np.outer(present, present)
        _, codes = np.unique(lab, return_inverse=True)
        onehot = np.zeros((n, codes.max() + 1))
        onehot[pos, codes] = 1
        same += onehot @ onehot.T
    with np.errstate(invalid="ignore", divide="ignore"):
        c = np.where(both > 0, same / both, 0.0)
    np.fill_diagonal(c, 1.0)
    return c


def consensus_tree(c):
    d = 1.0 - c
    np.fill_diagonal(d, 0.0)
    d = (d + d.T) / 2
    return linkage(squareform(d, checks=False), method="average")


def cut(z, k):
    return fcluster(z, k, criterion="maxclust")


def eigengap_k(c, kmax=15):
    w = np.clip(c, 0, None)
    deg = w.sum(1)
    dinv = 1 / np.sqrt(deg)
    lap = np.eye(len(w)) - dinv[:, None] * w * dinv[None, :]
    ev = np.sort(np.linalg.eigvalsh(lap))
    gaps = np.diff(ev[: kmax + 1])
    k = int(np.argmax(gaps[1:]) + 2)  # ignore the trivial first gap, k>=2
    return k, ev[: kmax + 1]


def ari_null(pred, key_codes, perms, rng):
    out = np.empty(perms)
    for p in range(perms):
        out[p] = adjusted_rand_score(rng.permutation(key_codes), pred)
    return out


def mixing(labels, domains):
    """Size-weighted normalised entropy of domain composition per cluster (1 = even thirds)."""
    df = pd.DataFrame({"c": labels, "d": domains})
    total, rows = 0.0, []
    for c, g in df.groupby("c"):
        p = g["d"].value_counts(normalize=True).reindex(DOMAINS, fill_value=0).to_numpy()
        nz = p[p > 0]
        h = float(-(nz * np.log(nz)).sum() / np.log(len(DOMAINS)))
        rows.append({"cluster": (int(c) if str(c).lstrip("-").isdigit() else str(c)), "size": len(g), "entropy": h, **{d: float(x) for d, x in zip(DOMAINS, p)}})
        total += h * len(g)
    return total / len(df), rows


def match_nodes(pred, key_labels):
    """Hungarian match of consensus clusters to CAMS nodes; per-node F1."""
    clusters = sorted(set(pred))
    m = np.zeros((len(clusters), len(CAMS_NODES)))
    for ci, c in enumerate(clusters):
        for ni, node in enumerate(CAMS_NODES):
            m[ci, ni] = np.sum((pred == c) & (key_labels == node))
    r, cidx = linear_sum_assignment(-m)
    f1 = {}
    for ri, ni in zip(r, cidx):
        tp = m[ri, ni]
        prec = tp / max(m[ri].sum(), 1)
        rec = tp / max(m[:, ni].sum(), 1)
        f1[CAMS_NODES[ni]] = {"cluster": int(clusters[ri]), "f1": float(0 if tp == 0 else 2 * prec * rec / (prec + rec))}
    for node in CAMS_NODES:
        f1.setdefault(node, {"cluster": None, "f1": 0.0})
    return f1, m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--perms", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    d, out = pathlib.Path(a.data), pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    items = load_items(d)
    ids = items["item_id"].tolist()
    key = load_key(d, "cams", "node", CAMS_NODES)
    key_labels = np.array([key[i] for i in ids])
    key_codes = np.unique(key_labels, return_inverse=True)[1]
    assign = load_assignments(d, load_code_map(d))

    c = coassignment(assign, ids)
    np.save(out / "coassignment.npy", c)
    z = consensus_tree(c)
    np.save(out / "linkage.npy", z)

    runs = sorted(assign["coder_run"].unique())
    coder_k = {r: int(assign.loc[assign.coder_run == r, "group_label"].nunique()) for r in runs}
    ks = np.array(list(coder_k.values()))
    median_k = float(np.median(ks))

    # inter-coder reliability: mean pairwise ARI on shared items
    per_run = {r: dict(zip(g["item_id"], g["group_label"])) for r, g in assign.groupby("coder_run")}
    pair_ari = []
    for r1, r2 in itertools.combinations(runs, 2):
        shared = [i for i in ids if i in per_run[r1] and i in per_run[r2]]
        pair_ari.append(adjusted_rand_score([per_run[r1][i] for i in shared], [per_run[r2][i] for i in shared]))
    reliability = float(np.mean(pair_ari)) if pair_ari else float("nan")

    # each coder against the key
    coder_vs_key = {}
    for r in runs:
        shared = [i for i in ids if i in per_run[r]]
        coder_vs_key[r] = float(adjusted_rand_score([key[i] for i in shared], [per_run[r][i] for i in shared]))

    eig_k, eigvals = eigengap_k(c)
    partitions = {}
    ari_by_k = {}
    for k in range(2, 16):
        lab = cut(z, k)
        partitions[k] = lab
        ari_by_k[k] = float(adjusted_rand_score(key_codes, lab))
    pd.DataFrame({"item_id": ids, **{f"k{k}": partitions[k] for k in (6, 8, 10)}, "domain": items["domain"]}).to_csv(
        out / "consensus_partitions.csv", index=False)

    pred8 = partitions[8]
    ari8 = ari_by_k[8]
    null = ari_null(pred8, key_codes, a.perms, rng)
    p_val = float((1 + np.sum(null >= ari8)) / (1 + a.perms))
    np.save(out / "ari_null.npy", null)

    mix8, mix_rows = mixing(pred8, items["domain"].to_numpy())
    mix_key, _ = mixing(key_labels, items["domain"].to_numpy())
    f1, match_matrix = match_nodes(pred8, key_labels)

    crit_ari = bool(p_val < 0.05 and ari8 >= ARI_FLOOR)
    crit_mix = bool(mix8 >= MIX_FLOOR)
    crit_k = "pass" if K_PASS[0] <= median_k <= K_PASS[1] else ("partial" if K_PARTIAL[0] <= median_k <= K_PARTIAL[1] else "fail")
    if not crit_ari:
        verdict = "FAIL"
    elif crit_mix and crit_k == "pass":
        verdict = "PASS"
    else:
        verdict = "PARTIAL"

    res = {
        "n_items": len(ids),
        "n_coder_runs": len(runs),
        "providers": sorted(assign["provider"].unique().tolist()),
        "coder_k": coder_k,
        "median_coder_k": median_k,
        "eigengap_k": eig_k,
        "eigenvalues": eigvals,
        "reliability_mean_pairwise_ari": reliability,
        "reliability_ok": bool(reliability >= RELIABILITY_FLOOR),
        "coder_vs_key_ari": coder_vs_key,
        "ari_by_k": ari_by_k,
        "ari_k8": ari8,
        "ari_null_mean": float(null.mean()),
        "ari_null_p95": float(np.quantile(null, 0.95)),
        "ari_p_value": p_val,
        "mixing_k8": mix8,
        "mixing_key": mix_key,
        "mixing_clusters": mix_rows,
        "node_f1": f1,
        "match_matrix": match_matrix,
        "criteria": {"ari": crit_ari, "mixing": crit_mix, "k": crit_k},
        "thresholds": {"ari_floor": ARI_FLOOR, "mix_floor": MIX_FLOOR, "k_pass": K_PASS, "k_partial": K_PARTIAL},
        "verdict": verdict,
    }
    write_json(res, out / "h1_results.json")
    print(f"H1: ARI(k=8)={ari8:.3f} (null p95 {res['ari_null_p95']:.3f}, p={p_val:.4f}); "
          f"median coder K={median_k}; eigengap K={eig_k}; mixing={mix8:.2f}; reliability={reliability:.2f}; verdict {verdict}")


if __name__ == "__main__":
    main()
