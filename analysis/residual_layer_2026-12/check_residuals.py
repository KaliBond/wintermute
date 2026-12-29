"""Exploratory sensitivities for A6. Fit and simulate on full 1976–2026 windows."""
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from panel_paths import ens_path

NODES = "Helm Shield Lore Stewards Craft Hands Archive Flow".split()
I, J = np.triu_indices(8, 1)


def changes(country, measure):
    d = pd.read_csv(ens_path(country), comment="#", low_memory=False)
    d = d[d.Node.isin(NODES) & d.Year.between(1976, 2026)].copy()
    d["V"] = d.Coherence + d.Capacity - d.Stress + 0.5*d.Abstraction
    levels = d.pivot(index="Year", columns="Node", values=measure)
    return np.diff(levels.loc[list(range(1976, 2027)), NODES].to_numpy(), axis=0)


def residual(x, pc=0):
    z = (x - x.mean(axis=0)) / x.std(axis=0)
    _, s, vt = np.linalg.svd(z, full_matrices=False)
    w = vt[pc]
    e = z - np.outer(z @ w, w)
    return s[pc]**2 / (s @ s), np.corrcoef(e.T)[I, J].mean()


def simulate(x, factors, rng):
    """Match off-diagonal correlations, then simulate independent shocks and innovations."""
    R = np.corrcoef(x.T)
    vals, vecs = np.linalg.eigh(R)
    initial = vecs[:, -factors:] * np.sqrt(np.maximum(vals[-factors:] - 0.3, 0))

    def objective(beta):
        B = beta.reshape(8, factors)
        excess = np.maximum((B**2).sum(1) - 0.998, 0)
        return np.r_[(B @ B.T - R)[I, J], 50 * excess]

    result = least_squares(objective, initial.ravel(), max_nfev=1000)
    if not result.success:
        raise ValueError(result.message)
    B = result.x.reshape(8, factors)
    B /= np.maximum(1., np.linalg.norm(B, axis=1, keepdims=True) / np.sqrt(0.998))
    sd = np.sqrt(1 - (B**2).sum(1))
    threshold = residual(x)[1]
    count = 0
    for _ in range(10):
        y = rng.normal(size=(1000, len(x), factors)) @ B.T + rng.normal(size=(1000, len(x), 8))*sd
        z = (y - y.mean(1, keepdims=True)) / y.std(1, keepdims=True)
        r = z.transpose(0, 2, 1) @ z / len(x)
        ev, w = np.linalg.eigh(r)
        v = w[:, :, -1:]
        e = r - ev[:, -1, None, None] * (v @ v.transpose(0, 2, 1))
        scale = np.sqrt(e.diagonal(axis1=1, axis2=2))
        corr = e[:, I, J] / (scale[:, I] * scale[:, J])
        count += int((corr.mean(1) >= threshold).sum())
    return count


if __name__ == "__main__":
    de = changes("Germany", "Coherence")
    au = changes("Australia", "V")
    print("Germany, component share and residual after removing that component alone")
    for i in range(2):
        share, r = residual(de, i)
        print(f"PC{i+1}  {share:.2%}  {r:+.4f}")
    reverse = sum(residual(np.delete(de, k, axis=0))[1] < 0 for k in range(len(de)))
    print(f"Germany, negative after dropping one annual change: {reverse}/{len(de)}")
    rng = np.random.default_rng(20261230)
    for country, data, k in [("Australia", au, 1), ("Germany", de, 1), ("Germany", de, 2)]:
        print(f"{country}, {k} factor(s), at or above observed: {simulate(data, k, rng)}/10000")
