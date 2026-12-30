"""Synthetic stress test for the CAMS mean-realisation assumption.

Reproduces the depth-two reference run and changes the parent margin map on
the same child trajectories. Requires NumPy. No historical observations.
"""
import json

import numpy as np


def child_paths(seed, steps=120):
    """Axes are time, exposed parent function, primitive (A,C,K,S), child function."""
    rng = np.random.default_rng(seed)
    state = np.empty((8, 4, 8))
    for child in state:
        centre = 5.5 + rng.normal(0, 0.4)
        child[0] = rng.normal(centre, 1.2, 8)
        child[1] = rng.normal(centre, 1.2, 8)
        child[2] = rng.normal(centre + 0.5, 1.0, 8)
        child[3] = rng.normal(centre - 0.3, 1.0, 8)
    for _ in range(steps):
        # Eight independent groups. Reversion is to each group's own mean.
        a, c, k, s = state.transpose(1, 0, 2)
        da, dc, dk, ds = (state.mean(axis=2, keepdims=True) - state).transpose(1, 0, 2)
        a += 0.08 * da + 0.12 * dc * 0.3
        c += 0.08 * dc + 0.12 * da * 0.3
        k += 0.08 * dk * 0.7
        s += 0.08 * ds * 0.5 + 0.02
        state += rng.normal(size=state.shape) * np.array([0.15, 0.15, 0.12, 0.12])[None, :, None]
        np.clip(state, 1, 10, out=state)
        yield state.copy()


def check(seed):
    a, c, k, s = np.stack(list(child_paths(seed))).transpose(2, 0, 1, 3)
    m = k - s

    def avg(x):
        return x.mean(axis=-1)

    reference = avg(a * c * m)
    # The soft minimum emphasises weak margins, temperature 1.5 score units.
    weights = np.exp(-m / 1.5)
    margins = {"mean": avg(k) - avg(s), "softmin_margin": avg(weights * m) / avg(weights)}
    rows = []
    for rule, margin in margins.items():
        parent = avg(a) * avg(c) * margin
        signs = np.sign(parent)
        votes = np.sign(np.lib.stride_tricks.sliding_window_view(signs[:-1], 10, axis=0).sum(axis=-1))
        rows.append({
            "seed": seed, "map": rule,
            "mae": float(np.abs(parent - reference).mean()),
            "correlation": float(np.corrcoef(parent.ravel(), reference.ravel())[0, 1]),
            "sign_disagreement": float((signs != np.sign(reference)).mean()),
            "ten_vote": float((signs[10:] == votes).mean()),
            "previous": float((signs[10:] == signs[9:-1]).mean()),
        })
    return rows


if __name__ == "__main__":
    runs = [row for seed in range(42, 62) for row in check(seed)]
    medians = {
        rule: {key: float(np.median([r[key] for r in runs if r["map"] == rule]))
               for key in runs[0] if key not in ("seed", "map")}
        for rule in ("mean", "softmin_margin")
    }
    print(json.dumps({"medians": medians, "runs": runs}, indent=2))
