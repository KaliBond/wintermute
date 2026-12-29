"""A8. Separate the change of fit from the value of seeing each of the seven inputs."""
import importlib.util
import numpy as np
import pandas as pd
from panel_paths import AB002, DATA, TEN, ens_path

spec = importlib.util.spec_from_file_location("ab", AB002)
ab = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ab)
OTHER = ("Ethiopia Libya Tunisia Sudan Guinea Nigeria Chad DRC Kenya Morocco "
         "Ghana Senegal Greece Gambia Laos SriLanka Burma").split()


def scores(path, start, end):
    d = pd.read_csv(path, comment="#", low_memory=False)
    d = d[d.Year.between(start, end) & d.Node.isin(ab.NODES)].copy()
    d["V"] = d.Coherence + d.Capacity - d.Stress + 0.5 * d.Abstraction
    matrix = d.pivot(index="Year", columns="Node", values="V")
    result = matrix.loc[list(range(start, end + 1)), ab.NODES].to_numpy(float)
    if not np.isfinite(result).all():
        raise ValueError(f"Incomplete scores in {path}")
    return result


def predict(train, through, test, anchors):
    """Use one M3 fit for both test arrays. Only the seven input changes differ."""
    stop = through - ab.YEAR0 + 1
    train = train[:, :stop]
    cells = ab.cells(len(train))
    cells = cells[cells[:, 2] < stop]
    a, h = np.array([(a, h) for a in anchors for h in range(1, 11)]).T
    t = a + h
    result = []
    for j in range(8):
        base = test[a, j]
        dev = base - np.array([test[:k + 1, j].mean() for k in a])
        own = np.c_[h, base, dev, h * dev]
        changes = np.delete(test[t] - test[a], j, axis=1)
        mean = changes.mean(axis=1, keepdims=True)
        equal = np.repeat(mean, 7, axis=1)
        pred = {}
        for model, inputs in [("M2", np.c_[own, mean]),
                              ("M3", np.vstack([np.c_[own, equal], np.c_[own, changes]]))]:
            X, y, _ = ab.design(model, train, cells, j)
            # AB-002 splits rows using masks. No test outcomes enter fit or tuning.
            Xall = np.vstack([X, inputs])
            group = np.r_[cells[:, 0], np.full(len(inputs), -1)]
            train_mask = group >= 0
            pred[model], _ = ab.fit_predict(
                Xall, np.r_[y, np.zeros(len(inputs))], group, train_mask, ~train_mask, ab.ALPHAS
            )
        flat, named = np.split(pred["M3"], 2)
        truth = test[t, j] - base
        result.append((np.c_[pred["M2"], flat, named] - truth[:, None]) ** 2)
    return np.vstack(result), np.tile(t, 8)


def main():
    labels, bound = ab.load_panel(TEN)
    de = scores(DATA / "Germany_ENS_1980_2026_kimi.csv", 1980, 2026)
    us = scores(DATA / "USA_ENS_2000_2010_kimi.csv", 2000, 2010)
    eight = bound[[s not in ("USA", "Germany") for s in labels]]
    assert len(eight) == 8 and len(set(OTHER)) == 17 and not set(OTHER).intersection(labels)
    extra = np.stack([scores(ens_path(s), 1976, 1999) for s in OTHER])
    earlier = np.concatenate([eight[:, :24], extra])
    rows = []

    def report(label, squared):
        m2, flat, named = np.sqrt(squared.mean(axis=0))
        rows.append([label, len(squared), m2, flat, named,
                     100 * (1 - (named / m2) ** 2), 100 * (1 - named / flat)])

    for name, train in [("A7_ten", bound), ("other_eight", eight)]:
        report(name + "_DE", predict(train, 2026, de, [6, 16, 26, 36])[0])
        report(name + "_US", predict(train, 2026, us, [0])[0])
    errors, offset = predict(earlier, 1999, us, [0])
    crisis = (offset >= 7) & (offset <= 9)
    report("other_25_to_1999_US", errors)
    report("same_omit_2007_09", errors[~crisis])
    savings = errors[:, 1] - errors[:, 2]
    print(f"2007–09 share of net squared-error saving = {100*savings[crisis].sum()/savings.sum():.2f}%")
    cols = ["fit_target", "n", "M2_RMSE", "equal_M3_RMSE", "named_M3_RMSE",
            "MSE_reduction_vs_M2_pct", "RMSE_reduction_vs_equal_pct"]
    result = pd.DataFrame(rows, columns=cols)
    print(result.round(5).to_string(index=False))
    # Replication targets from the separate A7 audit, in row order.
    np.testing.assert_allclose(result.iloc[:2, -2], [43.2374, 30.522], atol=0.001)
    np.testing.assert_allclose(result.iloc[:, -1],
                               [-0.708, 19.502, 0.093, 15.766, 23.921, 11.592], atol=0.001)


if __name__ == "__main__":
    main()
