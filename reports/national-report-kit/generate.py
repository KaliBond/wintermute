"""Generate national report figures and annual deltas from CAMNATIONS data."""
import argparse
import csv
from decimal import Decimal
import math
from pathlib import Path

NODES = ("Helm", "Shield", "Lore", "Stewards", "Craft", "Hands", "Archive", "Flow")
KEY = ("Society", "Year", "Node")
METRICS = ("Coherence", "Capacity", "Stress", "Abstraction", "Node Value", "Bond Strength")
SPREAD = ("C_sd", "K_sd", "S_sd", "A_sd", "V_range", "V_min", "V_max")
EVENTS = ("Year", "Event", "Nodes", "Source IDs", "Plot label")
PRECISION = (1, 1, 1, 1, 1, 3)
LIMITS = ((1, 10),) * 4 + ((-7.5, 24), (0, 1))


def read(path, columns):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.reader(stream, strict=True)
        if next(reader, []) != list(columns):
            raise ValueError(f"{path}: expected header {','.join(columns)}")
        rows = list(reader)
        for line, row in enumerate(rows, 2):
            if len(row) != len(columns):
                raise ValueError(f"{path}:{line}: expected {len(columns)} fields")
        return rows


def write(path, columns, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)


def load(path, fields, limits):
    result = {}
    for society, year, node, *cells in read(path, (*KEY, *fields)):
        key = (society, int(year), node)
        if key in result:
            raise ValueError(f"{path}: duplicate key {key}")
        values = tuple(map(float, cells))
        for field, value, (low, high) in zip(fields, values, limits):
            if not low <= value <= high:
                raise ValueError(f"{path}: {key} {field} outside [{low}, {high}]")
        result[key] = values
    return result


def node_value(row):
    coherence, capacity, stress, abstraction = row[:4]
    return coherence + capacity - stress + 0.5 * abstraction


def bonds(grid):
    quality = [(0.6 * row[0] + 0.4 * row[3]) / 10 for row in grid]
    return [
        sum(math.sqrt(quality[i] * quality[j]) * 2 ** (-(row[2] + other[2]) / 10)
            for j, other in enumerate(grid) if i != j) / 7
        for i, row in enumerate(grid)
    ]


def validated_scores(path):
    scores = load(path, METRICS, LIMITS)
    societies = {key[0] for key in scores}
    if len(societies) != 1 or "" in societies:
        raise ValueError(f"{path}: expected exactly one named society")
    society = societies.pop()
    years = sorted({key[1] for key in scores})
    if any(current != previous + 1 for previous, current in zip(years, years[1:])):
        raise ValueError(f"{path}: missing year in annual series")
    keys = [(society, year, node) for year in years for node in NODES]
    if set(keys) != scores.keys():
        missing = sorted(set(keys) - scores.keys())
        unexpected = sorted(scores.keys() - set(keys))
        raise ValueError(f"{path}: missing keys {missing[:3]}, unexpected keys {unexpected[:3]}")
    for year in years:
        grid = [scores[society, year, node] for node in NODES]
        for node, row, bond in zip(NODES, grid, bonds(grid)):
            if row[4:] != (round(node_value(row), 1), round(bond, 3)):
                raise ValueError(f"{path}: invalid derived metrics for {year} {node}")
    return society, years, keys, scores


def heatmap(axis, years, matrix, title, cmap, limits):
    image = axis.imshow(matrix, aspect="auto", interpolation="nearest", cmap=cmap,
                        vmin=limits[0], vmax=limits[1])
    ticks = sorted({round(i * (len(years) - 1) / 7) for i in range(8)})
    axis.set_xticks(ticks, [years[i] for i in ticks])
    axis.set_yticks(range(len(NODES)), NODES)
    axis.set(title=title, xlabel="Year")
    return image


def generate(scores_path, events_path, output, uncertainty_path=None):
    society, years, keys, scores = validated_scores(scores_path)
    uncertainty = {}
    if uncertainty_path:
        uncertainty = load(uncertainty_path, SPREAD, ((0, 9),) * 4 + ((0, 31.5), LIMITS[4], LIMITS[4]))
        if uncertainty.keys() != scores.keys():
            raise ValueError(f"{uncertainty_path}: uncertainty keys must match score keys")
        for key, values in uncertainty.items():
            spread, low, high = values[-3:]
            if not math.isclose(high - low, spread, abs_tol=1e-9):
                raise ValueError(f"{uncertainty_path}: invalid Node Value range for {key}")
    labels = []
    for year, description, nodes, sources, label in read(events_path, EVENTS):
        year = int(year)
        if year not in years or not description or not sources:
            raise ValueError(f"{events_path}: each event needs an in-range year, description and source IDs")
        if nodes and any(node.strip() not in NODES for node in nodes.split("|")):
            raise ValueError(f"{events_path}: unknown node in {description}")
        if label:
            labels.append((year, label))
    labels.sort()

    deltas = {}
    for key in keys:
        _, year, node = key
        if year == years[0]:
            deltas[key] = ("",) * len(METRICS)
            continue
        deltas[key] = tuple(
            round(Decimal(str(current)) - Decimal(str(previous)), places)
            for current, previous, places in zip(scores[key], scores[society, year - 1, node], PRECISION)
        )

    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import MaxNLocator

    folder = output / "figures"
    figure_names = ("node_value", "bond_strength", "dimensions", "node_value_delta")
    targets = [output / "deltas.csv"]
    if uncertainty:
        targets.append(output / "scorer_disagreement.csv")
    targets.extend(folder / f"{name}.{ext}" for name in figure_names for ext in ("png", "svg"))
    inputs = {path.resolve() for path in (scores_path, events_path, uncertainty_path) if path}
    if any(path.resolve() in inputs for path in targets):
        raise ValueError("An output would overwrite an input")
    folder.mkdir(parents=True, exist_ok=True)

    def save(fig, name):
        fig.savefig(folder / f"{name}.png", dpi=160)
        fig.savefig(folder / f"{name}.svg", metadata={"Date": None})
        plt.close(fig)

    write(output / "deltas.csv", (*KEY, *(f"Delta {metric}" for metric in METRICS)),
          ((*key, *deltas[key]) for key in keys))
    if uncertainty:
        write(output / "scorer_disagreement.csv", (*KEY, *SPREAD),
              ((*key, *uncertainty[key]) for key in keys))

    for index, name in ((4, "node_value"), (5, "bond_strength")):
        fig, axes = plt.subplots(4, 2, figsize=(11, 10), sharex=True, sharey=True, layout="constrained")
        envelope = uncertainty and index == 4
        title = f"{society} | {METRICS[index]}"
        if envelope:
            title += "\nObserved range across scoring passes"
        fig.suptitle(title)
        for node, axis in zip(NODES, axes.flat):
            node_keys = [(society, year, node) for year in years]
            if envelope:
                low, high = ([uncertainty[key][i] for key in node_keys] for i in (-2, -1))
                axis.fill_between(years, low, high, alpha=0.22)
                if len(years) == 1:
                    axis.vlines(years, low, high)
            for year in sorted({year for year, _ in labels}):
                axis.axvline(year, color="0.5", linestyle="--", linewidth=0.8)
            axis.plot(years, [scores[key][index] for key in node_keys], marker="." if len(years) < 21 else None)
            axis.set(title=node, ylim=LIMITS[index], xlim=(years[0] - 0.5, years[-1] + 0.5))
            axis.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=7))
        fig.supxlabel("\n".join(["Year", *(f"{year} {label}" for year, label in labels)]))
        save(fig, name)

    fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
    fig.suptitle(f"{society} | CAMS scoring dimensions")
    for index, axis in enumerate(axes.flat):
        matrix = [[scores[society, year, node][index] for year in years] for node in NODES]
        image = heatmap(axis, years, matrix, METRICS[index], "viridis", (1, 10))
    fig.colorbar(image, ax=axes, label="Score")
    save(fig, "dimensions")

    fig, axis = plt.subplots(figsize=(11, 4.5), layout="constrained")
    fig.suptitle(f"{society} | Annual change in Node Value")
    if len(years) > 1:
        matrix = [[float(deltas[society, year, node][4]) for year in years[1:]] for node in NODES]
        image = heatmap(axis, years[1:], matrix, "Current year minus prior year", "RdBu", (-31.5, 31.5))
        fig.colorbar(image, ax=axis, label="Node Value points")
    else:
        axis.text(0.5, 0.5, "One-year baseline. Annual change requires a prior year.",
                  ha="center", va="center", transform=axis.transAxes)
        axis.set_axis_off()
    save(fig, "node_value_delta")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("scores", "events", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--uncertainty", type=Path)
    args = parser.parse_args()
    try:
        generate(args.scores, args.events, args.output, args.uncertainty)
    except (ValueError, OSError, csv.Error) as error:
        parser.exit(2, f"Error: {error}\n")


if __name__ == "__main__":
    main()
