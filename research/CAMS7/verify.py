"""Recompute CAMS7 from the published windows and diagnostic matrices (Python 3.10+)."""
import csv
import hashlib
import itertools
import math
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
NODES = "Helm Shield Lore Stewards Craft Hands Archive Flow".split()
EARLY = ["A" + str(i) for i in range(1, 8)]
LATE = ["B" + str(i) for i in range(1, 8)]
EPS = 1e-12


def rows(name):
    with (HERE / (name + ".csv")).open(encoding="utf-8", newline="") as src:
        return list(csv.DictReader(src))


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def check(x, y):
    require(abs(x - float(y)) <= EPS, (x, y))


def profile(events):
    directions = []
    for e in events:
        v = [float(e["loss_" + n]) for n in NODES]
        check(mean(v), e["mean_loss"])
        u = [x - mean(v) for x in v]
        length = math.hypot(*u)
        directions.append([x / length if length else 0.0 for x in u])
    return list(map(mean, zip(*directions)))


def assess(label, matrix, truth, expected):
    scores = [(mean(matrix[i][j] for i, j in enumerate(p)), p)
              for p in itertools.permutations(range(len(truth)))]
    obs = mean(matrix[i][j] for i, j in enumerate(truth))
    high = sum(s >= obs - EPS for s, _ in scores)
    peak = max(s for s, _ in scores)
    best = [p for s, p in scores if s >= peak - EPS]
    baseline = mean(s for s, _ in scores)
    values = [len(truth), obs, baseline, obs - baseline, high, len(scores),
              high / len(scores), sum(x == y for x, y in zip(best[0], truth)), len(best)]
    for actual, saved in zip(values, list(expected[label].values())[1:], strict=True):
        check(actual, saved)
    print(f"{label:25}  {high:4}/{len(scores)}  p={high / len(scores):.6f}")
    return best[0]


def main():
    for line in (HERE / "lock.txt").read_text().splitlines():
        digest, name = line.split()
        if name in ("panel.csv", "match.py"):
            continue  # Upstream inputs are retained in the original blind archive.
        data = (HERE / name).read_bytes().replace(b"\r\n", b"\n")
        require(hashlib.sha256(data).hexdigest() == digest, name)

    names = {r["packet"]: r["society"] for r in rows("key")}
    truth = tuple(next(j for j, b in enumerate(LATE) if names[b] == names[a]) for a in EARLY)
    require(sorted(truth) == list(range(7)), "Invalid key")
    windows = rows("windows")
    matrices = {}
    for row in rows("matrices"):
        entries = matrices.setdefault(row["measure"], [])
        require(row["early"] == EARLY[len(entries)], "Matrix order")
        entries.append([float(row[b]) for b in LATE])

    for label, group in [("primary", "decline"), ("quiet", "quiet"), ("omit_largest", "decline")]:
        vectors = {}
        for tag in EARLY + LATE:
            events = [r for r in windows if r["packet"] == tag and r["group"] == group]
            require([int(e["rank"]) for e in events] == [1, 2, 3, 4, 5], tag)
            ends = sorted(int(e["end"]) for e in events)
            require(all(y - x >= 4 for x, y in zip(ends, ends[1:])), tag)
            vectors[tag] = profile(events[1:] if label == "omit_largest" else events)
        for i, a in enumerate(EARLY):
            for j, b in enumerate(LATE):
                check(sum(x * y for x, y in zip(vectors[a], vectors[b])), matrices[label][i][j])

    expected = {r["measure"]: r for r in rows("tests")}
    matrices["Sweden v1 substituted"] = [[float(r[b]) for b in LATE] for r in rows("sweden_v1_matrix")]
    for label, m in matrices.items():
        best = assess(label, m, truth, expected)
        if label == "primary":
            require([LATE[j] for j in best] == [r["assigned"] for r in rows("commit")], "Commitment")
    m = matrices["primary"]
    for i, a in enumerate(EARLY):
        keep = [j for j in range(7) if j != truth[i]]
        reduced = [[row[j] for j in keep] for k, row in enumerate(m) if k != i]
        t = tuple(keep.index(j) for k, j in enumerate(truth) if k != i)
        assess("without " + names[a], reduced, t, expected)
        rank = 1 + sum(v > m[i][truth[i]] + EPS for v in m[i])
        check(rank, rows("matches")[i]["true_row_rank"])

    for group, counts in [("decline", (58, 59, 54, 50)), ("quiet", (28, 36, 40, 18))]:
        events = [r for r in windows if r["group"] == group]
        flags = [(float(e["loss_Flow"]) > float(e["mean_loss"]),
                  float(e["loss_Lore"]) < float(e["mean_loss"]),
                  float(e["loss_Archive"]) < float(e["mean_loss"])) for e in events]
        require(tuple(map(sum, zip(*flags))) + (sum(f and l for f, l, _ in flags),) == counts, group)

    follow = [r for r in rows("recovery") if r["follow_up"] != "unavailable"]
    back = lag = 0
    for r in follow:
        losses = [float(r["residual_loss_" + n]) for n in NODES]
        check(1 - mean(losses) / float(r["mean_loss"]), r["fraction_regained"])
        if mean(losses) <= EPS:
            back += 1
            lag += max(losses) > EPS
    require((len(follow), back, lag) == (66, 19, 15), "Recovery totals")
    print("Verified all 16 tests, predictions, directional counts and recovery totals.")


if __name__ == "__main__":
    main()
