"""Re-run both stages from derived inputs, then check the post-reveal Swedish results."""
import csv
import math
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
PROTOCOL = ROOT / "protocol"
RESULTS = ROOT / "results"


def read(path):
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def compare(name, actual):
    expected = read(RESULTS / name)
    for line, (a, b) in enumerate(zip(expected, actual, strict=True), 2):
        if a.keys() != b.keys():
            raise ValueError(f"{name} at line {line}: columns differ")
        for key, value in a.items():
            if value == b[key]:
                continue
            try:
                ok = math.isclose(float(value), float(b[key]), abs_tol=1e-9, rel_tol=1e-9)
            except (ValueError, TypeError):
                ok = False
            if not ok:
                raise ValueError(f"{name}:{line} {key}: expected {value}, got {b[key]}")
    print(f"{name}: {len(expected)} rows verified")


def sweden():
    # Import the original fitting and bootstrap routines without running the blind CLI.
    sys.path.insert(0, str(PROTOCOL))
    from blind import fit, load, metrics, panel

    tag = next(r["packet"] for r in read(PROTOCOL / "key.csv") if r["country"] == "Sweden")
    periods, omissions = [], []
    for version, data in [("v2", panel()), ("v1", load("alternative.csv"))]:
        forecasts = fit({tag: data[tag]})
        for start, end in [(1940, 2025), (1940, 1982), (1983, 2025)]:
            subset = [r for r in forecasts if start <= 1890 + r["target"] <= end]
            details, summary = metrics(subset)
            flow = next(r for r in summary if r["candidate"] == "Y")
            m = details[0]
            periods.append(dict(version=version, start=start, end=end, n=len(subset),
                                Flow_gain=m["gain_Y"], low=flow["low_pct"], high=flow["high_pct"],
                                vs_flat=100 * (1 - m["BXY"] / m["flat"])))
        for drop in forecasts:
            kept = [r for r in forecasts if r["target"] != drop["target"]]
            full = sum((r["BXY"] - r["actual"])**2 for r in kept)
            base = sum((r["BX"] - r["actual"])**2 for r in kept)
            omissions.append(dict(version=version, omitted=1890 + drop["target"],
                                  Flow_gain=100 * (1 - math.sqrt(full / base))))
    compare("Sweden_periods.csv", periods)
    compare("Sweden_omissions.csv", omissions)


def main():
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        for path in PROTOCOL.iterdir():
            if path.is_file():
                # Restore archive line endings if Git checked out a Windows working copy.
                (work / path.name).write_bytes(path.read_bytes().replace(b"\r\n", b"\n"))
        for script in ("blind.py", "reveal.py"):
            subprocess.run([sys.executable, "-B", script], cwd=work, check=True, capture_output=True,
                           text=True)
        forecasts = read(work / "locked" / "predictions.csv")
        if len(forecasts) != 516 or len(read(work / "decoded" / "tests.csv")) != 30:
            raise ValueError("Unexpected number of forecasts or comparisons")
        compare("predictions.csv", forecasts)
        for name in ["tests.csv", "country_results.csv", "timing.csv",
                     "2025_cases.csv", "2026_descriptive.csv"]:
            compare(name, read(work / "decoded" / name))
    sweden()


if __name__ == "__main__":
    main()
