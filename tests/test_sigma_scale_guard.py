"""sigma is only meaningful for S >= 0 and C, A > 0; anything else must raise."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import batch_recompute_bij_v10 as batch  # noqa: E402
import cams_framework_v2_4 as cams  # noqa: E402

RAW = cams.RAW_COLS
GOOD = dict(C=[5.0] * 8, K=[6.0] * 8, S=[4.0] * 8, A=[5.0] * 8)


def scores(**changes):
    """Eight ordinary nodes, with node 3 of the named metrics replaced."""
    out = {k: list(v) for k, v in GOOD.items()}
    for metric, value in changes.items():
        out[metric][3] = value
    return out


@pytest.mark.parametrize("func", [cams.esch_activation, cams.phase_state])
@pytest.mark.parametrize("metric,value,name", [
    ("S", -4.0, "Stress"),
    ("C", -5.0, "Coherence"),
    ("C", 0.0, "Coherence"),
    ("A", -1.0, "Abstraction"),
    ("A", 0.0, "Abstraction"),
])
def test_out_of_scale_scores_raise(func, metric, value, name):
    with pytest.raises(cams.ScoreScaleError, match=rf"{name}.*{value:g}"):
        func(**scores(**{metric: value}))


def test_scale_error_is_a_value_error_and_covers_scalars():
    assert issubclass(cams.ScoreScaleError, ValueError)
    with pytest.raises(cams.ScoreScaleError):
        cams.esch_activation(5, 5, -5, 5)


@pytest.mark.parametrize("fname", [
    "USA_cleaned.csv", "Saudi_Arabia_cleaned.csv", "WorldCom_cleaned.csv",
])
def test_files_named_in_the_review_are_rejected(fname):
    df = pd.read_csv(ROOT / "cleaned_datasets" / fname)
    C, K, S, A = (df[c].to_numpy(float) for c in RAW)
    with pytest.raises(cams.ScoreScaleError):
        cams.esch_activation(C, K, S, A)


def test_valid_behaviour_is_unchanged():
    # zero stress is allowed; K == S keeps the +0.1 floor; division by 100 stays
    got = cams.esch_activation([5, 7, 8], [6, 4, 2], [0, 4, 7], [4, 9, 6])
    np.testing.assert_array_equal(
        got, np.array([20 / 100 * 6.0, 63 / 100 * 0.1, 48 / 100 * -5.0]))
    assert cams.esch_activation(5, 4, 4, 5, singularity_floor=0.0) == 0
    # Missing scores still propagate as NaN rather than being called out of scale
    assert np.isnan(cams.esch_activation(np.nan, 5, 4, 5))


def test_batch_skips_only_the_rejected_years(tmp_path, monkeypatch):
    rows = [["Testland", year, node, 5, 6, 4, 5]
            for year in (1900, 1901) for node in cams.NODES]
    rows[-1][5] = -4  # Stress of the last node in 1901
    path = tmp_path / "Testland_cleaned.csv"
    pd.DataFrame(rows, columns=["Society", "Year", "Node"] + RAW).to_csv(
        path, index=False)
    monkeypatch.setattr(batch, "ROOT", tmp_path)
    monkeypatch.setattr(batch, "SERIES_DIR", tmp_path)

    result = batch.recompute_one({"path": path, "key": "testland", "tier": "t"})

    assert [r["Year"] for r in result["fg_rows"]] == [1900]
    assert [r["Year"] for r in result["sigma_rejected"]] == [1901]
    assert "Stress" in result["sigma_rejected"][0]["reason"]
    assert result["rows"] == 16  # Node Value / Bond Strength still written
