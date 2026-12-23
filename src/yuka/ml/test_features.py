"""Tests for frozen feature config, whitelist, coverage and 4h visibility."""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from yuka.ml import features as mf  # noqa: E402


def _bars(n: int = 320) -> pd.DataFrame:
    idx = pd.date_range("2021-12-21T21:00:00Z", periods=n, freq="1h")
    rng = np.random.default_rng(7)
    close = 100.0 + np.cumsum(rng.normal(0, 0.4, n))
    close = np.maximum(close, 1.0)
    high = close * (1.0 + rng.uniform(0, 0.01, n))
    low = close * (1.0 - rng.uniform(0, 0.01, n))
    op = np.r_[close[0], close[:-1]]
    return pd.DataFrame(
        {
            "open": op,
            "high": np.maximum.reduce([high, op, close]),
            "low": np.minimum.reduce([low, op, close]),
            "close": close,
            "volume": rng.uniform(10, 100, n),
            "quote_volume": rng.uniform(1000, 10000, n),
            "oi": rng.uniform(1, 5, n),
            "funding": np.where(np.arange(n) % 8 == 0, rng.normal(0, 1e-4, n), np.nan),
            "funding_count": (np.arange(n) % 8 == 0).astype(int),
            "symbol": "TESTUSDT",
        },
        index=idx,
    )


def test_frozen_cfg_and_whitelist() -> None:
    assert mf.FROZEN_CFG["seasonal"] is False
    assert mf.FROZEN_CFG["pid_mode"] == "marginalize"
    assert mf.FROZEN_CFG["f57_mode"] == mf.F57_MODE == "month_end"
    assert "f56" not in mf.FEATURE_COLUMNS
    assert "f58" not in mf.FEATURE_COLUMNS
    assert "f59" not in mf.FEATURE_COLUMNS
    assert "f57" in mf.FEATURE_COLUMNS
    assert len(mf.FEATURE_COLUMNS) == 57
    assert len(mf.frozen_cfg_hash()) == 64

    bars = _bars(120)
    out = mf.build_feature_matrix(bars)
    assert list(out.columns) == list(mf.FEATURE_COLUMNS)
    assert out.index.equals(bars.index)
    assert not any(col in out.columns for col in mf.FORBIDDEN_FEATURE_COLUMNS)
    assert np.isnan(out["f57"]).sum() == 0


def test_unfreezing_policy_rejected() -> None:
    bars = _bars(20)
    with pytest.raises(ValueError):
        mf.build_feature_matrix(bars, {"seasonal": True})
    with pytest.raises(ValueError):
        mf.build_feature_matrix(bars, {"pid_mode": "fixed", "pid_value": 1})
    with pytest.raises(ValueError):
        mf.build_feature_matrix(bars, {"f57_mode": "funding"})


def test_feature_matrix_causal_truncation() -> None:
    bars = _bars(220)
    full = mf.build_feature_matrix(bars)
    cut = 180
    partial = mf.build_feature_matrix(bars.iloc[:cut])
    pd.testing.assert_frame_equal(
        full.iloc[:cut], partial, check_exact=False, rtol=0, atol=0
    )


def test_feature_coverage_and_no_zero_fill() -> None:
    n = 100
    frame = pd.DataFrame(
        {
            "f0": np.where(np.arange(n) < 95, 1.0, np.nan),
            "f1": np.where(np.arange(n) < 50, 1.0, np.nan),
            "f2": np.arange(n, dtype=float),
        }
    )
    report = mf.feature_coverage(frame, ["f0", "f1", "f2"], min_coverage=0.80)
    assert report["coverage"]["f0"] == pytest.approx(0.95)
    assert report["coverage"]["f1"] == pytest.approx(0.50)
    assert report["tested_columns"] == ["f0", "f2"]
    assert report["untested_columns"] == ["f1"]
    assert report["zero_filled"] is False
    assert np.isnan(frame["f1"].iloc[-1])  # untouched; never zero-filled
    assert mf.usable_columns(frame, ["f0", "f1", "f2"], min_coverage=0.80) == ["f0", "f2"]


def test_fold_feature_coverage() -> None:
    idx = pd.date_range("2021-12-21T21:00:00Z", periods=10, freq="1h")
    frame = pd.DataFrame(
        {"f0": np.arange(10, dtype=float), "f1": np.where(np.arange(10) < 9, 1.0, np.nan)},
        index=idx,
    )
    rep = mf.fold_feature_coverage(
        frame,
        start="2021-12-21T21:00:00Z",
        end="2021-12-22T05:00:00Z",  # first 8 rows, f1 fully present
        columns=["f0", "f1"],
        min_coverage=0.80,
    )
    assert rep["n_rows"] == 8
    assert rep["tested_columns"] == ["f0", "f1"]
    rep2 = mf.fold_feature_coverage(
        frame,
        start="2021-12-21T21:00:00Z",
        end="2021-12-22T07:00:00Z",  # all 10 rows, f1 coverage 0.9 still tested
        columns=["f0", "f1"],
        min_coverage=0.95,
    )
    assert rep2["untested_columns"] == ["f1"]


def test_funding_count_awareness() -> None:
    idx = pd.date_range("2021-12-21T21:00:00Z", periods=8, freq="1h")
    bars = pd.DataFrame(
        {
            "funding": [np.nan, 0.001, np.nan, np.nan, 0.002, np.nan, np.nan, np.nan],
            "funding_count": [0, 1, 0, 0, 2, 0, 0, 0],
            "oi": [1.0] * 8,
        },
        index=idx,
    )
    info = mf.funding_count_awareness(bars)
    assert info["funding_event_bars"] == 2
    assert info["funding_multi_settlement_bars"] == 1
    assert info["funding_coverage"] == pytest.approx(2 / 8)
    assert info["oi_coverage"] == pytest.approx(1.0)
    assert info["zero_filled"] is False
    gate = mf.aux_coverage_gate(bars, min_coverage=0.5)
    assert gate["tested_aux"] == ["oi"]
    assert gate["untested_aux"] == ["funding"]


def test_4h_visibility_helper_timestamp_based() -> None:
    idx_1h = pd.date_range("2021-12-21T00:00:00Z", periods=12, freq="1h")
    idx_4h = pd.date_range("2021-12-21T04:00:00Z", periods=2, freq="4h")
    bars_4h = pd.DataFrame({"close": [10.0, 20.0], "volume": [1.0, 2.0]}, index=idx_4h)
    out = mf.align_4h_to_1h(bars_4h, idx_1h)
    # 4h bar closing 04:00 is visible at 04:00 and later, never at 03:00.
    assert np.isnan(out.loc["2021-12-21T03:00:00Z", "close"])
    assert out.loc["2021-12-21T04:00:00Z", "close"] == 10.0
    assert out.loc["2021-12-21T07:00:00Z", "close"] == 10.0
    assert out.loc["2021-12-21T08:00:00Z", "close"] == 20.0
    assert out.loc["2021-12-21T11:00:00Z", "volume"] == 2.0
    assert np.isnan(out.loc["2021-12-21T00:00:00Z", "close"])
