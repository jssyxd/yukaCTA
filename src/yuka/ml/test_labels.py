"""Tests for forward labels, neutral bands and feature/label separation."""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from yuka.ml.labels import (  # noqa: E402
    DEFAULT_HORIZONS,
    compute_labels,
    direction_labels,
    forward_log_returns,
    threshold_from_bps,
)


def _bars(n: int = 40) -> pd.DataFrame:
    idx = pd.date_range("2021-12-21T21:00:00Z", periods=n, freq="1h")
    close = np.exp(np.cumsum(np.linspace(0.001, 0.005, n)))
    return pd.DataFrame({"close": close, "open": close, "high": close * 1.01,
                         "low": close * 0.99, "volume": 10.0}, index=idx)


def test_forward_log_return_exact_timestamp() -> None:
    bars = _bars()
    ret = forward_log_returns(bars["close"], 4)
    i = 10
    expected = np.log(bars["close"].iloc[i + 4] / bars["close"].iloc[i])
    assert ret.iloc[i] == pytest.approx(expected, rel=1e-12)
    assert np.isnan(ret.iloc[-4:]).all()


def test_label_uses_only_t_plus_1_to_t_plus_h() -> None:
    bars = _bars()
    h = 4
    t = 10
    base = forward_log_returns(bars["close"], h)

    # Changing bars strictly after t+H must not change label(t).
    mutated = bars.copy()
    mutated.iloc[t + h + 1:] *= 3.0
    after = forward_log_returns(mutated["close"], h)
    assert after.iloc[t] == pytest.approx(base.iloc[t], rel=0, abs=0)

    # Truncating after t+H must not change label(t).
    truncated = forward_log_returns(bars["close"].iloc[: t + h + 1], h)
    assert truncated.iloc[t] == pytest.approx(base.iloc[t], rel=0, abs=0)

    # Changing the close at t+H must change label(t).
    changed = bars.copy()
    changed.iloc[t + h] *= 1.10
    changed_ret = forward_log_returns(changed["close"], h)
    assert changed_ret.iloc[t] != pytest.approx(base.iloc[t], rel=1e-9)

    # Changing an intermediate future close keeps the endpoint return (the
    # future window is still required to be present, checked by gap_produces_nan).
    changed1 = bars.copy()
    changed1.iloc[t + 1] *= 0.9
    assert forward_log_returns(changed1["close"], h).iloc[t] == pytest.approx(base.iloc[t])


def test_gap_produces_nan() -> None:
    bars = _bars()
    h = 4
    t = 10
    missing_row = bars.drop(bars.index[t + 2])
    ret = forward_log_returns(missing_row["close"], h)
    # label needs every bar t+1..t+H, so a missing intermediate bar is NaN.
    assert np.isnan(ret.iloc[t])
    assert np.isnan(ret.iloc[t - 1])  # t-1 window includes t+2 as well
    # A label whose future window does not span the gap stays valid.
    assert np.isfinite(ret.iloc[t + 3])


def test_naive_index_rejected() -> None:
    idx = pd.date_range("2021-12-21T21:00:00", periods=10, freq="1h")
    s = pd.Series(np.arange(10.0) + 1.0, index=idx)
    with pytest.raises(ValueError):
        forward_log_returns(s, 2)


def test_direction_labels_and_neutral_band() -> None:
    r = pd.Series([-0.01, -0.0001, 0.0, 0.0001, 0.02, np.nan])
    d = direction_labels(r, 0.0005)
    assert d.iloc[0] == -1.0
    assert d.iloc[1] == 0.0
    assert d.iloc[2] == 0.0
    assert d.iloc[3] == 0.0
    assert d.iloc[4] == 1.0
    assert np.isnan(d.iloc[5])
    assert threshold_from_bps(15.0) == pytest.approx(0.0015)
    with pytest.raises(ValueError):
        direction_labels(r, -1.0)


def test_compute_labels_columns_and_defaults() -> None:
    bars = _bars(80)
    out = compute_labels(bars, horizons=DEFAULT_HORIZONS, neutral_bps=15.0)
    assert list(out.columns) == [
        "ret_h1", "dir_h1", "ret_h4", "dir_h4", "ret_h24", "dir_h24"
    ]
    assert np.isfinite(out["ret_h1"].iloc[0])
    assert np.isnan(out["ret_h24"].iloc[-24:]).all()
