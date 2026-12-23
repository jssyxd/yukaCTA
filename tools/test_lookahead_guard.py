#!/usr/bin/env python
"""Self-contained checks for :mod:`tools.lookahead_guard`.

Run directly::

    python tools/test_lookahead_guard.py
    YUKA_DATA_DIR=/path/to/data python tools/test_lookahead_guard.py

Plain asserts only - no pytest needed (pytest is not installed in the project
venv).  Exits non-zero on the first failure.  The functions are also named
``test_*`` so pytest would collect them if it were available.

The important test is :func:`test_guard_detects_injected_leak`: a guard that
cannot fail proves nothing, so we inject a feature that deliberately reads the
future and assert that the guard names it and flips the verdict.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "tools"))

import lookahead_guard as lg  # noqa: E402

FAILURES: list[str] = []


def _check(cond: bool, msg: str) -> None:
    if not cond:
        FAILURES.append(msg)
        print(f"  FAIL: {msg}")


# --------------------------------------------------------------------------
# 1. the comparator itself
# --------------------------------------------------------------------------
def test_compare_frames_identical() -> None:
    idx = pd.date_range("2020-01-01", periods=10, freq="h", tz="UTC")
    full = pd.DataFrame({"a": np.arange(10.0), "b": np.array([np.nan] * 3 + [1.0] * 7)}, index=idx)
    trunc = full.iloc[:6].copy()
    rep = lg.compare_frames(full, trunc, ["a", "b"])
    _check(all(r["causal"] for r in rep), "identical frames must compare causal")
    _check(all(r["n_diff"] == 0 for r in rep), "identical frames must have n_diff 0")
    print("  test_compare_frames_identical ok")


def test_compare_frames_detects_leak() -> None:
    """A column that depends on the *last* bar must differ when truncated."""
    idx = pd.date_range("2020-01-01", periods=10, freq="h", tz="UTC")
    vals = np.arange(10.0)
    # leaky: every row is the value of the final row of whatever series it sees
    full = pd.DataFrame({"leaky": np.full(10, vals[-1])}, index=idx)
    trunc = pd.DataFrame({"leaky": np.full(6, vals[5])}, index=idx[:6])
    rep = lg.compare_frames(full, trunc, ["leaky"])
    _check(not rep[0]["causal"], "a future-reading column must be flagged")
    _check(rep[0]["first_diff_bar"] == 0, "first diff must be bar 0")
    _check(rep[0]["n_diff"] == 6, "every overlapping bar must differ")
    print("  test_compare_frames_detects_leak ok")


def test_nan_pattern_change_is_a_leak() -> None:
    """A NaN appearing/disappearing is a leak too - equal_nan must not hide it."""
    idx = pd.date_range("2020-01-01", periods=6, freq="h", tz="UTC")
    full = pd.DataFrame({"x": np.array([1.0, np.nan, 3.0, 4.0, 5.0, 6.0])}, index=idx)
    trunc = pd.DataFrame({"x": np.array([1.0, 2.0, 3.0, 4.0])}, index=idx[:4])
    rep = lg.compare_frames(full, trunc, ["x"])
    _check(not rep[0]["causal"], "a changed NaN pattern must be flagged")
    _check(rep[0]["first_diff_bar"] == 1, "first diff must be the NaN bar")
    print("  test_nan_pattern_change_is_a_leak ok")


# --------------------------------------------------------------------------
# 2. the guard, with an injected leak (proves the guard can fail)
# --------------------------------------------------------------------------
def _synthetic_bars(n: int = 1200) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    logret = rng.normal(0.0, 0.004, n)
    close = 100.0 * np.exp(np.cumsum(logret))
    open_ = np.concatenate(([close[0]], close[:-1]))
    high = np.maximum(open_, close) * (1 + rng.uniform(0, 0.002, n))
    low = np.minimum(open_, close) * (1 - rng.uniform(0, 0.002, n))
    vol = rng.uniform(10, 100, n)
    idx = pd.date_range("2021-01-01", periods=n, freq="h", tz="UTC")
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": vol},
        index=idx,
    )


def test_guard_detects_injected_leak() -> None:
    bars = _synthetic_bars()
    cut = 800
    real = lg.compute_features

    def leaky_compute(b, cfg=None):  # noqa: ANN001
        """Append a column that is a function of the *whole* series it is given."""
        f = real(b, cfg)
        out = f.copy()
        # depends on the last row of the input -> not causal
        out["f_leak"] = float(b["close"].iloc[-1])
        return out

    lg.compute_features = leaky_compute
    try:
        rep = lg.guard(bars, [cut], str(lg.DEFAULT_SPEC), {"pid_mode": "marginalize"},
                       check_signal=False)
    finally:
        lg.compute_features = real

    _check(rep["verdict"] == "look_ahead_detected", "verdict must flip on a leak")
    cols = [v["column"] for v in rep["violating_features"]]
    _check("f_leak" in cols, f"the injected column must be named, got {cols}")
    print("  test_guard_detects_injected_leak ok")


def test_guard_on_synthetic_bars_is_causal() -> None:
    bars = _synthetic_bars()
    rep = lg.guard(bars, [800], str(lg.DEFAULT_SPEC), {"pid_mode": "marginalize"},
                   check_signal=False)
    _check(rep["verdict"] == "causal", f"expected causal, got {rep['verdict']}")
    print("  test_guard_on_synthetic_bars_is_causal ok")


# --------------------------------------------------------------------------
# 3. the guard on the real data (skipped when the dataset is unavailable)
# --------------------------------------------------------------------------
def test_guard_on_real_bars() -> None:
    try:
        from yuka.data import load_governed_bars

        bars = load_governed_bars("BTCUSDT", lake_dir=lg.DEFAULT_LAKE_DIR)
    except Exception as exc:  # pragma: no cover
        print(f"  test_guard_on_real_bars SKIPPED ({exc})")
        return
    cut = min(20000, len(bars))
    rep = lg.guard(bars, [cut], str(lg.DEFAULT_SPEC), {"pid_mode": "marginalize"})
    _check(rep["verdict"] == "causal", f"real data: expected causal, got {rep['verdict']}")
    _check(rep["cuts"][0]["features_causal"] == rep["cuts"][0]["features_total"],
           "real data: every feature must be causal")
    print("  test_guard_on_real_bars ok")


def main() -> int:
    for fn in (
        test_compare_frames_identical,
        test_compare_frames_detects_leak,
        test_nan_pattern_change_is_a_leak,
        test_guard_detects_injected_leak,
        test_guard_on_synthetic_bars_is_causal,
        test_guard_on_real_bars,
    ):
        print(f"{fn.__name__}")
        fn()
    if FAILURES:
        print(f"\n{len(FAILURES)} failure(s)")
        return 1
    print("\nall lookahead_guard tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
