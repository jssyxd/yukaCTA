#!/usr/bin/env python3
"""Tests for tools/rolling_splits.py (purged rolling walk-forward folds)."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))

from rolling_splits import (  # noqa: E402
    annotate_folds,
    build_rolling_folds,
    validate_rolling_folds,
    validate_timestamps,
)


def _assert_raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return
    raise AssertionError(f"expected {exc.__name__}")


def test_builds_expected_number_and_gaps():
    folds = build_rolling_folds(
        n_bars=8754, train_bars=1620, val_bars=270, test_bars=720, gap_bars=49
    )
    assert len(folds) == 6
    for f in folds:
        assert f["val_start"] - f["train_end"] == 49
        assert f["test_start"] - f["val_end"] == 49
        assert f["test_end"] <= 8754
        assert f["train_start"] >= 0
    # later rolling training reuses prior test history, but never overlaps its own test
    assert folds[1]["train_end"] == folds[0]["test_end"]
    assert folds[1]["train_start"] < folds[0]["test_end"]


def test_rejects_short_gap_and_overlapping_test():
    folds = build_rolling_folds(
        n_bars=5000, train_bars=1000, val_bars=100, test_bars=200, gap_bars=10
    )
    bad = [dict(folds[0])]
    bad[0]["val_start"] = bad[0]["train_end"] + 5
    _assert_raises(lambda: validate_rolling_folds(bad, n_bars=5000, gap_bars=10))
    bad2 = [dict(folds[0]), dict(folds[1])]
    bad2[1]["test_start"] = bad2[0]["test_start"]
    _assert_raises(lambda: validate_rolling_folds(bad2, n_bars=5000, gap_bars=10))


def test_annotate_uses_half_open_end_boundaries():
    idx = pd.date_range("2021-12-22", periods=3000, freq="4h", tz="UTC")
    folds = build_rolling_folds(
        n_bars=len(idx), train_bars=500, val_bars=50, test_bars=100, gap_bars=10
    )
    ann = annotate_folds(folds, idx, step=pd.Timedelta("4h"))
    f0 = ann[0]
    assert f0["train_start_ts"] == idx[0].isoformat().replace("+00:00", "Z")
    assert f0["train_end_ts"] == idx[500].isoformat().replace("+00:00", "Z")
    assert f0["val_start_ts"] == idx[510].isoformat().replace("+00:00", "Z")
    assert f0["test_end_ts"] == idx[670].isoformat().replace("+00:00", "Z")
    # half-open slice length equals declared test bars
    lo = pd.Timestamp(f0["test_start_ts"])
    hi = pd.Timestamp(f0["test_end_ts"])
    assert int(((idx >= lo) & (idx < hi)).sum()) == 100


def test_holdout_boundary_is_checked():
    idx = pd.date_range("2025-01-01", periods=200, freq="4h", tz="UTC")
    folds = build_rolling_folds(
        n_bars=len(idx), train_bars=50, val_bars=10, test_bars=20, gap_bars=5
    )
    # Make one fold end at/after the holdout timestamp.
    holdout_start = idx[160]
    _assert_raises(lambda: validate_timestamps(folds, idx, gap_bars=5, holdout_start=holdout_start))


def test_rolling_validation_requires_all_blocks():
    folds = [{
        "train_start": 0, "train_end": 100, "val_start": 110, "val_end": 120,
        "test_start": 130, "test_end": 150, "gap_bars": 10,
    }]
    validate_rolling_folds(folds, n_bars=200, gap_bars=10)
    missing = dict(folds[0])
    del missing["val_end"]
    _assert_raises(lambda: validate_rolling_folds([missing], n_bars=200, gap_bars=10))


def main() -> int:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"all {len(tests)} rolling split tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
