#!/usr/bin/env python3
"""Self-contained tests for tools/split_guard.py plus label/weight smoke tests."""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import split_guard as sg  # noqa: E402

FAILURES: list[str] = []


def _check(cond: bool, msg: str) -> None:
    if not cond:
        FAILURES.append(msg)
        print(f"  FAIL: {msg}")


def _expect_value_error(fn, msg: str) -> None:
    try:
        fn()
    except ValueError:
        return
    _check(False, msg)


def test_information_span() -> None:
    # execution lag + max(horizon, holding, triple barrier)
    _check(sg.information_span(execution_lag_bars=1, label_horizon_bars=24) == 25, "lag+horizon")
    _check(sg.information_span(execution_lag_bars=1, label_horizon_bars=24, max_holding_bars=100) == 101,
           "holding must dominate shorter horizon")
    _check(sg.information_span(execution_lag_bars=1, label_horizon_bars=4, triple_barrier_bars=48) == 49,
           "triple barrier must dominate")
    _check(sg.required_gap(execution_lag_bars=1, label_horizon_bars=24, embargo_bars=24) == 49,
           "gap = L + embargo")
    _check(sg.required_gap_from_rule() == 49, "rule required gap must be 49")
    print("  test_information_span ok")


def test_build_folds_respects_gaps() -> None:
    folds = sg.build_folds(
        n_bars=10000, train_bars=2000, val_bars=500, test_bars=200,
        step_bars=300, gap_bars=49,
    )
    _check(len(folds) > 1, "expected multiple folds")
    for f in folds:
        _check(f["val_start"] - f["train_end"] >= 49, "train/val gap violated")
        _check(f["test_start"] - f["val_end"] >= 49, "val/test gap violated")
    for i in range(len(folds) - 1):
        _check(folds[i]["test_start"] < folds[i + 1]["test_start"], "test windows must advance")
        _check(folds[i]["test_end"] <= folds[i + 1]["test_start"], "test windows overlap")
    print("  test_build_folds_respects_gaps ok")


def test_rule_folds_pass_validation() -> None:
    from yuka.ml.rule import load_rule

    rule = load_rule()
    folds = sg.build_folds(n_bars=43843, rule=rule)
    _check(len(folds) >= 1, "rule shape should produce folds")
    sg.validate_folds(folds, rule=rule)
    _check(all(f["gap_bars"] == rule.gap_bars == 49 for f in folds), "rule gap recorded")
    print("  test_rule_folds_pass_validation ok")


def test_validate_rejects_leak() -> None:
    bad = [{
        "train_start": 0, "train_end": 2000,
        "val_start": 2010, "val_end": 2500,   # gap only 10 < 49
        "test_start": 2550, "test_end": 2750,
    }]
    _expect_value_error(lambda: sg.validate_folds(bad, gap_bars=49),
                        "validator must reject a too-small train/val gap")
    print("  test_validate_rejects_leak ok")


def test_validate_rejects_overlapping_val_test_across_folds() -> None:
    fold0 = {
        "train_start": 0, "train_end": 100,
        "val_start": 149, "val_end": 199,
        "test_start": 248, "test_end": 348,
    }
    # Fold 1 validation overlaps fold 0 test window.
    fold1 = {
        "train_start": 250, "train_end": 300,
        "val_start": 320, "val_end": 380,
        "test_start": 448, "test_end": 548,
    }
    _expect_value_error(
        lambda: sg.validate_folds([fold0, fold1], gap_bars=49),
        "validator must reject val overlapping an earlier test window",
    )
    # Fold 1 test overlaps fold 0 test window.
    fold1b = {
        "train_start": 0, "train_end": 100,
        "val_start": 149, "val_end": 199,
        "test_start": 300, "test_end": 400,
    }
    _expect_value_error(
        lambda: sg.validate_folds([fold0, fold1b], gap_bars=49),
        "validator must reject overlapping test windows",
    )
    # Fold 1 train overlaps fold 0 test window.
    fold1c = {
        "train_start": 300, "train_end": 400,
        "val_start": 449, "val_end": 499,
        "test_start": 548, "test_end": 648,
    }
    _expect_value_error(
        lambda: sg.validate_folds([fold0, fold1c], gap_bars=49),
        "validator must reject train overlapping an earlier test window",
    )
    print("  test_validate_rejects_overlapping_val_test_across_folds ok")


def test_validate_rejects_holdout_intersection() -> None:
    ts = pd.date_range("2025-12-15T00:00:00Z", periods=160, freq="1h")
    hs = "2025-12-20T00:00:00Z"
    he = "2026-12-20T00:00:00Z"
    clean = [{
        "train_start": 0, "train_end": 10,
        "val_start": 59, "val_end": 60,
        "test_start": 109, "test_end": 110,
    }]
    sg.validate_folds(
        clean, gap_bars=49, timestamps=ts, holdout_start=hs, holdout_end=he
    )
    leaky = [{
        "train_start": 0, "train_end": 10,
        "val_start": 59, "val_end": 70,
        "test_start": 119, "test_end": 130,  # enters holdout at index 120
    }]
    _expect_value_error(
        lambda: sg.validate_folds(
            leaky, gap_bars=49, timestamps=ts, holdout_start=hs, holdout_end=he
        ),
        "validator must reject a fold intersecting the sealed holdout",
    )
    print("  test_validate_rejects_holdout_intersection ok")


def test_rule_gap_mismatch_rejected() -> None:
    from yuka.ml.rule import load_rule

    rule = load_rule()
    folds = [{
        "train_start": 0, "train_end": 100,
        "val_start": 149, "val_end": 199,
        "test_start": 248, "test_end": 348,
    }]
    _expect_value_error(
        lambda: sg.validate_folds(folds, gap_bars=48, rule=rule),
        "validator must bind gap_bars to required_gap(rule)",
    )
    print("  test_rule_gap_mismatch_rejected ok")


def test_labels_and_weights_smoke() -> None:
    from yuka.ml.labels import forward_log_returns
    from yuka.ml.weights import fold_train_weights

    idx = pd.date_range("2021-12-21T21:00:00Z", periods=30, freq="1h")
    close = pd.Series(np.exp(np.linspace(0, 0.1, 30)), index=idx)
    ret = forward_log_returns(close, 4)
    _check(np.isfinite(ret.iloc[0]), "label should be finite on contiguous bars")
    _check(np.isnan(ret.iloc[-4:]).all(), "tail labels must be NaN")
    w = fold_train_weights(idx[:10], idx[29])
    _check(abs(float(w.mean()) - 1.0) < 1e-12, "D1 weights must have mean 1")
    print("  test_labels_and_weights_smoke ok")


def main() -> int:
    for fn in (
        test_information_span,
        test_build_folds_respects_gaps,
        test_rule_folds_pass_validation,
        test_validate_rejects_leak,
        test_validate_rejects_overlapping_val_test_across_folds,
        test_validate_rejects_holdout_intersection,
        test_rule_gap_mismatch_rejected,
        test_labels_and_weights_smoke,
    ):
        print(fn.__name__)
        fn()
    if FAILURES:
        print(f"\n{len(FAILURES)} failure(s)")
        return 1
    print("\nall split_guard tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
