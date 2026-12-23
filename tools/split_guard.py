#!/usr/bin/env python3
"""Purged/embargoed walk-forward split builder and validator.

The information span of a label is

    L = execution_lag + max(label_horizon, max_holding, triple_barrier_upper)

Every boundary inside a fold (train->val, val->test) and between adjacent
folds must be separated by at least ``L + embargo`` bars so no label window
straddles a split.  Fold intervals are half-open ``[start, end)``; when
timestamps are supplied the checks also run on the actual UTC timestamps and
reject any intersection with the sealed holdout.

Usage:
    python tools/split_guard.py --n-bars 43843
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

REPO = Path(__file__).resolve().parent.parent
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

import pandas as pd  # noqa: E402


def information_span(
    *,
    execution_lag_bars: int,
    label_horizon_bars: int,
    max_holding_bars: int = 0,
    triple_barrier_bars: int | None = None,
) -> int:
    """Bars a label (and its execution) can depend on after a feature bar."""
    if min(execution_lag_bars, label_horizon_bars, max_holding_bars) < 0:
        raise ValueError("bar counts must be non-negative")
    horizon = max(
        int(label_horizon_bars),
        int(max_holding_bars),
        int(triple_barrier_bars or 0),
    )
    return int(execution_lag_bars) + horizon


def required_gap(
    *,
    execution_lag_bars: int,
    label_horizon_bars: int,
    max_holding_bars: int = 0,
    triple_barrier_bars: int | None = None,
    embargo_bars: int = 24,
) -> int:
    """Minimum gap bars required at every split boundary."""
    return information_span(
        execution_lag_bars=execution_lag_bars,
        label_horizon_bars=label_horizon_bars,
        max_holding_bars=max_holding_bars,
        triple_barrier_bars=triple_barrier_bars,
    ) + int(embargo_bars)


def required_gap_from_rule(rule: Any | None = None) -> int:
    """Compute the frozen gap from the Wave 3 selection rule (default load)."""
    if rule is None:
        from yuka.ml.rule import load_rule

        rule = load_rule()
    gap = required_gap(
        execution_lag_bars=rule.execution_lag_bars,
        label_horizon_bars=rule.label_horizon_bars,
        max_holding_bars=rule.max_holding_bars,
        embargo_bars=rule.embargo_bars,
    )
    if int(rule.gap_bars) != gap:
        raise ValueError(
            f"rule gap_bars={rule.gap_bars} != required_gap={gap}"
        )
    return gap


def _fold_keys() -> tuple[str, ...]:
    return (
        "train_start",
        "train_end",
        "val_start",
        "val_end",
        "test_start",
        "test_end",
    )


def _to_utc(value) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    if pd.isna(ts):
        raise ValueError("holdout bound cannot be NaT")
    if ts.tzinfo is None:
        return ts.tz_localize("UTC")
    return ts.tz_convert("UTC")


def _validate_timestamps(
    folds: Sequence[dict[str, int]],
    timestamps,
    holdout_start=None,
    holdout_end=None,
) -> None:
    ts = pd.DatetimeIndex(pd.to_datetime(timestamps, utc=True))
    if ts.hasnans:
        raise ValueError("timestamps contain NaT")
    if not ts.is_monotonic_increasing:
        raise ValueError("timestamps must be sorted ascending")
    n = len(ts)
    hs = _to_utc(holdout_start) if holdout_start is not None else None
    he = _to_utc(holdout_end) if holdout_end is not None else None
    if (hs is None) != (he is None):
        raise ValueError("pass both holdout_start and holdout_end")
    if hs is not None and not hs < he:
        raise ValueError("holdout_start must be < holdout_end")
    for i, f in enumerate(folds):
        for key in _fold_keys():
            if f[key] < 0 or f[key] > n:
                raise ValueError(
                    f"fold {i}: {key}={f[key]} outside timestamp range [0, {n}]"
                )
        if hs is not None:
            seg = ts[f["train_start"]:f["test_end"]]
            if len(seg) and bool(((seg >= hs) & (seg < he)).any()):
                t0 = seg[(seg >= hs) & (seg < he)][0]
                raise ValueError(
                    f"fold {i}: split intersects sealed holdout [{hs}, {he}) "
                    f"at {t0}"
                )


def _intervals_overlap(a_start: int, a_end: int, b_start: int, b_end: int) -> bool:
    return a_start < b_end and b_start < a_end


def validate_folds(
    folds: list[dict[str, int]],
    *,
    gap_bars: int | None = None,
    rule: Any | None = None,
    timestamps: Sequence[Any] | None = None,
    holdout_start=None,
    holdout_end=None,
) -> None:
    """Raise ValueError if any fold violates purge/embargo/disjointness rules.

    Checks per fold: train/val/test strictly ordered half-open intervals with
    at least ``gap_bars`` between train->val and val->test.  Across folds:
    test windows are ordered and non-overlapping; a later fold's train or val
    window may not intersect an earlier fold's test window.  With timestamps,
    every split interval is also checked against the sealed holdout.
    """
    if not folds:
        raise ValueError("no folds to validate")
    if gap_bars is None:
        if rule is None:
            gap_bars = required_gap_from_rule()
        else:
            gap_bars = required_gap_from_rule(rule)
    if rule is not None:
        expected = required_gap_from_rule(rule)
        if int(gap_bars) != expected:
            raise ValueError(
                f"gap_bars={gap_bars} does not equal required_gap from rule ({expected})"
            )
    gap_bars = int(gap_bars)
    if gap_bars < 0:
        raise ValueError("gap_bars must be >= 0")

    prev_test_start: int | None = None
    prev_test_end: int | None = None
    for i, f in enumerate(folds):
        for key in _fold_keys():
            if key not in f:
                raise ValueError(f"fold {i}: missing {key}")
            if isinstance(f[key], bool) or not isinstance(f[key], int):
                raise ValueError(f"fold {i}: {key} must be an integer bar index")
        if not (
            0 <= f["train_start"] < f["train_end"] <= f["val_start"] < f["val_end"]
            <= f["test_start"] < f["test_end"]
        ):
            raise ValueError(f"fold {i}: blocks not strictly ordered: {f}")
        if f["val_start"] - f["train_end"] < gap_bars:
            raise ValueError(
                f"fold {i}: train/val gap {f['val_start'] - f['train_end']} < {gap_bars}"
            )
        if f["test_start"] - f["val_end"] < gap_bars:
            raise ValueError(
                f"fold {i}: val/test gap {f['test_start'] - f['val_end']} < {gap_bars}"
            )

        if prev_test_start is not None:
            if f["test_start"] <= prev_test_start:
                raise ValueError(f"fold {i}: test window is not advancing")
            if f["test_start"] < prev_test_end:
                raise ValueError(
                    f"fold {i}: test window overlaps previous fold's test window "
                    f"[{prev_test_start}, {prev_test_end})"
                )

        # Cross-fold label isolation: no later fold's train/val may enter an
        # earlier fold's test window.
        for j in range(i):
            earlier = folds[j]
            for key_name, s_key, e_key in (
                ("train", "train_start", "train_end"),
                ("val", "val_start", "val_end"),
            ):
                if _intervals_overlap(
                    f[s_key], f[e_key], earlier["test_start"], earlier["test_end"]
                ):
                    raise ValueError(
                        f"fold {i}: {key_name} window overlaps fold {j} test window "
                        f"[{earlier['test_start']}, {earlier['test_end']})"
                    )
        prev_test_start = f["test_start"]
        prev_test_end = f["test_end"]

    if timestamps is not None or holdout_start is not None or holdout_end is not None:
        if timestamps is None:
            raise ValueError("holdout validation requires a timestamps array")
        _validate_timestamps(folds, timestamps, holdout_start, holdout_end)


def _folds_satisfy(
    folds: Sequence[dict[str, int]], gap_bars: int
) -> bool:
    try:
        validate_folds(list(folds), gap_bars=gap_bars)
    except ValueError:
        return False
    return True


def build_folds(
    *,
    n_bars: int,
    train_bars: int | None = None,
    val_bars: int | None = None,
    test_bars: int | None = None,
    step_bars: int | None = None,
    gap_bars: int | None = None,
    rule: Any | None = None,
    expanding: bool = False,
    timestamps: Sequence[Any] | None = None,
    holdout_start=None,
    holdout_end=None,
) -> list[dict[str, int]]:
    """Build non-overlapping train/val/test folds with purged boundaries.

    ``step_bars`` is the minimum advance of the training end.  Candidates that
    would overlap an earlier fold's evaluation window are skipped, so rolling
    folds stay label-safe even when ``step_bars`` is smaller than
    ``val_bars + test_bars + 2*gap_bars``.
    """
    if rule is not None:
        train_bars = rule.train_bars if train_bars is None else train_bars
        val_bars = rule.val_bars if val_bars is None else val_bars
        test_bars = rule.test_bars if test_bars is None else test_bars
        step_bars = rule.step_bars if step_bars is None else step_bars
    if None in (train_bars, val_bars, test_bars, step_bars):
        raise ValueError("train/val/test/step bars are required without a rule")
    if min(n_bars, train_bars, val_bars, test_bars, step_bars) <= 0:
        raise ValueError("all sizes must be positive")
    if gap_bars is None:
        gap_bars = required_gap_from_rule(rule)
    else:
        gap_bars = int(gap_bars)
        if rule is not None:
            expected = required_gap_from_rule(rule)
            if gap_bars != expected:
                raise ValueError(
                    f"gap_bars={gap_bars} != required_gap from rule ({expected})"
                )
    if gap_bars < 0:
        raise ValueError("gap_bars must be >= 0")

    folds: list[dict[str, int]] = []
    train_end = int(train_bars)
    while True:
        val_start = train_end + gap_bars
        val_end = val_start + val_bars
        test_start = val_end + gap_bars
        test_end = test_start + test_bars
        if test_end > n_bars:
            break
        train_start = 0 if expanding else train_end - train_bars
        candidate = {
            "train_start": int(train_start),
            "train_end": int(train_end),
            "val_start": int(val_start),
            "val_end": int(val_end),
            "test_start": int(test_start),
            "test_end": int(test_end),
            "gap_bars": int(gap_bars),
        }
        if _folds_satisfy(folds + [candidate], gap_bars) and (
            timestamps is None
            and holdout_start is None
            and holdout_end is None
            or _timestamps_ok(
                folds + [candidate], timestamps, holdout_start, holdout_end
            )
        ):
            folds.append(candidate)
            train_end = max(train_end + int(step_bars), test_end + gap_bars)
        else:
            train_end += int(step_bars)
    if not folds:
        raise ValueError("no valid folds fit in n_bars with the requested shape")
    validate_folds(
        folds,
        gap_bars=gap_bars,
        timestamps=timestamps,
        holdout_start=holdout_start,
        holdout_end=holdout_end,
    )
    return folds


def _timestamps_ok(folds, timestamps, holdout_start, holdout_end) -> bool:
    try:
        if timestamps is None:
            if holdout_start is not None or holdout_end is not None:
                return False
            return True
        _validate_timestamps(folds, timestamps, holdout_start, holdout_end)
        return True
    except ValueError:
        return False


def annotate_folds_with_timestamps(
    folds: Sequence[dict[str, int]],
    timestamps: Sequence[Any],
    *,
    step_hours: float = 1.0,
) -> list[dict[str, Any]]:
    """Add half-open UTC timestamp bounds to bar-index folds.

    The end bound of each block is the timestamp of the next available bar (or
    ``last_timestamp + step`` for the final block).  This keeps ``end``
    exclusive so ``filter_half_open`` matches the bar-index interval exactly.
    """
    ts = pd.DatetimeIndex(pd.to_datetime(timestamps, utc=True))
    if not ts.is_monotonic_increasing or ts.hasnans:
        raise ValueError("timestamps must be sorted UTC without NaT")
    n = len(ts)
    step = pd.Timedelta(hours=step_hours)

    def bound(idx: int) -> str:
        if idx < n:
            value = ts[idx]
        else:
            value = ts[n - 1] + step
        return value.tz_convert("UTC").isoformat().replace("+00:00", "Z")

    out: list[dict[str, Any]] = []
    for i, f in enumerate(folds):
        item: dict[str, Any] = {"fold": i, **f}
        for name in ("train", "val", "test"):
            item[f"{name}_start_ts"] = bound(f[f"{name}_start"])
            item[f"{name}_end_ts"] = bound(f[f"{name}_end"])
        out.append(item)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-bars", type=int, required=True)
    ap.add_argument("--train-bars", type=int, default=None)
    ap.add_argument("--val-bars", type=int, default=None)
    ap.add_argument("--test-bars", type=int, default=None)
    ap.add_argument("--step-bars", type=int, default=None)
    ap.add_argument("--purge-bars", type=int, default=None,
                    help="L = execution_lag + max(horizon, holding, triple_barrier)")
    ap.add_argument("--embargo-bars", type=int, default=None)
    ap.add_argument("--rule", default=str(REPO / "spec" / "wave3" / "selection_rule.md"))
    ap.add_argument("--expanding", action="store_true")
    args = ap.parse_args(argv)

    from yuka.ml.rule import load_rule

    rule = load_rule(args.rule)
    gap_rule = required_gap_from_rule(rule)
    if args.purge_bars is None and args.embargo_bars is None:
        gap = gap_rule
    else:
        purge = (
            rule.execution_lag_bars
            + max(rule.label_horizon_bars, rule.max_holding_bars)
            if args.purge_bars is None
            else args.purge_bars
        )
        embargo = rule.embargo_bars if args.embargo_bars is None else args.embargo_bars
        gap = int(purge) + int(embargo)
        if gap != gap_rule:
            raise ValueError(
                f"gap {gap} does not equal required_gap from rule ({gap_rule})"
            )
    folds = build_folds(
        n_bars=args.n_bars,
        train_bars=args.train_bars if args.train_bars is not None else rule.train_bars,
        val_bars=args.val_bars if args.val_bars is not None else rule.val_bars,
        test_bars=args.test_bars if args.test_bars is not None else rule.test_bars,
        step_bars=args.step_bars if args.step_bars is not None else rule.step_bars,
        gap_bars=gap,
        rule=rule,
        expanding=args.expanding,
    )
    print(
        json.dumps(
            {
                "n_folds": len(folds),
                "gap_bars": gap,
                "rule_hash": rule.hash,
                "folds": folds,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
