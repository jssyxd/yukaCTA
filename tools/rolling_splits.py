#!/usr/bin/env python3
"""Rolling walk-forward split builder with purge/embargo boundaries.

Wave 4 extends the frozen Wave 3 split guard from non-overlapping fold blocks
to standard rolling retraining.  Each fold is an independent experiment:

    train [train_start, train_end)  | gap | val [val_start, val_end)
    | gap | test [test_start, test_end)

Every boundary has at least ``gap_bars`` bars of purge/embargo between blocks.
Later folds may reuse earlier *test* bars as historical training data, which is
the point of walk-forward retraining; they may never see their own future test
bars.  Test windows are non-overlapping and are checked against the sealed
holdout when timestamps are supplied.

Usage:
    python tools/rolling_splits.py --n-bars 8754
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


def build_rolling_folds(
    *,
    n_bars: int,
    train_bars: int,
    val_bars: int,
    test_bars: int,
    gap_bars: int,
    initial_train_end: int | None = None,
    max_folds: int | None = None,
) -> list[dict[str, int]]:
    """Build rolling folds ending at the previous fold's test end.

    The first train window ends at ``initial_train_end`` (default
    ``train_bars``).  Every subsequent train window ends at the previous fold's
    ``test_end``; its start is ``train_end - train_bars``.  This gives a fixed
    look-back training window and a fresh walk-forward test window each fold.
    """
    if min(n_bars, train_bars, val_bars, test_bars) <= 0:
        raise ValueError("n_bars/train/val/test must be positive")
    if gap_bars < 0:
        raise ValueError("gap_bars must be >= 0")
    train_end = int(train_bars if initial_train_end is None else initial_train_end)
    if train_end < train_bars:
        raise ValueError("initial_train_end must be >= train_bars")
    folds: list[dict[str, int]] = []
    while True:
        train_start = max(0, train_end - train_bars)
        val_start = train_end + gap_bars
        val_end = val_start + val_bars
        test_start = val_end + gap_bars
        test_end = test_start + test_bars
        if test_end > n_bars:
            break
        folds.append(
            {
                "train_start": int(train_start),
                "train_end": int(train_end),
                "val_start": int(val_start),
                "val_end": int(val_end),
                "test_start": int(test_start),
                "test_end": int(test_end),
                "gap_bars": int(gap_bars),
            }
        )
        if max_folds is not None and len(folds) >= int(max_folds):
            break
        # Training for the next fold ends where this fold's test ends.
        train_end = test_end
    if not folds:
        raise ValueError("no valid rolling folds fit in n_bars with the requested shape")
    validate_rolling_folds(
        folds, n_bars=n_bars, gap_bars=gap_bars, allow_history_reuse=True
    )
    return folds


def validate_rolling_folds(
    folds: Sequence[dict[str, int]],
    *,
    n_bars: int,
    gap_bars: int,
    allow_history_reuse: bool = True,
    timestamps: Sequence[Any] | None = None,
    holdout_start: Any | None = None,
    holdout_end: Any | None = None,
) -> None:
    """Validate rolling folds, including purge gaps and non-overlapping tests."""
    if not folds:
        raise ValueError("no folds to validate")
    gap = int(gap_bars)
    prev_test_start: int | None = None
    prev_test_end: int | None = None
    for i, f in enumerate(folds):
        keys = (
            "train_start",
            "train_end",
            "val_start",
            "val_end",
            "test_start",
            "test_end",
        )
        for key in keys:
            if key not in f or isinstance(f[key], bool) or not isinstance(f[key], int):
                raise ValueError(f"fold {i}: {key} must be an integer bar index")
        if not (
            0 <= f["train_start"] < f["train_end"] <= f["val_start"] < f["val_end"]
            <= f["test_start"] < f["test_end"] <= n_bars
        ):
            raise ValueError(f"fold {i}: blocks not ordered within [0, {n_bars}]: {f}")
        if f["train_end"] - f["train_start"] > n_bars:
            raise ValueError(f"fold {i}: train window exceeds n_bars")
        if f["val_start"] - f["train_end"] < gap:
            raise ValueError(
                f"fold {i}: train/val gap {f['val_start'] - f['train_end']} < {gap}"
            )
        if f["test_start"] - f["val_end"] < gap:
            raise ValueError(
                f"fold {i}: val/test gap {f['test_start'] - f['val_end']} < {gap}"
            )
        if int(f.get("gap_bars", gap)) != gap:
            raise ValueError(f"fold {i}: declared gap_bars != {gap}")
        if prev_test_start is not None:
            if f["test_start"] < prev_test_end:
                raise ValueError(f"fold {i}: test window overlaps previous test")
            if f["test_start"] <= prev_test_start:
                raise ValueError(f"fold {i}: test window is not advancing")
            if not allow_history_reuse:
                for s_key, e_key in (("train_start", "train_end"), ("val_start", "val_end")):
                    if f[s_key] < prev_test_end and f[e_key] > prev_test_start:
                        raise ValueError(f"fold {i}: history window overlaps previous test")
        prev_test_start, prev_test_end = f["test_start"], f["test_end"]

    if timestamps is not None:
        ts = pd.DatetimeIndex(pd.to_datetime(timestamps, utc=True))
        if ts.hasnans or not ts.is_monotonic_increasing:
            raise ValueError("timestamps must be sorted UTC without NaT")
        if len(ts) != n_bars:
            raise ValueError(f"timestamps length {len(ts)} != n_bars {n_bars}")
        hs = _utc_or_none(holdout_start)
        he = _utc_or_none(holdout_end)
        if (hs is None) != (he is None):
            raise ValueError("pass both holdout_start and holdout_end")
        for i, f in enumerate(folds):
            # Boundary at index n is the first bar after the pre-holdout frame.
            end_idx = min(int(f["test_end"]), len(ts) - 1)
            max_ts = ts[end_idx]
            if hs is not None and not he is None:
                if max_ts >= hs:
                    raise ValueError(
                        f"fold {i}: test end {max_ts} reaches sealed holdout {hs}"
                    )
                if f["test_end"] < len(ts) and ts[min(f["test_end"], len(ts) - 1)] >= hs:
                    raise ValueError(f"fold {i}: test end boundary enters holdout")


def _utc_or_none(value: Any) -> pd.Timestamp | None:
    if value is None:
        return None
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        return ts.tz_localize("UTC")
    return ts.tz_convert("UTC")


def annotate_folds(
    folds: Sequence[dict[str, int]],
    index: pd.DatetimeIndex,
    *,
    step: pd.Timedelta,
) -> list[dict[str, Any]]:
    """Attach UTC timestamp bounds using ``[start, end)`` half-open semantics.

    ``*_start_ts`` is the first included bar close.  ``*_end_ts`` is the first
    close strictly after the block (the next bar's close, or last bar + step).
    These bounds can be passed directly to ``wrangle_frame(start, end)`` and
    ``slice_rows`` without an off-by-one bar.
    """
    ts = pd.DatetimeIndex(pd.to_datetime(index, utc=True))
    if ts.hasnans or not ts.is_monotonic_increasing or len(ts) == 0:
        raise ValueError("index must be sorted UTC without NaT")
    step = pd.Timedelta(step)
    if step <= pd.Timedelta(0):
        raise ValueError("step must be positive")

    def bound(idx: int) -> str:
        if idx < len(ts):
            value = ts[idx]
        else:
            value = ts[-1] + step
        return value.tz_convert("UTC").isoformat().replace("+00:00", "Z")

    out: list[dict[str, Any]] = []
    for i, f in enumerate(folds):
        item: dict[str, Any] = {"fold": i, "name": f"fold_{i:02d}", **f}
        for name in ("train", "val", "test"):
            item[f"{name}_start_ts"] = bound(f[f"{name}_start"])
            item[f"{name}_end_ts"] = bound(f[f"{name}_end"])
        out.append(item)
    return out


def validate_timestamps(
    folds: Sequence[dict[str, int]],
    index: pd.DatetimeIndex,
    *,
    gap_bars: int,
    holdout_start: Any | None = None,
    holdout_end: Any | None = None,
) -> None:
    """Validate timestamp gaps in bars and holdout exclusion."""
    ts = pd.DatetimeIndex(pd.to_datetime(index, utc=True))
    if len(ts) < 2:
        raise ValueError("need at least two timestamps")
    step = pd.Timedelta(ts[1] - ts[0])
    if step <= pd.Timedelta(0):
        raise ValueError("timestamps are not increasing")
    hs = _utc_or_none(holdout_start)
    for i, f in enumerate(folds):
        for left, right in (
            ("train_end", "val_start"),
            ("val_end", "test_start"),
        ):
            gap = int(f[right]) - int(f[left])
            if gap < int(gap_bars):
                raise ValueError(f"fold {i}: bar gap {gap} < {gap_bars}")
        # Ensure every OOS bar is before the holdout start.
        if hs is not None:
            end_idx = min(int(f["test_end"]), len(ts) - 1)
            if ts[end_idx] >= hs:
                raise ValueError(f"fold {i}: timestamp {ts[end_idx]} reaches holdout {hs}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-bars", type=int, required=True)
    ap.add_argument("--train-bars", type=int, default=1620)
    ap.add_argument("--val-bars", type=int, default=270)
    ap.add_argument("--test-bars", type=int, default=720)
    ap.add_argument("--gap-bars", type=int, default=49)
    args = ap.parse_args(argv)
    folds = build_rolling_folds(
        n_bars=args.n_bars,
        train_bars=args.train_bars,
        val_bars=args.val_bars,
        test_bars=args.test_bars,
        gap_bars=args.gap_bars,
    )
    print(json.dumps({"n_bars": args.n_bars, "n_folds": len(folds), "folds": folds}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
