"""D1 deterministic training-fold sample weights.

Frozen formula (``spec/wave3/selection_rule.md`` §3), for training bar close
time ``t_i`` and validation start ``t_val_start``:

    d_i = max(0, (t_val_start - t_i) / 86400)
    w_i = max(0.25, 0.5 ** (d_i / 180.0))
    w_i = w_i / mean(w over this fold's training rows)

Weights apply to training rows only.  Validation, fold-test, OOS and holdout
metrics are unweighted, and a row at or after ``holdout_start`` may never
receive a weight.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .rule import load_rule

SECONDS_PER_DAY = 86400.0


def _to_utc(value) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    if pd.isna(ts):
        raise ValueError("timestamp cannot be NaT")
    if ts.tzinfo is None:
        return ts.tz_localize("UTC")
    return ts.tz_convert("UTC")


def _index_to_utc(index) -> pd.DatetimeIndex:
    idx = pd.DatetimeIndex(index)
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    else:
        idx = idx.tz_convert("UTC")
    if idx.hasnans:
        raise ValueError("index contains NaT")
    return idx


def decay_weights_raw(
    index,
    val_start,
    *,
    half_life_days: float = 180.0,
    floor: float = 0.25,
) -> pd.Series:
    """Unnormalised D1 decay weights (before dividing by the fold mean)."""
    if not (np.isfinite(half_life_days) and half_life_days > 0):
        raise ValueError("half_life_days must be > 0")
    if not (np.isfinite(floor) and 0.0 < floor <= 1.0):
        raise ValueError("floor must be in (0, 1]")
    idx = _index_to_utc(index)
    val_ts = _to_utc(val_start)
    age_days = np.maximum(
        0.0,
        (val_ts.value - idx.asi8) / (SECONDS_PER_DAY * 1_000_000_000),
    )
    raw = np.maximum(float(floor), 0.5 ** (age_days / float(half_life_days)))
    return pd.Series(raw, index=idx, dtype="float64")


def fold_train_weights(
    train_index,
    val_start,
    *,
    half_life_days: float | None = None,
    floor: float | None = None,
    holdout_start=None,
) -> pd.Series:
    """D1 weights for one training fold, normalised to mean 1.

    Raises if the training index is empty, contains a timestamp at/after
    ``holdout_start`` (default: frozen rule holdout start), or contains NaT.
    """
    rule = load_rule()
    half_life = rule.weight_half_life_days if half_life_days is None else float(half_life_days)
    floor_val = rule.weight_floor if floor is None else float(floor)
    holdout = _to_utc(rule.holdout_start_utc if holdout_start is None else holdout_start)

    idx = _index_to_utc(train_index)
    if len(idx) == 0:
        raise ValueError("cannot weight an empty training fold")
    if bool((idx >= holdout).any()):
        raise ValueError(
            "holdout row cannot receive a D1 weight: "
            f"max train timestamp {idx.max()} >= holdout_start {holdout}"
        )

    raw = decay_weights_raw(
        idx, val_start, half_life_days=half_life, floor=floor_val
    )
    mean = float(raw.mean())
    if not np.isfinite(mean) or mean <= 0:
        raise ValueError("invalid raw weight mean")
    w = raw / mean
    w.name = "weight"
    return w


def unit_weights(index, *, name: str = "weight") -> pd.Series:
    """Unweighted vector (w = 1) for validation / fold-test / OOS / holdout."""
    idx = _index_to_utc(index)
    return pd.Series(1.0, index=idx, dtype="float64", name=name)


def weights_config() -> dict:
    """Frozen D1 constants as recorded in fold/round artifacts."""
    rule = load_rule()
    return {
        "half_life_days": rule.weight_half_life_days,
        "floor": rule.weight_floor,
        "normalization": rule.weight_normalization,
        "scope": rule.weight_scope,
    }


__all__ = [
    "SECONDS_PER_DAY",
    "decay_weights_raw",
    "fold_train_weights",
    "unit_weights",
    "weights_config",
]
