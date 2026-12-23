"""Causal feature/label separation and forward log-return labels.

A label at bar close ``t_i`` is the log return from ``t_i`` to ``t_i + H``
bars, i.e. it deliberately reads bars ``(t_i, t_i + H]``.  Features and
signals at ``t_i`` use only bars closed at or before ``t_i``.  Every
intermediate hourly timestamp in ``(t_i, t_i + H]`` must be present: a gap
produces ``NaN``, never a shorter-horizon substitute and never a fill.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from .rule import load_rule

DEFAULT_HORIZONS: tuple[int, ...] = (1, 4, 24)


def _require_utc_index(obj: pd.Series | pd.DataFrame) -> None:
    if not isinstance(obj.index, pd.DatetimeIndex):
        raise ValueError("expected a DatetimeIndex of bar-close timestamps")
    if obj.index.tz is None:
        raise ValueError("bar-close index must be timezone-aware UTC")
    if len(obj.index) and obj.index[0].utcoffset() != pd.Timedelta(0).to_pytimedelta():
        raise ValueError("bar-close index must be UTC")
    if obj.index.hasnans:
        raise ValueError("bar-close index contains NaT")
    if not obj.index.is_monotonic_increasing:
        raise ValueError("bar-close index must be sorted ascending")
    if obj.index.has_duplicates:
        raise ValueError("bar-close index contains duplicate timestamps")


def _step_delta(step: str | pd.Timedelta) -> pd.Timedelta:
    delta = pd.Timedelta(step)
    if delta <= pd.Timedelta(0):
        raise ValueError("step must be positive")
    return delta


def forward_log_returns(
    close: pd.Series,
    horizon: int,
    *,
    step: str | pd.Timedelta = "1h",
) -> pd.Series:
    """Forward log return ``log(close[t+H] / close[t])`` aligned by timestamp.

    The result is indexed exactly like ``close``.  A row is ``NaN`` unless
    every grid timestamp ``t + 1*step ... t + H*step`` exists in ``close`` with
    a positive finite close.  Timestamps are never inferred positionally.
    """
    if not isinstance(horizon, (int, np.integer)) or isinstance(horizon, bool):
        raise ValueError("horizon must be an integer")
    horizon = int(horizon)
    if horizon <= 0:
        raise ValueError("horizon must be >= 1")
    if not isinstance(close, pd.Series):
        raise ValueError("close must be a pandas Series")
    _require_utc_index(close)
    if len(close) == 0:
        return pd.Series(index=close.index, dtype="float64", name=f"ret_h{horizon}")

    delta = _step_delta(step)
    values = pd.to_numeric(close, errors="coerce").astype("float64")
    if not np.isfinite(values.to_numpy()).any():
        return pd.Series(np.nan, index=close.index, dtype="float64", name=f"ret_h{horizon}")

    # Build the complete expected grid so positional shifts are timestamp-exact.
    grid = pd.date_range(
        start=close.index[0],
        end=close.index[-1],
        freq=delta,
        tz="UTC",
    )
    aligned = values.reindex(grid)
    positive = aligned.where(np.isfinite(aligned) & (aligned > 0.0))
    present = positive.notna()

    future = positive.shift(-horizon)
    future_valid = present.copy()
    for k in range(1, horizon + 1):
        future_valid &= present.shift(-k, fill_value=False).astype(bool)
    future_valid &= future.notna()

    log_ret = np.log(future / positive)
    out = log_ret.where(future_valid)
    out = out.reindex(close.index)
    out.name = f"ret_h{horizon}"
    return out.astype("float64")


def threshold_from_bps(bps: float) -> float:
    """Convert a one-way or round-trip neutral band in basis points to log-return units."""
    if not np.isfinite(bps) or bps < 0:
        raise ValueError("bps must be finite and >= 0")
    return float(bps) / 10000.0


def direction_labels(
    returns: pd.Series,
    threshold: float,
) -> pd.Series:
    """Map returns to ``-1 / 0 / +1`` with a neutral band ``|r| <= threshold``.

    Missing returns stay ``NaN``.  Threshold is in log-return units.
    """
    if not np.isfinite(threshold) or threshold < 0:
        raise ValueError("threshold must be finite and >= 0")
    r = pd.to_numeric(returns, errors="coerce").astype("float64")
    out = pd.Series(np.nan, index=r.index, dtype="float64", name="direction")
    valid = r.notna() & np.isfinite(r)
    out[valid & (r > threshold)] = 1.0
    out[valid & (r < -threshold)] = -1.0
    out[valid & (r.abs() <= threshold)] = 0.0
    return out


def compute_labels(
    bars: pd.DataFrame,
    *,
    horizons: Sequence[int] = DEFAULT_HORIZONS,
    neutral_threshold: float | None = None,
    neutral_bps: float | None = None,
    step: str | pd.Timedelta = "1h",
) -> pd.DataFrame:
    """Compute forward log-return labels for every horizon in ``horizons``.

    Columns are ``ret_h{H}`` (and ``dir_h{H}`` when a neutral threshold is
    given).  ``neutral_bps`` is converted with :func:`threshold_from_bps`; it
    is mutually exclusive with ``neutral_threshold``.  No zero-fill.
    """
    if "close" not in bars.columns:
        raise ValueError("bars must contain a 'close' column")
    _require_utc_index(bars)
    if neutral_threshold is not None and neutral_bps is not None:
        raise ValueError("pass neutral_threshold or neutral_bps, not both")
    threshold = neutral_threshold
    if neutral_bps is not None:
        threshold = threshold_from_bps(neutral_bps)
    if threshold is not None and (not np.isfinite(threshold) or threshold < 0):
        raise ValueError("neutral threshold must be finite and >= 0")

    out = pd.DataFrame(index=bars.index)
    seen: set[int] = set()
    for h in horizons:
        if h in seen:
            continue
        seen.add(h)
        ret = forward_log_returns(bars["close"], int(h), step=step)
        out[f"ret_h{int(h)}"] = ret
        if threshold is not None:
            out[f"dir_h{int(h)}"] = direction_labels(ret, float(threshold))
    return out


def label_horizons() -> tuple[int, ...]:
    """Horizons required by the frozen rule's information span."""
    rule = load_rule()
    return tuple(sorted({1, 4, int(rule.label_horizon_bars)}))


__all__ = [
    "DEFAULT_HORIZONS",
    "compute_labels",
    "direction_labels",
    "forward_log_returns",
    "label_horizons",
    "threshold_from_bps",
]
