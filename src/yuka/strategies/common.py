"""Causal helpers shared by the TradingView strategy ports.

All arrays in this module are causal: a value at index ``i`` depends only on
bars ``0..i``.  Bars are indexed by their **close** timestamp (tz-aware UTC),
matching ``yuka.data.load_governed_bars``.

Higher-timeframe helpers only expose an HTF bar once it has closed.  Two
alignment conventions are implemented explicitly:

* ``align_htf(..., query="open")`` mirrors Pine ``request.security`` with
  default ``barmerge.lookahead_off`` on historical bars: a base bar sees the
  last HTF bar whose close time is at or before the base bar's open time.
* ``align_htf(..., query="close")`` matches the Wave 3 data contract: an HTF
  bar closing at ``C`` is visible at/after ``C``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

# Reuse the TDX operator layer wherever the semantics are identical.
from ..features import ref

__all__ = [
    "DEFAULT_TICK",
    "PositionState",
    "align_htf",
    "atr",
    "bar_duration",
    "change",
    "crossover",
    "crossunder",
    "ema",
    "highest",
    "htf_resample",
    "lowest",
    "percentrank",
    "pine_sum",
    "rma",
    "rsi",
    "sma",
    "stdev_pop",
    "true_range",
    "validate_bars",
]

# Pine uses ``syminfo.mintick`` in two floors.  The Bybit perp tick is a symbol
# property, not a strategy parameter; a tiny floor preserves the rules without
# inventing a symbol mapping.
DEFAULT_TICK = 1e-8

_REQUIRED_COLUMNS = ("open", "high", "low", "close", "volume")


def validate_bars(bars: pd.DataFrame) -> None:
    if not isinstance(bars, pd.DataFrame):
        raise TypeError("bars must be a pandas DataFrame")
    missing = [c for c in _REQUIRED_COLUMNS if c not in bars.columns]
    if missing:
        raise ValueError(f"bars missing required columns: {missing}")
    if not isinstance(bars.index, pd.DatetimeIndex):
        raise TypeError("bars index must be a DatetimeIndex of bar-close times")
    if bars.index.tz is None:
        raise ValueError("bars index must be tz-aware UTC")
    if len(bars) > 1 and not bars.index.is_monotonic_increasing:
        raise ValueError("bars index must be sorted ascending")
    if bars.index.has_duplicates:
        raise ValueError("bars index must be unique")


def bar_duration(index: pd.DatetimeIndex) -> pd.Timedelta:
    """Infer the bar step from the index (median positive gap)."""
    if len(index) < 2:
        return pd.Timedelta(hours=1)
    diffs = np.diff(index.asi8)
    diffs = diffs[diffs > 0]
    if len(diffs) == 0:
        return pd.Timedelta(hours=1)
    return pd.Timedelta(int(np.median(diffs)), unit="ns")


def _as_float(x) -> np.ndarray:
    return np.asarray(x, dtype=np.float64)


def ema(x, n: int) -> np.ndarray:
    """Pine ``ta.ema``: SMA seed at ``n-1``, then alpha = 2/(n+1)."""
    if n < 1:
        raise ValueError("n must be >= 1")
    x = _as_float(x)
    out = np.full(len(x), np.nan)
    if len(x) < n:
        return out
    seed = x[:n]
    if not np.isnan(seed).any():
        out[n - 1] = float(np.mean(seed))
    alpha = 2.0 / (n + 1.0)
    for i in range(n, len(x)):
        prev = out[i - 1]
        if np.isnan(prev) or np.isnan(x[i]):
            out[i] = np.nan
        else:
            out[i] = alpha * x[i] + (1.0 - alpha) * prev
    return out


def sma(x, n: int) -> np.ndarray:
    """Pine ``ta.sma``: NaN until ``n`` valid observations exist."""
    if n < 1:
        raise ValueError("n must be >= 1")
    return (
        pd.Series(_as_float(x), dtype="float64")
        .rolling(n, min_periods=n)
        .mean()
        .to_numpy(dtype=np.float64)
    )


def stdev_pop(x, n: int) -> np.ndarray:
    """Pine ``ta.stdev``: population standard deviation (divisor n)."""
    if n < 1:
        raise ValueError("n must be >= 1")
    return (
        pd.Series(_as_float(x), dtype="float64")
        .rolling(n, min_periods=n)
        .std(ddof=0)
        .to_numpy(dtype=np.float64)
    )


def rma(x, n: int) -> np.ndarray:
    """Pine ``ta.rma`` (Wilder): SMA seed of first n valid values, alpha=1/n.

    Leading NaNs are skipped; the seed is the SMA of the first ``n``
    consecutive valid observations.
    """
    if n < 1:
        raise ValueError("n must be >= 1")
    x = _as_float(x)
    out = np.full(len(x), np.nan)
    start = None
    for i in range(n - 1, len(x)):
        window = x[i - n + 1 : i + 1]
        if not np.isnan(window).any():
            start = i
            break
    if start is None:
        return out
    out[start] = float(np.mean(x[start - n + 1 : start + 1]))
    alpha = 1.0 / n
    for i in range(start + 1, len(x)):
        prev = out[i - 1]
        if np.isnan(prev) or np.isnan(x[i]):
            out[i] = np.nan
        else:
            out[i] = alpha * x[i] + (1.0 - alpha) * prev
    return out


def true_range(high, low, close) -> np.ndarray:
    """Pine ``ta.tr(true)``: gap-aware true range."""
    high = _as_float(high)
    low = _as_float(low)
    close = _as_float(close)
    n = len(close)
    prev_close = np.full(n, np.nan)
    if n > 1:
        prev_close[1:] = close[:-1]
    base = high - low
    out = base.copy()
    valid = ~np.isnan(prev_close)
    out[valid] = np.maximum.reduce(
        [
            base[valid],
            np.abs(high[valid] - prev_close[valid]),
            np.abs(low[valid] - prev_close[valid]),
        ]
    )
    return out


def atr(high, low, close, n: int) -> np.ndarray:
    """Pine ``ta.atr``: ``ta.rma(ta.tr(true), n)``."""
    return rma(true_range(high, low, close), n)


def rsi(close, n: int) -> np.ndarray:
    """Pine ``ta.rsi`` using Wilder RMA of gains/losses."""
    close = _as_float(close)
    diff = np.full(len(close), np.nan)
    if len(close) > 1:
        diff[1:] = close[1:] - close[:-1]
    gain = np.where(np.isnan(diff), np.nan, np.maximum(diff, 0.0))
    loss = np.where(np.isnan(diff), np.nan, np.maximum(-diff, 0.0))
    up = rma(gain, n)
    down = rma(loss, n)
    out = np.full(len(close), np.nan)
    valid = ~np.isnan(up) & ~np.isnan(down)
    out[valid & (down == 0.0)] = 100.0
    out[valid & (down != 0.0) & (up == 0.0)] = 0.0
    mid = valid & (down != 0.0) & (up != 0.0)
    out[mid] = 100.0 - 100.0 / (1.0 + up[mid] / down[mid])
    return out


def change(x, n: int = 1) -> np.ndarray:
    """Pine ``ta.change(x, n)``."""
    x = _as_float(x)
    prev = ref(x, n)
    return x - prev


def highest(x, n: int) -> np.ndarray:
    """Pine ``ta.highest``: NaN until ``n`` bars are available."""
    return (
        pd.Series(_as_float(x), dtype="float64")
        .rolling(n, min_periods=n)
        .max()
        .to_numpy(dtype=np.float64)
    )


def lowest(x, n: int) -> np.ndarray:
    """Pine ``ta.lowest``: NaN until ``n`` bars are available."""
    return (
        pd.Series(_as_float(x), dtype="float64")
        .rolling(n, min_periods=n)
        .min()
        .to_numpy(dtype=np.float64)
    )


def pine_sum(x, n: int) -> np.ndarray:
    """Pine ``math.sum``: NaN until ``n`` valid observations exist."""
    return (
        pd.Series(_as_float(x), dtype="float64")
        .rolling(n, min_periods=n)
        .sum()
        .to_numpy(dtype=np.float64)
    )


def percentrank(x, n: int) -> np.ndarray:
    """Pine ``ta.percentrank``.

    Ranks the current value against the previous ``n`` bars: percentage of
    those ``n`` values that are <= the current value (ties count), ignoring
    NaNs in the comparison window.  NaN before ``n`` previous bars exist; a NaN
    current value yields 0, matching TradingView's comparison behaviour.
    """
    x = _as_float(x)
    out = np.full(len(x), np.nan)
    if n < 1:
        raise ValueError("n must be >= 1")
    for i in range(n, len(x)):
        cur = x[i]
        if np.isnan(cur):
            out[i] = 0.0
            continue
        prev = x[i - n : i]
        mask = ~np.isnan(prev)
        count = int(np.sum(prev[mask] <= cur))
        out[i] = 100.0 * count / n
    return out


def crossover(a, b) -> np.ndarray:
    a = _as_float(a)
    b = _as_float(b)
    out = np.zeros(len(a), dtype=bool)
    if len(a) > 1:
        out[1:] = (a[1:] > b[1:]) & (a[:-1] <= b[:-1])
    return out


def crossunder(a, b) -> np.ndarray:
    a = _as_float(a)
    b = _as_float(b)
    out = np.zeros(len(a), dtype=bool)
    if len(a) > 1:
        out[1:] = (a[1:] < b[1:]) & (a[:-1] >= b[:-1])
    return out


# ---------------------------------------------------------------------------
# Higher-timeframe resampling and causal alignment
# ---------------------------------------------------------------------------


def _bucket_start(open_time: pd.DatetimeIndex, rule: str) -> pd.DatetimeIndex:
    rule = rule.lower()
    if rule in ("4h", "240min"):
        return open_time.floor("4h")
    if rule in ("d", "1d", "1day", "day"):
        return open_time.floor("D")
    if rule in ("w", "1w", "week"):
        day = open_time.floor("D")
        return day - pd.to_timedelta(day.weekday, unit="D")
    raise ValueError(f"unsupported HTF rule: {rule}")


def _rule_delta(rule: str) -> pd.Timedelta:
    rule = rule.lower()
    if rule in ("4h", "240min"):
        return pd.Timedelta(hours=4)
    if rule in ("d", "1d", "1day", "day"):
        return pd.Timedelta(days=1)
    if rule in ("w", "1w", "week"):
        return pd.Timedelta(days=7)
    raise ValueError(f"unsupported HTF rule: {rule}")


def htf_resample(bars: pd.DataFrame, rule: str) -> pd.DataFrame:
    """Aggregate closed base bars into complete higher-timeframe bars.

    The returned frame is indexed by HTF **close** times.  A bucket is emitted
    only when its close time is <= the last base bar's close, so a truncated
    prefix can never contain a partially formed HTF bar.
    """
    validate_bars(bars)
    if len(bars) == 0:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    dur = bar_duration(bars.index)
    open_time = bars.index - dur
    bucket = _bucket_start(open_time, rule)
    delta = _rule_delta(rule)
    df = pd.DataFrame(
        {
            "bucket": bucket,
            "open": bars["open"].to_numpy(dtype=np.float64),
            "high": bars["high"].to_numpy(dtype=np.float64),
            "low": bars["low"].to_numpy(dtype=np.float64),
            "close": bars["close"].to_numpy(dtype=np.float64),
            "volume": bars["volume"].to_numpy(dtype=np.float64),
        }
    )
    grouped = (
        df.groupby("bucket", sort=True)
        .agg(
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
            volume=("volume", "sum"),
        )
    )
    htf_close = grouped.index + delta
    keep = htf_close <= bars.index[-1]
    grouped = grouped.iloc[np.asarray(keep)]
    grouped.index = htf_close[np.asarray(keep)]
    grouped.index.name = "close_time"
    return grouped


def align_htf(
    base_index: pd.DatetimeIndex,
    base_duration: pd.Timedelta,
    htf_index: pd.DatetimeIndex,
    htf_values,
    *,
    query: str = "open",
    extra_shift: int = 0,
) -> np.ndarray:
    """Map HTF values onto base bar-close rows without look-ahead.

    ``query="open"``: base row sees the last HTF bar closed at or before the
    base bar's open (Pine default ``request.security`` on historical bars).
    ``query="close"``: base row sees the last HTF bar closed at or before the
    base bar's close (Wave 3 visibility rule: HTF data visible at/after close).
    ``extra_shift`` shifts the resulting base series forward by that many base
    bars (e.g. Pine's ``[1]`` non-repaint wrapper).
    """
    values = _as_float(htf_values)
    out = np.full(len(base_index), np.nan)
    if len(htf_index) == 0:
        return out
    if query == "open":
        probe = (base_index - base_duration).asi8
    elif query == "close":
        probe = base_index.asi8
    else:
        raise ValueError("query must be 'open' or 'close'")
    pos = np.searchsorted(htf_index.asi8, probe, side="right") - 1
    valid = pos >= 0
    out[valid] = values[pos[valid]]
    if extra_shift:
        out = ref(out, int(extra_shift))
    return out


# ---------------------------------------------------------------------------
# Execution state helper (one position at a time, stop orders handle gaps)
# ---------------------------------------------------------------------------


@dataclass
class PositionState:
    """Minimal one-position execution state with a stop level.

    Stop exits fill at the bar open when the open gaps through the stop, else
    at the stop price when the bar's range reaches it.
    """

    side: int = 0
    entry_price: float = np.nan
    stop: float = np.nan
    init_stop: float = np.nan
    best_price: float = np.nan

    def open(self, side: int, price: float, stop: float) -> None:
        self.side = int(side)
        self.entry_price = float(price)
        self.stop = float(stop) if stop is not None else np.nan
        self.init_stop = self.stop
        self.best_price = np.nan

    def close(self) -> None:
        self.side = 0
        self.entry_price = np.nan
        self.stop = np.nan
        self.init_stop = np.nan
        self.best_price = np.nan

    def check_stop(self, open_: float, high: float, low: float) -> tuple[int, float]:
        """Return ``(stopped_side, fill_price)``; side is +1 long, -1 short."""
        if self.side == 0 or np.isnan(self.stop):
            return 0, np.nan
        if self.side > 0:
            if open_ <= self.stop:
                return 1, float(open_)
            if low <= self.stop:
                return 1, float(self.stop)
        else:
            if open_ >= self.stop:
                return -1, float(open_)
            if high >= self.stop:
                return -1, float(self.stop)
        return 0, np.nan
