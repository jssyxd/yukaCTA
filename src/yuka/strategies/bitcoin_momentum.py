"""Causal port of "Bitcoin Momentum Strategy" (ZenAndTheArtOfTrading).

Pine source:
``strategies/tradingview/bitcoin-momentum-strategy-zenandtheartoftrading/``
(sha256 5b3d33f70bade3751ec4a672c6aff86c5ea46abaa37fee89fc830f06094e904d).

Pure signals: ATR(5), EMA(20) on the chart timeframe, weekly EMA(20) aligned
without repaint, bullish/caution flags.  Execution state: one long position,
the ratcheting ATR trailing stop and next-open entry/exit orders.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .common import (
    align_htf,
    atr,
    bar_duration,
    ema,
    highest,
    htf_resample,
    validate_bars,
)

DEFAULTS = {
    "higher_timeframe": "W",
    "ema_length": 20,
    "atr_length": 5,
    "trail_lookback": 7,
    "trail_mult": 0.2,
    "exit_on_last_bar": False,
    "start_time": pd.Timestamp("2000-01-01 13:30", tz="UTC"),
    "end_time": pd.Timestamp("2099-01-01 19:30", tz="UTC"),
}

SLUG = "bitcoin-momentum-strategy-zenandtheartoftrading"
SOURCE_SHA256 = "5b3d33f70bade3751ec4a672c6aff86c5ea46abaa37fee89fc830f06094e904d"
NATIVE_TIMEFRAME = "chart"


def _params(params: dict | None) -> dict:
    out = dict(DEFAULTS)
    if params:
        unknown = set(params) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"unknown params: {sorted(unknown)}")
        out.update(params)
    return out


def compute_signals(bars: pd.DataFrame, params: dict | None = None) -> pd.DataFrame:
    """Pure causal indicators and entry conditions (no position state)."""
    validate_bars(bars)
    p = _params(params)
    o = bars["open"].to_numpy(dtype=np.float64)
    h = bars["high"].to_numpy(dtype=np.float64)
    l = bars["low"].to_numpy(dtype=np.float64)
    c = bars["close"].to_numpy(dtype=np.float64)

    atr_val = atr(h, l, c, int(p["atr_length"]))
    ema_ctf = ema(c, int(p["ema_length"]))

    # Weekly EMA on complete weekly bars, aligned as Pine's
    # RequestSecurity_NonRP wrapper on historical bars:
    # request.security(...)[1] with default lookahead_off -> last completed
    # weekly bar at the base bar's open, then one base-bar shift.
    weekly = htf_resample(bars, "1W")
    weekly_ema = ema(weekly["close"].to_numpy(dtype=np.float64), int(p["ema_length"]))
    dur = bar_duration(bars.index)
    htf_ema = align_htf(
        bars.index,
        dur,
        weekly.index,
        weekly_ema,
        query="open",
        extra_shift=1,
    )

    highest_high = highest(h, int(p["trail_lookback"]))
    highest_low = highest(l, int(p["trail_lookback"]))

    is_bullish = c > htf_ema
    caution_range = (highest_high - l) > (atr_val * 1.5)
    caution_ctf = c < ema_ctf
    is_caution = is_bullish & (caution_range | caution_ctf)

    open_time = bars.index - dur
    date_ok = np.asarray(
        (open_time >= p["start_time"]) & (open_time <= p["end_time"]), dtype=bool
    )
    entry_condition = is_bullish & date_ok & (~is_caution)

    return pd.DataFrame(
        {
            "atr": atr_val,
            "ema_ctf": ema_ctf,
            "htf_ema": htf_ema,
            "is_bullish": is_bullish,
            "is_caution": is_caution,
            "date_ok": date_ok,
            "entry_condition": entry_condition,
            "highest_low": highest_low,
            "highest_high": highest_high,
            "open": o,
        },
        index=bars.index,
    )


def run(bars: pd.DataFrame, params: dict | None = None) -> pd.DataFrame:
    """Signal frame plus the causal long-only execution state machine."""
    validate_bars(bars)
    p = _params(params)
    sig = compute_signals(bars, p)
    n = len(bars)
    high = bars["high"].to_numpy(dtype=np.float64)
    low = bars["low"].to_numpy(dtype=np.float64)
    close = bars["close"].to_numpy(dtype=np.float64)
    open_ = bars["open"].to_numpy(dtype=np.float64)

    atr_val = sig["atr"].to_numpy(dtype=np.float64)
    htf_ema = sig["htf_ema"].to_numpy(dtype=np.float64)
    is_bullish = sig["is_bullish"].to_numpy(dtype=bool)
    is_caution = sig["is_caution"].to_numpy(dtype=bool)
    date_ok = sig["date_ok"].to_numpy(dtype=bool)
    highest_low = sig["highest_low"].to_numpy(dtype=np.float64)

    position = np.zeros(n, dtype=np.int8)
    stop_arr = np.full(n, np.nan)
    fill_action = np.zeros(n, dtype=np.int8)
    fill_price = np.full(n, np.nan)
    stop_hit = np.zeros(n, dtype=np.int8)
    stop_fill_price = np.full(n, np.nan)

    side = 0
    trail_stop = np.nan
    pending = None  # "enter_long" | "exit"

    for i in range(n):
        # 1) execute orders scheduled at the previous close at this bar's open
        action = 0
        fprice = np.nan
        if pending == "enter_long" and side == 0:
            side = 1
            action = 1
            fprice = float(open_[i])
        elif pending == "exit" and side > 0:
            side = 0
            action = 2
            fprice = float(open_[i])
            trail_stop = np.nan
        pending = None

        # 2) bar-close logic (Pine block order: entry, trail update, exit)
        if is_bullish[i] and side == 0 and date_ok[i] and not is_caution[i]:
            pending = "enter_long"
            trail_stop = np.nan

        if side > 0:
            prev_caution = bool(is_caution[i - 1]) if i > 0 else False
            dist = atr_val[i] * (float(p["trail_mult"]) if prev_caution else 1.0)
            temp = highest_low[i] - dist
            if np.isnan(trail_stop) or temp > trail_stop:
                trail_stop = temp

        if side > 0 and (
            (close[i] < trail_stop) or (close[i] < htf_ema[i])
        ):
            pending = "exit"

        position[i] = side
        stop_arr[i] = trail_stop if side > 0 else np.nan
        fill_action[i] = action
        fill_price[i] = fprice
        # No intrabar stop orders in this strategy.

    out = sig.copy()
    out["position"] = position
    out["stop"] = stop_arr
    out["fill_action"] = fill_action
    out["fill_price"] = fill_price
    out["stop_hit"] = stop_hit
    out["stop_fill_price"] = stop_fill_price
    return out
