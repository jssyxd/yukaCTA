"""Causal port of "BTC Mean Reversion - RSI + Bollinger" (connorgeary150).

Pine source:
``strategies/tradingview/btc-mean-reversion-rsi-bollinger/``
(sha256 d9c8052789ed0dbbe6eda6e4e1b60c943eee31610e7d4eac9ac08b08f491db66).

RSI(14) + Bollinger(20, 2.0) entries/exits.  All orders are market orders
submitted at bar close and filled at the next bar open.  ``session.ismarket``
is always true for the 24/7 Bybit perpetual stream, so the optional session
filter is a no-op here.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .common import (
    crossover,
    crossunder,
    rsi,
    sma,
    stdev_pop,
    validate_bars,
)

DEFAULTS = {
    "rsi_len": 14,
    "bb_len": 20,
    "bb_mult": 2.0,
    "use_shorts": True,
    "time_filter": True,
}

SLUG = "btc-mean-reversion-rsi-bollinger"
SOURCE_SHA256 = "d9c8052789ed0dbbe6eda6e4e1b60c943eee31610e7d4eac9ac08b08f491db66"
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
    validate_bars(bars)
    p = _params(params)
    c = bars["close"].to_numpy(dtype=np.float64)

    rsi_val = rsi(c, int(p["rsi_len"]))
    basis = sma(c, int(p["bb_len"]))
    dev = stdev_pop(c, int(p["bb_len"])) * float(p["bb_mult"])
    upper = basis + dev
    lower = basis - dev

    in_session = np.ones(len(bars), dtype=bool)
    long_cond = in_session & (rsi_val < 30.0) & (c < lower)
    short_cond = (
        in_session
        & bool(p["use_shorts"])
        & (rsi_val > 70.0)
        & (c > upper)
    )
    exit_long_cond = (rsi_val > 50.0) | crossover(c, basis)
    exit_short_cond = (rsi_val < 50.0) | crossunder(c, basis)

    return pd.DataFrame(
        {
            "rsi": rsi_val,
            "basis": basis,
            "upper": upper,
            "lower": lower,
            "in_session": in_session,
            "long_condition": long_cond,
            "short_condition": short_cond,
            "exit_long_condition": exit_long_cond,
            "exit_short_condition": exit_short_cond,
        },
        index=bars.index,
    )


def run(bars: pd.DataFrame, params: dict | None = None) -> pd.DataFrame:
    validate_bars(bars)
    p = _params(params)
    sig = compute_signals(bars, p)
    n = len(bars)
    o = bars["open"].to_numpy(dtype=np.float64)

    long_cond = sig["long_condition"].to_numpy(dtype=bool)
    short_cond = sig["short_condition"].to_numpy(dtype=bool)
    exit_long_cond = sig["exit_long_condition"].to_numpy(dtype=bool)
    exit_short_cond = sig["exit_short_condition"].to_numpy(dtype=bool)

    position = np.zeros(n, dtype=np.int8)
    stop_arr = np.full(n, np.nan)
    fill_action = np.zeros(n, dtype=np.int8)
    fill_price = np.full(n, np.nan)
    stop_hit = np.zeros(n, dtype=np.int8)
    stop_fill_price = np.full(n, np.nan)

    side = 0
    pending = None  # "long" | "short" | "exit"

    for i in range(n):
        action = 0
        fprice = np.nan
        if pending in ("long", "short"):
            target = 1 if pending == "long" else -1
            if side == 0:
                action = target
            elif side != target:
                action = target  # reversal: close old + open new at the open
            side = target
            fprice = float(o[i])
        elif pending == "exit" and side != 0:
            action = 2 if side > 0 else -2
            side = 0
            fprice = float(o[i])
        pending = None

        # Pine block order: entries first, then exits, evaluated on the
        # position carried into the close (orders fill next open).
        if side <= 0 and long_cond[i]:
            pending = "long"
        elif side >= 0 and short_cond[i]:
            pending = "short"
        elif side > 0 and exit_long_cond[i]:
            pending = "exit"
        elif side < 0 and exit_short_cond[i]:
            pending = "exit"

        position[i] = side
        fill_action[i] = action
        fill_price[i] = fprice

    out = sig.copy()
    out["position"] = position
    out["stop"] = stop_arr
    out["fill_action"] = fill_action
    out["fill_price"] = fill_price
    out["stop_hit"] = stop_hit
    out["stop_fill_price"] = stop_fill_price
    return out
