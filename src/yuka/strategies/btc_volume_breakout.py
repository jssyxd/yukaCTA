"""Causal port of "BTC 4h Volume Breakout Momentum [ATR Trail]" (Algonney).

Pine source:
``strategies/tradingview/btc-4h-volume-breakout-momentum-atr-trail/``
(sha256 0728d082d985daa9e8268060ef7a7446fc021ccbe40bdaa7645da7a30d345877).

The strategy is native to 4h bars (ATR(24), volume SMA(24), breakout candle)
with a daily EMA(200) short filter.  ``compute_signals``/``run`` always work
on complete 4h bars resampled from the supplied bars; ``run_on_1h`` aligns the
4h state/signals onto a 1h close index with 4h values visible only at/after the
4h close.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .common import (
    PositionState,
    align_htf,
    atr,
    ema,
    htf_resample,
    sma,
    validate_bars,
)

DEFAULTS = {
    "start_time": pd.Timestamp("2021-12-06", tz="UTC"),
    "atr_len": 24,
    "big_mult": 1.5,
    "vol_len": 24,
    "vol_mult": 2.0,
    "stop_mult": 2.0,
    "trail_mult": 3.0,
    "ema_len_d": 200,
    "use_long": True,
    "use_short": True,
    "risk_pct": 2.5,
    "max_lev": 5.0,
}

SLUG = "btc-4h-volume-breakout-momentum-atr-trail"
SOURCE_SHA256 = "0728d082d985daa9e8268060ef7a7446fc021ccbe40bdaa7645da7a30d345877"
NATIVE_TIMEFRAME = "4h"


def _params(params: dict | None) -> dict:
    out = dict(DEFAULTS)
    if params:
        unknown = set(params) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"unknown params: {sorted(unknown)}")
        out.update(params)
    return out


def _to_4h(bars: pd.DataFrame) -> pd.DataFrame:
    return htf_resample(bars, "4h")


def compute_signals(bars: pd.DataFrame, params: dict | None = None) -> pd.DataFrame:
    """Pure causal 4h indicators/signals, indexed by 4h close times."""
    validate_bars(bars)
    p = _params(params)
    bars_4h = _to_4h(bars)
    if len(bars_4h) == 0:
        cols = [
            "open", "high", "low", "close", "volume", "atr", "vol_ma", "body",
            "body_x", "vol_x", "signal", "daily_bear", "in_window",
            "long_signal", "short_signal",
        ]
        return pd.DataFrame(columns=cols, index=bars_4h.index)

    o = bars_4h["open"].to_numpy(dtype=np.float64)
    h = bars_4h["high"].to_numpy(dtype=np.float64)
    l = bars_4h["low"].to_numpy(dtype=np.float64)
    c = bars_4h["close"].to_numpy(dtype=np.float64)
    v = bars_4h["volume"].to_numpy(dtype=np.float64)

    atr_val = atr(h, l, c, int(p["atr_len"]))
    body = c - o
    vol_ma = sma(v, int(p["vol_len"]))
    with np.errstate(divide="ignore", invalid="ignore"):
        body_x = np.abs(body) / atr_val
        vol_x = v / vol_ma
    signal = (body_x >= float(p["big_mult"])) & (vol_x >= float(p["vol_mult"]))

    # Daily EMA(200) condition, then Pine's
    # request.security(D, (close < ema(close, 200))[1], lookahead_on):
    # every 4h bar of day D sees the last completed daily bar's condition
    # (day D-1), i.e. the last daily close <= the 4h bar's open.
    daily = htf_resample(bars, "1D")
    daily_cond = (
        daily["close"].to_numpy(dtype=np.float64)
        < ema(daily["close"].to_numpy(dtype=np.float64), int(p["ema_len_d"]))
    )
    daily_bear = align_htf(
        bars_4h.index,
        pd.Timedelta(hours=4),
        daily.index,
        daily_cond.astype(np.float64),
        query="open",
    )
    daily_bear = daily_bear == 1.0

    open_time = bars_4h.index - pd.Timedelta(hours=4)
    in_window = np.asarray(open_time >= p["start_time"], dtype=bool)

    long_signal = in_window & bool(p["use_long"]) & signal & (body > 0)
    short_signal = (
        in_window
        & bool(p["use_short"])
        & signal
        & (body < 0)
        & daily_bear
    )

    return pd.DataFrame(
        {
            "open": o,
            "high": h,
            "low": l,
            "close": c,
            "volume": v,
            "atr": atr_val,
            "vol_ma": vol_ma,
            "body": body,
            "body_x": body_x,
            "vol_x": vol_x,
            "signal": signal,
            "daily_bear": daily_bear,
            "in_window": in_window,
            "long_signal": long_signal,
            "short_signal": short_signal,
        },
        index=bars_4h.index,
    )


def run(bars: pd.DataFrame, params: dict | None = None) -> pd.DataFrame:
    """Run the execution state machine on complete 4h bars."""
    validate_bars(bars)
    p = _params(params)
    sig = compute_signals(bars, p)
    n = len(sig)
    if n == 0:
        out = sig.copy()
        for col, dtype, fill in (
            ("position", np.int8, 0),
            ("stop", np.float64, np.nan),
            ("fill_action", np.int8, 0),
            ("fill_price", np.float64, np.nan),
            ("stop_hit", np.int8, 0),
            ("stop_fill_price", np.float64, np.nan),
        ):
            out[col] = np.full(0, fill, dtype=dtype)
        return out

    o = sig["open"].to_numpy(dtype=np.float64)
    h = sig["high"].to_numpy(dtype=np.float64)
    l = sig["low"].to_numpy(dtype=np.float64)
    c = sig["close"].to_numpy(dtype=np.float64)
    atr_val = sig["atr"].to_numpy(dtype=np.float64)
    long_sig = sig["long_signal"].to_numpy(dtype=bool)
    short_sig = sig["short_signal"].to_numpy(dtype=bool)

    position = np.zeros(n, dtype=np.int8)
    stop_arr = np.full(n, np.nan)
    fill_action = np.zeros(n, dtype=np.int8)
    fill_price = np.full(n, np.nan)
    stop_hit = np.zeros(n, dtype=np.int8)
    stop_fill_price = np.full(n, np.nan)

    pos = PositionState()
    pending_side = 0
    pending_stop = np.nan

    for i in range(n):
        action = 0
        fprice = np.nan

        # Entry / reversal fill at this bar's open.
        if pending_side != 0 and pos.side == 0:
            pos.open(pending_side, o[i], pending_stop)
            action = pending_side
            fprice = float(o[i])
        pending_side = 0
        pending_stop = np.nan

        # Intrabar stop (gap-aware) using the stop active into this bar.
        stopped, sfp = pos.check_stop(o[i], h[i], l[i])
        if stopped != 0:
            pos.close()
            stop_hit[i] = stopped
            stop_fill_price[i] = sfp

        # Bar-close trailing-stop update.
        if pos.side > 0:
            best = h[i] if np.isnan(pos.best_price) else max(pos.best_price, h[i])
            pos.best_price = best
            pos.stop = max(pos.init_stop, best - float(p["trail_mult"]) * atr_val[i])
        elif pos.side < 0:
            best = l[i] if np.isnan(pos.best_price) else min(pos.best_price, l[i])
            pos.best_price = best
            pos.stop = min(pos.init_stop, best + float(p["trail_mult"]) * atr_val[i])

        # Signals are ignored while a position is open.
        if pos.side == 0:
            if long_sig[i]:
                pending_side = 1
                pending_stop = c[i] - float(p["stop_mult"]) * atr_val[i]
            elif short_sig[i]:
                pending_side = -1
                pending_stop = c[i] + float(p["stop_mult"]) * atr_val[i]

        position[i] = pos.side
        stop_arr[i] = pos.stop if pos.side != 0 else np.nan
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


def _align_frame_to_1h(bars_1h: pd.DataFrame, frame: pd.DataFrame) -> pd.DataFrame:
    """Align a 4h-indexed result frame onto the 1h close index.

    Events (signals/fills/stops) appear only on the 1h row whose close equals
    the 4h close.  Continuous state/indicator columns are forward-filled from
    completed 4h closes (never before the 4h close).
    """
    base = bars_1h.index
    dur = pd.Timedelta(hours=4)
    out = pd.DataFrame(index=base)
    event_cols = {
        "signal",
        "long_signal",
        "short_signal",
        "fill_action",
        "fill_price",
        "stop_hit",
        "stop_fill_price",
    }
    exact_pos = {
        ts: i for i, ts in enumerate(frame.index)
    }
    for col in frame.columns:
        vals = frame[col].to_numpy()
        if col in event_cols:
            if vals.dtype == bool:
                aligned = np.zeros(len(base), dtype=bool)
            else:
                aligned = np.zeros(len(base), dtype=vals.dtype)
            for j, ts in enumerate(base):
                idx = exact_pos.get(ts)
                if idx is not None:
                    aligned[j] = vals[idx]
            out[col] = aligned
        else:
            aligned = align_htf(base, dur, frame.index, vals, query="close")
            if vals.dtype == bool:
                out[col] = aligned == 1.0
            else:
                out[col] = aligned
    return out


def run_on_1h(bars_1h: pd.DataFrame, params: dict | None = None) -> pd.DataFrame:
    """Run the 4h strategy and expose its output on a 1h close index."""
    validate_bars(bars_1h)
    res_4h = run(bars_1h, params)
    return _align_frame_to_1h(bars_1h, res_4h)
