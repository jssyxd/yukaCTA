"""Causal port of "Smart Trend Candles Strategy" (PineIndicators /
tradewsamet concept).

Pine source:
``strategies/tradingview/smart-trend-candles-strategy/``
(sha256 aef2739e4c0e9c82801d06b339c8b736826b00693ee40bc980a1316999a3d396).

Trend engine works in mirrored "trend space": a trend persists until a close
moves a volatility-scaled flip distance away from the trend extreme, with the
distance following the largest pullback kept in memory (bounded by the
Sensitivity preset).  Execution: next-open flip entries/exits, fixed stop at
the flip bar's invalidation line.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .common import PositionState, atr, ema, validate_bars

DEFAULTS = {
    "dir_opt": "Long only",
    "mode": "Managed",
    "sens_opt": "Balanced",
    "mem_mult": 1.2,
    "mem_decay": 0.85,
    "risk_pct": 1.0,
    "min_stop": 0.5,
    "use_trend": False,
    "trend_len": 200,
}

SENSITIVITY = {
    "Fast": (2.62, 3.12),
    "Balanced": (3.391, 3.891),
    "Smooth": (3.986, 4.486),
    "Swing": (5.04, 5.54),
}
NEW_MEM = 1.2
WARM = 210

SLUG = "smart-trend-candles-strategy"
SOURCE_SHA256 = "aef2739e4c0e9c82801d06b339c8b736826b00693ee40bc980a1316999a3d396"
NATIVE_TIMEFRAME = "chart"


def _params(params: dict | None) -> dict:
    out = dict(DEFAULTS)
    if params:
        unknown = set(params) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"unknown params: {sorted(unknown)}")
        out.update(params)
    if out["sens_opt"] not in SENSITIVITY:
        raise ValueError(f"sens_opt must be one of {sorted(SENSITIVITY)}")
    return out


def compute_signals(bars: pd.DataFrame, params: dict | None = None) -> pd.DataFrame:
    validate_bars(bars)
    p = _params(params)
    h = bars["high"].to_numpy(dtype=np.float64)
    l = bars["low"].to_numpy(dtype=np.float64)
    c = bars["close"].to_numpy(dtype=np.float64)
    n = len(bars)

    atr_raw = atr(h, l, c, 14)
    trend_ma = ema(c, int(p["trend_len"]))
    d_lo, d_hi = SENSITIVITY[p["sens_opt"]]
    mem_mult = float(p["mem_mult"])
    mem_decay = float(p["mem_decay"])

    def f_dist(mem: float) -> float:
        return min(max(mem_mult * mem, d_lo), d_hi)

    t_dir = 0
    t_top = np.nan
    t_dip = np.nan
    t_back = np.nan
    t_mem = 0.0
    t_since = np.nan

    out_t_dir = np.zeros(n, dtype=np.int8)
    out_top = np.full(n, np.nan)
    out_dip = np.full(n, np.nan)
    out_back = np.full(n, np.nan)
    out_mem = np.full(n, np.nan)
    out_since = np.full(n, np.nan)
    out_flip = np.zeros(n, dtype=np.int8)
    out_line = np.full(n, np.nan)
    out_topline = np.full(n, np.nan)

    for i in range(n):
        flip_now = 0
        line_lvl = np.nan
        top_lvl = np.nan
        a = atr_raw[i]
        if i >= WARM and not np.isnan(a) and a > 0.0:
            if t_dir == 0:
                t_dir = 1 if c[i] >= c[i - 1] else -1
                t_top = t_dir * (h[i] if t_dir == 1 else l[i])
                t_dip = t_dir * (l[i] if t_dir == 1 else h[i])
                t_back = t_dir * c[i]
                t_mem = 0.0
                t_since = float(i)
            else:
                up = h[i] if t_dir == 1 else -l[i]
                dn = l[i] if t_dir == 1 else -h[i]
                cl = t_dir * c[i]
                if up > t_top:
                    pb = (t_top - t_dip) / a
                    t_mem = max(t_mem * mem_decay, pb) if pb > 0 else t_mem * mem_decay
                    t_top = up
                    t_dip = dn
                    t_back = cl
                elif dn < t_dip:
                    t_dip = dn
                    t_back = cl
                elif up > t_back:
                    t_back = up

                depth = (t_top - cl) / a
                if depth >= f_dist(t_mem):
                    far_end = min(t_dip, dn)
                    next_dip = max(t_back, cl) if t_dip < dn else cl
                    t_mem = NEW_MEM * depth
                    t_dir = -t_dir
                    t_top = -far_end
                    t_dip = -next_dip
                    t_back = -cl
                    t_since = float(i)
                    flip_now = t_dir
            line_lvl = t_dir * (t_top - f_dist(t_mem) * a)
            top_lvl = t_dir * t_top

        out_t_dir[i] = t_dir
        out_top[i] = t_top
        out_dip[i] = t_dip
        out_back[i] = t_back
        out_mem[i] = t_mem
        out_since[i] = t_since
        out_flip[i] = flip_now
        out_line[i] = line_lvl
        out_topline[i] = top_lvl

    use_trend = bool(p["use_trend"])
    up_sig = (out_flip == 1) & ((~use_trend) | (c > trend_ma))
    dn_sig = (out_flip == -1) & ((~use_trend) | (c < trend_ma))

    return pd.DataFrame(
        {
            "atr": atr_raw,
            "trend_ma": trend_ma,
            "t_dir": out_t_dir,
            "t_top": out_top,
            "t_dip": out_dip,
            "t_back": out_back,
            "t_mem": out_mem,
            "t_since": out_since,
            "flip_now": out_flip,
            "line_lvl": out_line,
            "top_lvl": out_topline,
            "up_signal": up_sig,
            "dn_signal": dn_sig,
        },
        index=bars.index,
    )


def run(bars: pd.DataFrame, params: dict | None = None) -> pd.DataFrame:
    validate_bars(bars)
    p = _params(params)
    sig = compute_signals(bars, p)
    n = len(bars)
    o = bars["open"].to_numpy(dtype=np.float64)
    h = bars["high"].to_numpy(dtype=np.float64)
    l = bars["low"].to_numpy(dtype=np.float64)
    c = bars["close"].to_numpy(dtype=np.float64)
    atr_val = sig["atr"].to_numpy(dtype=np.float64)
    flip_now = sig["flip_now"].to_numpy(dtype=np.int8)
    line_lvl = sig["line_lvl"].to_numpy(dtype=np.float64)
    up_sig = sig["up_signal"].to_numpy(dtype=bool)
    dn_sig = sig["dn_signal"].to_numpy(dtype=bool)

    raw = p["mode"] == "Raw signals"
    allow_l = p["dir_opt"] != "Short only"
    allow_s = p["dir_opt"] != "Long only"

    position = np.zeros(n, dtype=np.int8)
    stop_arr = np.full(n, np.nan)
    fill_action = np.zeros(n, dtype=np.int8)
    fill_price = np.full(n, np.nan)
    stop_hit = np.zeros(n, dtype=np.int8)
    stop_fill_price = np.full(n, np.nan)

    pos = PositionState()
    pending = None

    for i in range(n):
        action = 0
        fprice = np.nan
        if pending is not None:
            if pending[0] == "enter":
                _, d, stp = pending
                if pos.side != d:
                    action = d
                    fprice = float(o[i])
                pos.open(d, o[i], stp if not raw else np.nan)
            else:
                if pos.side != 0:
                    action = 2 if pos.side > 0 else -2
                    fprice = float(o[i])
                    pos.close()
        pending = None

        stopped, sfp = pos.check_stop(o[i], h[i], l[i])
        if stopped != 0:
            pos.close()
            stop_hit[i] = stopped
            stop_fill_price[i] = sfp

        in_pos = pos.side != 0
        leave_flip = in_pos and flip_now[i] == -pos.side
        free_now = (not in_pos) or leave_flip
        go_long = bool(up_sig[i]) and allow_l and free_now
        go_short = bool(dn_sig[i]) and allow_s and free_now

        if leave_flip and not go_long and not go_short:
            pending = ("exit",)
        if go_long or go_short:
            d = 1 if go_long else -1
            r = max(d * (c[i] - line_lvl[i]), float(p["min_stop"]) * atr_val[i])
            stp = c[i] - d * r if not raw else np.nan
            pending = ("enter", d, stp)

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
