"""Causal port of "Market Regime Transition Map Strategy" (PineIndicators /
BOSWaves concept).

Pine source:
``strategies/tradingview/market-regime-transition-map-strategy/``
(sha256 f5baf4f5da504d14875d0a1f1ef6a9c03c07d5119be77e17f8e8d16afc17dee1).

Six-regime classification (volatility rank, path-efficiency rank, EMA-gap
rank), expansion-start signals and the strategy's regime-exit/stop state
machine.  Defaults match the Pine defaults (Long only, Managed, Own regimes
end, 3 ATR stop).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .common import (
    PositionState,
    atr,
    change,
    ema,
    percentrank,
    pine_sum,
    validate_bars,
)

DEFAULTS = {
    "dir_opt": "Long only",
    "mode": "Managed",
    "fast_len": 12,
    "slow_len": 34,
    "eff_len": 14,
    "atr_len": 14,
    "hist_len": 200,
    "x_eff": 62.0,
    "x_gap": 60.0,
    "x_vol": 45.0,
    "c_vol": 28.0,
    "c_eff": 45.0,
    "b_vol": 72.0,
    "b_eff": 42.0,
    "flat_gap": 0.10,
    "risk_pct": 1.0,
    "stop_atr": 3.0,
    "exit_mode": "Own regimes end",
    "trail_atr": 4.0,
}

SLUG = "market-regime-transition-map-strategy"
SOURCE_SHA256 = "f5baf4f5da504d14875d0a1f1ef6a9c03c07d5119be77e17f8e8d16afc17dee1"
NATIVE_TIMEFRAME = "chart"


def _params(params: dict | None) -> dict:
    out = dict(DEFAULTS)
    if params:
        unknown = set(params) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"unknown params: {sorted(unknown)}")
        out.update(params)
    if int(out["fast_len"]) >= int(out["slow_len"]):
        raise ValueError("fast_len must be shorter than slow_len")
    return out


def compute_signals(bars: pd.DataFrame, params: dict | None = None) -> pd.DataFrame:
    validate_bars(bars)
    p = _params(params)
    h = bars["high"].to_numpy(dtype=np.float64)
    l = bars["low"].to_numpy(dtype=np.float64)
    c = bars["close"].to_numpy(dtype=np.float64)

    atr_raw = atr(h, l, c, int(p["atr_len"]))
    ema_fast = ema(c, int(p["fast_len"]))
    ema_slow = ema(c, int(p["slow_len"]))
    with np.errstate(divide="ignore", invalid="ignore"):
        gap_atr = (ema_fast - ema_slow) / atr_raw
        walked = pine_sum(np.abs(change(c, 1)), int(p["eff_len"]))
        net = change(c, int(p["eff_len"]))
        eff_ratio = np.where(walked == 0.0, 0.0, np.abs(net) / walked)
        rk_vol = percentrank(atr_raw / c, int(p["hist_len"]))
        rk_eff = percentrank(eff_ratio, int(p["hist_len"]))
        rk_gap = percentrank(np.abs(gap_atr), int(p["hist_len"]))

    strong = (
        (rk_eff >= float(p["x_eff"]))
        & (rk_gap >= float(p["x_gap"]))
        & (rk_vol >= float(p["x_vol"]))
    )
    trendy = np.where(strong, 3.0, 2.0)
    reg = np.where(gap_atr > 0.0, trendy, -trendy)
    flat = np.abs(gap_atr) <= float(p["flat_gap"])
    reg = np.where(flat, np.where(rk_vol < 50.0, 0.0, 1.0), reg)
    reg = np.where(
        (rk_vol >= float(p["b_vol"])) & (rk_eff <= float(p["b_eff"])), 1.0, reg
    )
    reg = np.where(
        (rk_vol <= float(p["c_vol"])) & (rk_eff <= float(p["c_eff"])), 0.0, reg
    )
    na_mask = (
        np.isnan(rk_vol) | np.isnan(rk_eff) | np.isnan(rk_gap) | np.isnan(gap_atr)
    )
    reg = np.where(na_mask, np.nan, reg)

    reg_was = np.full(len(reg), np.nan)
    if len(reg) > 1:
        reg_was[1:] = reg[:-1]
    known = (~np.isnan(reg)) & (~np.isnan(reg_was))
    up_sig = known & (reg == 3.0) & (reg_was != 3.0)
    dn_sig = known & (reg == -3.0) & (reg_was != -3.0)

    reg_age = np.zeros(len(reg), dtype=np.int64)
    age = 0
    for i in range(len(reg)):
        if known[i] and reg[i] == reg_was[i]:
            age += 1
        else:
            age = 1
        reg_age[i] = age

    return pd.DataFrame(
        {
            "atr": atr_raw,
            "ema_fast": ema_fast,
            "ema_slow": ema_slow,
            "gap_atr": gap_atr,
            "walked": walked,
            "eff_ratio": eff_ratio,
            "rk_vol": rk_vol,
            "rk_eff": rk_eff,
            "rk_gap": rk_gap,
            "regime": reg,
            "regime_prev": reg_was,
            "regime_age": reg_age,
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
    reg = sig["regime"].to_numpy(dtype=np.float64)
    up_sig = sig["up_signal"].to_numpy(dtype=bool)
    dn_sig = sig["dn_signal"].to_numpy(dtype=bool)

    raw = p["mode"] == "Raw signals"
    allow_l = p["dir_opt"] != "Short only"
    allow_s = p["dir_opt"] != "Long only"
    use_trail = p["exit_mode"] == "ATR trail"

    position = np.zeros(n, dtype=np.int8)
    stop_arr = np.full(n, np.nan)
    fill_action = np.zeros(n, dtype=np.int8)
    fill_price = np.full(n, np.nan)
    stop_hit = np.zeros(n, dtype=np.int8)
    stop_fill_price = np.full(n, np.nan)

    pos = PositionState()
    pending = None  # ("enter", side, stop) | ("exit",)

    for i in range(n):
        action = 0
        fprice = np.nan
        if pending is not None:
            kind = pending[0]
            if kind == "enter":
                _, d, stp = pending
                if pos.side != d:
                    action = d
                    fprice = float(o[i])
                pos.open(d, o[i], stp if not raw else np.nan)
            elif kind == "exit":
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
        if in_pos and not raw and use_trail:
            if pos.side > 0:
                pos.stop = max(pos.stop, c[i] - float(p["trail_atr"]) * atr_val[i])
            else:
                pos.stop = min(pos.stop, c[i] + float(p["trail_atr"]) * atr_val[i])

        go_long = bool(up_sig[i]) and allow_l and not (in_pos and pos.side > 0)
        go_short = bool(dn_sig[i]) and allow_s and not (in_pos and pos.side < 0)
        facing = 0.0 if np.isnan(reg[i]) else reg[i] * pos.side
        own_over = facing < 2.0
        other_side = facing <= -2.0
        if p["exit_mode"] == "Own regimes end":
            leave = in_pos and own_over
        elif p["exit_mode"] == "Opposite regime":
            leave = in_pos and other_side
        else:
            leave = in_pos and facing == -3.0

        if leave and not go_long and not go_short:
            pending = ("exit",)

        if go_long or go_short:
            d = 1 if go_long else -1
            r = float(p["stop_atr"]) * atr_val[i]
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
