"""Causal port of "Stair Reversal Ladder Strategy" (PineIndicators / BullByte
concept).

Pine source:
``strategies/tradingview/stair-reversal-ladder-strategy/``
(sha256 a23f17b5d1f44a543cd10a3406e0dcbce5ff9f58bc32786eeb6b20546708e9b9).

A breakout beyond the prior ``look_bars`` high/low starts a ladder of equal
ATR rungs; the first ``pace_rungs`` rungs set the ladder's pace; a slow rung
marks the ladder TIRING; a close back through the last completed rung while
tiring is a TURN.  Execution: next-open new-ladder (default) entries/exits,
fixed 3 ATR stop.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .common import (
    DEFAULT_TICK,
    PositionState,
    atr,
    bar_duration,
    ema,
    highest,
    lowest,
    ref,
    validate_bars,
)

DEFAULTS = {
    "dir_opt": "Long only",
    "entry_opt": "New ladder",
    "trend_len": 200,
    "exit_opt": "TURN",
    "mode": "Managed",
    "look_bars": 20,
    "atr_len": 14,
    "rung_atr": 0.75,
    "pace_rungs": 2,
    "tire_mult": 2.0,
    "tire_min": 3,
    "fresh_mult": 1.25,
    "idle_bars": 40,
    "max_rungs": 30,
    "day_end": False,
    "risk_pct": 1.0,
    "stop_atr": 3.0,
}

WARM = 200

SLUG = "stair-reversal-ladder-strategy"
SOURCE_SHA256 = "a23f17b5d1f44a543cd10a3406e0dcbce5ff9f58bc32786eeb6b20546708e9b9"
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
    h = bars["high"].to_numpy(dtype=np.float64)
    l = bars["low"].to_numpy(dtype=np.float64)
    c = bars["close"].to_numpy(dtype=np.float64)
    n = len(bars)

    atr_raw = atr(h, l, c, int(p["atr_len"]))
    edge_top = ref(highest(h, int(p["look_bars"])), 1)
    edge_bot = ref(lowest(l, int(p["look_bars"])), 1)
    trend_ma = ema(c, int(p["trend_len"]))
    breakout = np.where(c > edge_top, 1, np.where(c < edge_bot, -1, 0)).astype(np.int8)

    dur = bar_duration(bars.index)
    open_time = bars.index - dur
    is_intraday = dur < pd.Timedelta(days=1)
    day_turn = np.zeros(n, dtype=bool)
    if n > 1:
        day = open_time.normalize()
        day_turn[1:] = np.asarray(day[1:] != day[:-1])

    max_rungs = int(p["max_rungs"])
    pace_rungs = int(p["pace_rungs"])

    ld_dir = 0
    ld_from = np.nan
    ld_step = np.nan
    ld_rungs = 0
    ld_since = 0
    ld_sum = 0.0
    ld_seen = 0
    ld_pace = np.nan
    ld_tired = False
    ld_far = np.nan

    out_dir = np.zeros(n, dtype=np.int8)
    out_from = np.full(n, np.nan)
    out_step = np.full(n, np.nan)
    out_rungs = np.zeros(n, dtype=np.int64)
    out_since = np.zeros(n, dtype=np.int64)
    out_pace = np.full(n, np.nan)
    out_tired = np.zeros(n, dtype=bool)
    out_far = np.full(n, np.nan)
    out_shown_dir = np.zeros(n, dtype=np.int8)
    out_shown_base = np.full(n, np.nan)
    out_shown_next = np.full(n, np.nan)
    out_shown_tired = np.zeros(n, dtype=bool)
    out_turned = np.zeros(n, dtype=np.int8)
    out_started = np.zeros(n, dtype=np.int8)
    out_turn_far = np.full(n, np.nan)

    for i in range(n):
        turned = 0
        started = 0
        turn_far = np.nan
        may_start = True
        shown_dir = 0
        shown_base = np.nan
        shown_next = np.nan
        shown_tired = False
        rung_age = i - ld_since

        if ld_dir != 0:
            ld_far = max(ld_far, h[i]) if ld_dir > 0 else min(ld_far, l[i])
            turn_line = ld_from + ld_dir * max(ld_rungs - 1, 0) * ld_step
            if bool(p["day_end"]) and is_intraday and day_turn[i]:
                ld_dir = 0
            else:
                if (
                    not ld_tired
                    and not np.isnan(ld_pace)
                    and rung_age >= max(float(p["tire_mult"]) * ld_pace, float(p["tire_min"]))
                ):
                    ld_tired = True
                shown_dir = ld_dir
                shown_tired = ld_tired
                shown_base = turn_line
                shown_next = ld_from + ld_dir * (ld_rungs + 1) * ld_step
                reached = int(
                    min(
                        np.floor(ld_dir * (c[i] - ld_from) / ld_step),
                        max_rungs,
                    )
                )
                if ld_dir * (c[i] - turn_line) < 0:
                    if ld_tired:
                        turned = -ld_dir
                        turn_far = ld_far
                        may_start = False
                    ld_dir = 0
                elif reached > ld_rungs:
                    gained = reached - ld_rungs
                    each = rung_age / float(gained)
                    if ld_seen < pace_rungs:
                        part = min(gained, pace_rungs - ld_seen)
                        ld_sum += each * part
                        ld_seen += part
                        if ld_seen == pace_rungs:
                            ld_pace = max(ld_sum / pace_rungs, 1.0)
                    ld_rungs = reached
                    ld_since = i
                    if (
                        ld_tired
                        and not np.isnan(ld_pace)
                        and each <= float(p["fresh_mult"]) * ld_pace
                    ):
                        ld_tired = False
                    shown_tired = ld_tired
                    shown_base = ld_from + ld_dir * max(ld_rungs - 1, 0) * ld_step
                    shown_next = ld_from + ld_dir * (ld_rungs + 1) * ld_step
                    if ld_rungs >= max_rungs:
                        ld_dir = 0
                        may_start = False
                elif rung_age >= int(p["idle_bars"]):
                    ld_dir = 0
            if ld_dir != 0 and breakout[i] == -ld_dir:
                ld_dir = 0

        if (
            ld_dir == 0
            and may_start
            and breakout[i] != 0
            and not np.isnan(atr_raw[i])
        ):
            started = int(breakout[i])
            ld_dir = int(breakout[i])
            ld_from = edge_top[i] if breakout[i] > 0 else edge_bot[i]
            ld_step = max(float(p["rung_atr"]) * atr_raw[i], DEFAULT_TICK)
            ld_far = h[i] if breakout[i] > 0 else l[i]
            ld_tired = False
            ld_rungs = int(
                min(
                    np.floor(ld_dir * (c[i] - ld_from) / ld_step),
                    max_rungs,
                )
            )
            ld_since = i if ld_rungs > 0 else i - 1
            ld_seen = min(ld_rungs, pace_rungs)
            ld_sum = ld_seen / float(ld_rungs) if ld_rungs > 0 else 0.0
            ld_pace = 1.0 if ld_seen == pace_rungs else np.nan
            shown_dir = ld_dir
            shown_tired = False
            shown_base = ld_from + ld_dir * max(ld_rungs - 1, 0) * ld_step
            shown_next = ld_from + ld_dir * (ld_rungs + 1) * ld_step
            if ld_rungs >= max_rungs:
                ld_dir = 0

        out_dir[i] = ld_dir
        out_from[i] = ld_from
        out_step[i] = ld_step
        out_rungs[i] = ld_rungs
        out_since[i] = ld_since
        out_pace[i] = ld_pace
        out_tired[i] = ld_tired
        out_far[i] = ld_far
        out_shown_dir[i] = shown_dir
        out_shown_base[i] = shown_base
        out_shown_next[i] = shown_next
        out_shown_tired[i] = shown_tired
        out_turned[i] = turned
        out_started[i] = started
        out_turn_far[i] = turn_far

    trade_turn = p["entry_opt"] == "TURN reversal"
    warm = np.arange(n) >= WARM
    if trade_turn:
        up_sig = warm & (out_turned == 1) & (c > trend_ma)
        dn_sig = warm & (out_turned == -1) & (c < trend_ma)
    else:
        up_sig = warm & (out_started == 1)
        dn_sig = warm & (out_started == -1)

    return pd.DataFrame(
        {
            "atr": atr_raw,
            "edge_top": edge_top,
            "edge_bot": edge_bot,
            "trend_ma": trend_ma,
            "breakout": breakout,
            "ld_dir": out_dir,
            "ld_from": out_from,
            "ld_step": out_step,
            "ld_rungs": out_rungs,
            "ld_since": out_since,
            "ld_pace": out_pace,
            "ld_tired": out_tired,
            "ld_far": out_far,
            "shown_dir": out_shown_dir,
            "shown_base": out_shown_base,
            "shown_next": out_shown_next,
            "shown_tired": out_shown_tired,
            "turned": out_turned,
            "started": out_started,
            "turn_far": out_turn_far,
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
    turned = sig["turned"].to_numpy(dtype=np.int8)
    started = sig["started"].to_numpy(dtype=np.int8)
    turn_far = sig["turn_far"].to_numpy(dtype=np.float64)
    up_sig = sig["up_signal"].to_numpy(dtype=bool)
    dn_sig = sig["dn_signal"].to_numpy(dtype=bool)

    trade_turn = p["entry_opt"] == "TURN reversal"
    opp_exit = (not trade_turn) and p["exit_opt"] == "TURN or opposite ladder"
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
        leave_turn = in_pos and turned[i] == -pos.side
        leave_ladder = in_pos and opp_exit and started[i] == -pos.side
        free_now = (not in_pos) or leave_turn or leave_ladder
        go_long = bool(up_sig[i]) and allow_l and free_now
        go_short = bool(dn_sig[i]) and allow_s and free_now

        if (leave_turn or leave_ladder) and not go_long and not go_short:
            pending = ("exit",)
        if go_long or go_short:
            d = 1 if go_long else -1
            if trade_turn:
                r = min(
                    max(
                        d * (c[i] - turn_far[i]) + 0.25 * atr_val[i],
                        0.5 * atr_val[i],
                    ),
                    4.0 * atr_val[i],
                )
            else:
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
