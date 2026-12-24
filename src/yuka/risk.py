"""Causal risk overlays for the yukaCTA rolling harness.

Every transform here is causal: the value applied at bar ``t`` depends only on
bars ``0..t`` (and therefore can be used as the target/confidence formed at
that bar's close, filled at the next open).  Nothing in this module peeks at a
future bar, and the drawdown / daily-loss guards act on a *shadow* equity path
so that de-risking does not prevent the shadow strategy from recovering.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

__all__ = [
    "cap_exposure",
    "realised_volatility",
    "volatility_target_positions",
    "causal_drawdown_breaker",
    "daily_loss_guard",
    "apply_risk_mask",
]


def _as_series(values: Any, index: pd.Index | None = None, name: str = "value") -> pd.Series:
    if isinstance(values, pd.Series):
        s = pd.to_numeric(values, errors="coerce").astype("float64")
        if index is not None:
            s = s.reindex(index)
        return s.rename(name)
    s = pd.to_numeric(pd.Series(values), errors="coerce").astype("float64")
    if index is not None:
        if len(s) != len(index):
            raise ValueError(f"length {len(s)} != index length {len(index)}")
        s.index = index
    return s.rename(name)


def _side_conf(signal: Any, index: pd.Index) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(signal, pd.Series):
        side_s = signal
        conf_s = pd.Series(1.0, index=side_s.index)
    elif isinstance(signal, pd.DataFrame):
        if "side" not in signal.columns:
            raise ValueError("signal must contain a 'side' column")
        side_s = signal["side"]
        conf_s = (
            signal["conf"]
            if "conf" in signal.columns
            else pd.Series(1.0, index=signal.index)
        )
    else:
        raise TypeError("signal must be a DataFrame or Series")
    side = pd.to_numeric(side_s.reindex(index), errors="coerce").fillna(0.0).to_numpy(dtype="float64")
    conf = pd.to_numeric(conf_s.reindex(index), errors="coerce").fillna(0.0).to_numpy(dtype="float64")
    side = np.where(side > 0, 1.0, np.where(side < 0, -1.0, 0.0))
    conf = np.clip(conf, 0.0, 1.0)
    conf = np.where(side == 0.0, 0.0, conf)
    return side, conf


def cap_exposure(positions: Any, max_leverage: float = 1.0) -> pd.Series:
    """Clip target positions to ``+/- max_leverage`` and drop non-finite rows."""
    if not math.isfinite(float(max_leverage)) or float(max_leverage) <= 0.0:
        raise ValueError("max_leverage must be a positive finite number")
    s = _as_series(positions, name="position")
    out = s.clip(-abs(float(max_leverage)), abs(float(max_leverage)))
    return out.where(np.isfinite(out), 0.0).rename(s.name or "position")


def realised_volatility(
    bars: pd.DataFrame,
    *,
    vol_window: int = 720,
    periods_per_year: int = 8760,
) -> pd.Series:
    """Annualised rolling volatility of bar-close log returns (causal)."""
    close = pd.to_numeric(bars["close"], errors="coerce").astype("float64")
    logret = np.log(close).diff()
    minp = max(4, int(vol_window) // 4)
    rv = logret.rolling(int(vol_window), min_periods=minp).std(ddof=1)
    return rv * math.sqrt(float(periods_per_year))


def volatility_target_positions(
    bars: pd.DataFrame,
    signal: Any,
    *,
    target_vol: float = 0.10,
    vol_window: int = 720,
    max_leverage: float = 1.0,
    periods_per_year: int = 8760,
    vol_floor: float = 0.0,
) -> pd.Series:
    """Vol-target position formed at each close, capped to ``max_leverage``.

    This mirrors :func:`yuka.backtest.compute_target_positions` for
    ``sizing="vol_target"`` so the risk helper and the Nautilus adapter agree.
    """
    if not math.isfinite(float(target_vol)) or float(target_vol) <= 0.0:
        raise ValueError("target_vol must be positive")
    side, conf = _side_conf(signal, bars.index)
    rv = realised_volatility(
        bars, vol_window=vol_window, periods_per_year=periods_per_year
    ).to_numpy(dtype="float64")
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = np.where(
            np.isfinite(rv) & (rv > 0.0),
            float(target_vol) / np.where(rv > 0.0, rv, 1.0),
            0.0,
        )
    if vol_floor > 0.0:
        scale = np.where(np.isfinite(rv) & (rv >= float(vol_floor)), scale, 0.0)
    raw = side * conf * scale
    cap = abs(float(max_leverage))
    raw = np.clip(raw, -cap, cap)
    raw[~np.isfinite(raw)] = 0.0
    return pd.Series(raw, index=bars.index, name="target_position")


def causal_drawdown_breaker(
    returns: Any,
    *,
    max_drawdown: float = 0.20,
    recover_at: float = 0.05,
    cooldown_bars: int = 0,
) -> pd.Series:
    """Return a 1.0/0.0 risk-on mask from a shadow equity curve.

    The mask at index ``t`` is computed from the shadow equity through bar
    ``t`` (known at that bar's close) and is meant to scale the signal that
    fills at bar ``t+1``'s open.  After a breach the shadow strategy keeps
    accruing its raw returns; trading resumes once the shadow drawdown has
    recovered to ``recover_at`` and any cooldown has expired.
    """
    if not (0.0 < float(max_drawdown) <= 1.0):
        raise ValueError("max_drawdown must be in (0, 1]")
    if not (0.0 <= float(recover_at) < float(max_drawdown)):
        raise ValueError("recover_at must be in [0, max_drawdown)")
    if int(cooldown_bars) < 0:
        raise ValueError("cooldown_bars must be >= 0")
    r = _as_series(returns, name="returns").fillna(0.0).to_numpy(dtype="float64")
    n = len(r)
    mask = np.ones(n, dtype="float64")
    equity = 1.0
    peak = 1.0
    halted = False
    cooldown = 0
    for i in range(n):
        equity *= 1.0 + float(r[i])
        if equity > peak:
            peak = equity
        dd = 1.0 - equity / peak if peak > 0.0 else 0.0
        if not halted and dd >= float(max_drawdown):
            halted = True
            cooldown = int(cooldown_bars)
        elif halted:
            if cooldown > 0:
                cooldown -= 1
            elif dd <= float(recover_at):
                halted = False
        mask[i] = 0.0 if halted else 1.0
    idx = returns.index if isinstance(returns, pd.Series) else None
    return pd.Series(mask, index=idx, name="risk_on")


def daily_loss_guard(
    returns: Any,
    timestamps: Any | None = None,
    *,
    max_daily_loss: float = 0.03,
    cooldown_bars: int = 0,
) -> pd.Series:
    """Halt for the rest of a UTC day once that day's loss breaches the cap.

    The guard uses the cumulative return of the current UTC day *through* bar
    ``t`` and scales the signal formed at bar ``t``'s close, so the de-risking
    fill happens at the next bar.  A new UTC day resets the daily loss counter;
    an optional ``cooldown_bars`` keeps the halt alive across bars.
    """
    if not (0.0 < float(max_daily_loss) < 1.0):
        raise ValueError("max_daily_loss must be in (0, 1)")
    if int(cooldown_bars) < 0:
        raise ValueError("cooldown_bars must be >= 0")
    r = _as_series(returns, name="returns").fillna(0.0)
    if timestamps is None:
        if not isinstance(r.index, pd.DatetimeIndex):
            raise ValueError("timestamps are required when returns has no DatetimeIndex")
        ts = pd.DatetimeIndex(r.index)
    else:
        ts = pd.DatetimeIndex(pd.to_datetime(timestamps, utc=True))
        if len(ts) != len(r):
            raise ValueError("timestamps length must match returns")
    if ts.tz is None:
        ts = ts.tz_localize("UTC")
    else:
        ts = ts.tz_convert("UTC")
    dates = ts.strftime("%Y-%m-%d").to_numpy()
    vals = r.to_numpy(dtype="float64")
    n = len(vals)
    mask = np.ones(n, dtype="float64")
    day_equity = 1.0
    prev_date = None
    halted = False
    cooldown = 0
    for i in range(n):
        day = dates[i]
        if day != prev_date:
            day_equity = 1.0
            if cooldown <= 0:
                halted = False
            prev_date = day
        day_equity *= 1.0 + float(vals[i])
        day_ret = day_equity - 1.0
        if halted:
            if cooldown > 0:
                cooldown -= 1
        elif day_ret <= -float(max_daily_loss):
            halted = True
            cooldown = int(cooldown_bars)
        mask[i] = 0.0 if halted else 1.0
    out_index = r.index if isinstance(returns, pd.Series) else ts
    return pd.Series(mask, index=out_index, name="risk_on")


def apply_risk_mask(signal: pd.DataFrame, mask: pd.Series) -> pd.DataFrame:
    """Multiply a signal's ``side`` by a causal risk-on mask (0/1)."""
    if "side" not in signal.columns:
        raise ValueError("signal must contain a 'side' column")
    out = signal.copy()
    m = _as_series(mask, index=signal.index, name="risk_on").fillna(0.0)
    m = (m > 0.0).astype("float64")
    out["side"] = (
        np.sign(pd.to_numeric(out["side"], errors="coerce").fillna(0.0).to_numpy(dtype="float64"))
        * m.to_numpy(dtype="float64")
    )
    if "conf" in out.columns:
        out["conf"] = pd.to_numeric(out["conf"], errors="coerce").fillna(0.0).to_numpy(dtype="float64")
    return out
