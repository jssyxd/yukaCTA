"""Execution + performance accounting for the yukaCTA validation harness.

The contract implemented here is the one other workers import::

    run_backtest(bars, signal, *, fee_bps=5.0, slippage_bps=2.0, funding_rate=None,
                 target_vol=0.10, vol_window=30*24, notional=1.0, cost_model="taker")

Timing rules (these are the whole point of the harness -- see
``docs/05_validation.md``):

* ``bars`` is indexed by **bar close** time in UTC.  Bar ``t`` covers the
  interval ``(t - 1h, t]``; its ``open`` is the price at ``t - 1h``.
* The signal frame is indexed with the *same* index.  ``signal[t]`` is the
  output of the model as it was known at the **end of bar ``t``** (the model
  itself already applies the TDX ``REF(x, 1)`` lag, so the harness must not
  add a second lag of its own).
* The position for bar ``t+1`` is therefore formed from ``signal[t]`` and is
  filled at the **open of bar ``t+1``**  (market order, no look-ahead).
* A position held over bar ``i`` earns ``open[i+1] / open[i] - 1``; the last
  bar is marked to ``close[-1]`` because no further open exists.

Sizing (default ``sizing="vol_target"``)::

    target_position[t] = side[t] * conf[t] * target_vol / realised_vol[t]

``target_vol`` is annualised (default 10% p.a.), ``realised_vol`` is the
annualised rolling standard deviation of 60-minute log returns over
``vol_window`` bars (default 720 bars ~ 30 days).  The result is clipped to
``+/- max_leverage`` (default 1.0) and forced to zero while the volatility
estimator is still warming up (or when realised vol is degenerate).

Cost models:

* ``"taker"``  -- market order at the next open: ``(fee_bps + slippage_bps)``
  one-way, charged on the traded notional.
* ``"maker"``  -- passive limit order posted at the close of the signal bar
  (``L = close[t]``) and filled only if the *next* bar trades through it
  (``low <= L`` for a buy, ``high >= L`` for a sell).  If the market opens
  already through the limit the order is a taker and pays ``fee_bps``; a
  passive fill pays ``maker_fee_bps`` (default 1 bps) and no slippage.  A
  limit that is not touched expires and is re-posted at the next bar close.
  This is an honest OHLC-only fill model: it cannot know queue position, and
  it deliberately keeps the adverse selection (you get filled mostly when the
  market moves against you).
* ``"none"``   -- no transaction costs (used for the gross counterfactual).

Funding: ``funding_rate`` is a per-bar rate (already spread to the bar
frequency; crypto funding accrues every 8h, so a 1h series carries the rate
on the funding bars only).  Positive means longs pay shorts.  Cost is
``position * funding_rate`` in return units.

Pure python + numpy/pandas, no qlib.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, Mapping, Optional, Tuple

import numpy as np
import pandas as pd

from .metrics import PERIODS_PER_YEAR, compute_metrics

__all__ = [
    "run_backtest",
    "run_panel_backtest",
    "compute_target_positions",
    "realised_volatility",
    "COST_MODELS",
    "SIZING_MODELS",
]

COST_MODELS = ("taker", "maker", "none")
SIZING_MODELS = ("vol_target", "fixed", "full")

_EPS = 1e-12


# --------------------------------------------------------------------------
# input preparation
# --------------------------------------------------------------------------
def _prepare_bars(bars: pd.DataFrame) -> pd.DataFrame:
    """Validate the bar frame and return it with float OHLCV columns."""
    if not isinstance(bars, pd.DataFrame):
        raise TypeError("bars must be a pandas DataFrame")
    missing = [c for c in ("open", "high", "low", "close") if c not in bars.columns]
    if missing:
        raise ValueError(f"bars is missing required column(s): {missing}")
    out = bars.copy()
    for col in ("open", "high", "low", "close"):
        out[col] = pd.to_numeric(out[col], errors="coerce").astype("float64")
    if "volume" not in out.columns:
        out["volume"] = np.nan
    else:
        out["volume"] = pd.to_numeric(out["volume"], errors="coerce").astype("float64")
    if out.index.has_duplicates:
        raise ValueError("bars index must not contain duplicates")
    out = out.sort_index()
    if out[["open", "high", "low", "close"]].isna().any().any():
        raise ValueError("bars contains NaN in OHLC")
    if (out[["open", "high", "low", "close"]] <= 0).any().any():
        raise ValueError("bars must contain strictly positive prices")
    return out


def _prepare_signal(signal, index: pd.Index) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(side, conf)`` float arrays aligned to ``index``."""
    if isinstance(signal, pd.Series):
        side_s = signal.rename("side")
        conf_s = pd.Series(1.0, index=side_s.index, name="conf")
    elif isinstance(signal, pd.DataFrame):
        if "side" not in signal.columns:
            raise ValueError("signal must have a 'side' column")
        side_s = signal["side"]
        conf_s = signal["conf"] if "conf" in signal.columns else pd.Series(1.0, index=signal.index)
    else:
        raise TypeError("signal must be a DataFrame or Series")

    side_s = side_s.reindex(index)
    conf_s = conf_s.reindex(index)
    side = pd.to_numeric(side_s, errors="coerce").fillna(0.0).to_numpy(dtype="float64")
    conf = pd.to_numeric(conf_s, errors="coerce").fillna(0.0).to_numpy(dtype="float64")

    # side must be in {-1, 0, 1}; anything else is clipped to its sign.
    side = np.where(side > 0, 1.0, np.where(side < 0, -1.0, 0.0))
    conf = np.clip(conf, 0.0, 1.0)
    conf = np.where(side == 0.0, 0.0, conf)  # no direction -> no size
    return side, conf


def realised_volatility(
    bars: pd.DataFrame,
    vol_window: int = 30 * 24,
    periods_per_year: int = PERIODS_PER_YEAR,
) -> pd.Series:
    """Annualised rolling volatility of 60-minute log returns.

    Estimator: sample standard deviation (``ddof=1``) of the log returns of
    ``close`` over a trailing window of ``vol_window`` bars, annualised with
    ``sqrt(periods_per_year)``.  ``NaN`` while the window is not yet filled
    (minimum ``max(4, vol_window // 4)`` observations are required, so the
    estimator warms up quickly but is not noise).
    """
    logret = np.log(bars["close"]).diff()
    minp = max(4, int(vol_window) // 4)
    rv = logret.rolling(int(vol_window), min_periods=minp).std(ddof=1)
    return rv * math.sqrt(periods_per_year)


def compute_target_positions(
    bars: pd.DataFrame,
    signal,
    *,
    target_vol: float = 0.10,
    vol_window: int = 30 * 24,
    sizing: str = "vol_target",
    max_leverage: float = 1.0,
    vol_floor: float = 0.0,
    periods_per_year: int = PERIODS_PER_YEAR,
) -> pd.Series:
    """Desired position formed at the **close** of each bar (pre-execution).

    Returned series is indexed like ``bars``; ``run_backtest`` shifts it by
    one bar to obtain the executed position.
    """
    if sizing not in SIZING_MODELS:
        raise ValueError(f"unknown sizing {sizing!r}; expected one of {SIZING_MODELS}")
    side, conf = _prepare_signal(signal, bars.index)
    n = len(bars)

    if sizing == "full":
        raw = side.copy()
    elif sizing == "fixed":
        raw = side * conf
    else:  # vol_target
        rv = realised_volatility(bars, vol_window, periods_per_year).to_numpy(dtype="float64")
        with np.errstate(divide="ignore", invalid="ignore"):
            scale = np.where(np.isfinite(rv) & (rv > 0), target_vol / np.where(rv > 0, rv, 1.0), 0.0)
        if vol_floor > 0:
            scale = np.where(np.isfinite(rv) & (rv >= vol_floor), scale, 0.0)
        raw = side * conf * scale

    raw = np.clip(raw, -abs(max_leverage), abs(max_leverage))
    raw[~np.isfinite(raw)] = 0.0
    return pd.Series(raw, index=bars.index, name="target_position")


# --------------------------------------------------------------------------
# execution
# --------------------------------------------------------------------------
def run_backtest(
    bars: pd.DataFrame,
    signal: pd.DataFrame,
    *,
    fee_bps: float = 5.0,
    slippage_bps: float = 2.0,
    funding_rate: Optional[pd.Series] = None,
    target_vol: float = 0.10,
    vol_window: int = 30 * 24,
    notional: float = 1.0,
    cost_model: str = "taker",
    sizing: str = "vol_target",
    max_leverage: float = 1.0,
    maker_fee_bps: float = 1.0,
    vol_floor: float = 0.0,
    periods_per_year: int = PERIODS_PER_YEAR,
    signal_lag_bars: int = 0,
) -> dict:
    """Run a single-symbol backtest.

    Parameters
    ----------
    bars:
        DataFrame with ``open/high/low/close[/volume]`` indexed by UTC
        bar-close time.
    signal:
        DataFrame with columns ``side`` in ``{-1, 0, 1}`` and ``conf`` in
        ``(0, 1]`` on the *same* index.  The signal is assumed to be already
        lagged by the model (TDX ``REF(x, 1)``); the harness adds **no**
        further lag but shifts the position by one bar so that the fill
        happens at the next bar's open.
    signal_lag_bars:
        **Informational only.**  How many bars of lag the delivered signal
        already carries relative to the data it was computed from: ``0``
        means "computed from bar t's data, usable at bar t+1's open" (the
        default, and what the synthetic unit tests assume), ``1`` means the
        model already applies a one-bar ``REF(x, 1)`` (the yukaCTA TDX head
        does), so the signal is two bars stale relative to the bar it is
        traded on.  This parameter does **not** change the execution timing:
        the harness always forms the position from ``target[i-1]`` and fills
        at ``open[i]``.  It is used by the white-hat battery to inject
        look-ahead *relative to the model's information set* instead of
        relative to the harness's own conservatism (see
        :func:`yuka.validation.white_hat_tests`).

    Returns
    -------
    dict with keys ``positions``, ``returns_gross``, ``returns_net``,
    ``equity``, ``turnover``, ``costs``, ``metrics`` (from
    :func:`yuka.metrics.compute_metrics`) plus the extras ``target_position``,
    ``asset_returns``, ``funding_cost``, ``trades``, ``params``.
    """
    if cost_model not in COST_MODELS:
        raise ValueError(f"unknown cost_model {cost_model!r}; expected one of {COST_MODELS}")

    bars = _prepare_bars(bars)
    n = len(bars)
    index = bars.index

    target = compute_target_positions(
        bars,
        signal,
        target_vol=target_vol,
        vol_window=vol_window,
        sizing=sizing,
        max_leverage=max_leverage,
        vol_floor=vol_floor,
        periods_per_year=periods_per_year,
    ).to_numpy(dtype="float64")

    O = bars["open"].to_numpy(dtype="float64")
    H = bars["high"].to_numpy(dtype="float64")
    L = bars["low"].to_numpy(dtype="float64")
    C = bars["close"].to_numpy(dtype="float64")

    # exit price: next open (holding period = open[i] -> open[i+1]); the last
    # bar is marked to its own close because no further open exists.
    exit_price = np.empty(n, dtype="float64")
    exit_price[:-1] = O[1:]
    exit_price[-1] = C[-1]

    fee_rate = float(fee_bps) / 1e4
    slip_rate = float(slippage_bps) / 1e4
    maker_rate = float(maker_fee_bps) / 1e4

    positions = np.zeros(n, dtype="float64")
    turnover = np.zeros(n, dtype="float64")
    fee_cost = np.zeros(n, dtype="float64")
    slip_cost = np.zeros(n, dtype="float64")
    fill_price = O.copy()

    p = 0.0  # position currently held
    for i in range(1, n):
        desired = target[i - 1]          # known at the close of bar i-1
        delta = desired - p
        f = O[i]
        if abs(delta) > _EPS:
            if cost_model == "taker":
                p = desired
                f = O[i]
                fee_cost[i] = abs(delta) * fee_rate
                slip_cost[i] = abs(delta) * slip_rate
            elif cost_model == "maker":
                limit = C[i - 1]          # reference price when the order was posted
                filled = False
                if delta > 0:             # buy
                    if O[i] <= limit:
                        f = O[i]
                        filled = True
                        fee_cost[i] = delta * fee_rate          # crossed -> taker
                    elif L[i] <= limit:
                        f = limit
                        filled = True
                        fee_cost[i] = delta * maker_rate        # passive fill
                else:                      # sell
                    size = -delta
                    if O[i] >= limit:
                        f = O[i]
                        filled = True
                        fee_cost[i] = size * fee_rate
                    elif H[i] >= limit:
                        f = limit
                        filled = True
                        fee_cost[i] = size * maker_rate
                if filled:
                    p = desired
                # an untouched limit expires; the order is re-posted at the
                # next bar close against the (unchanged) target delta.
            else:  # cost_model == "none": fill at the open, no cost
                p = desired
                f = O[i]
        positions[i] = p
        turnover[i] = abs(p - (positions[i - 1] if i > 0 else 0.0))
        fill_price[i] = f

    # ---- per-bar PnL ---------------------------------------------------
    # p_before held over [entry, open[i]] plus p_after held over [fill, exit].
    p_before = np.concatenate([[0.0], positions[:-1]])
    r_gross = p_before * (fill_price / O - 1.0) + positions * (exit_price / fill_price - 1.0)
    r_gross = np.nan_to_num(r_gross, nan=0.0, posinf=0.0, neginf=0.0)
    r_gross[0] = 0.0  # flat before the first fill

    funding_cost = np.zeros(n, dtype="float64")
    if funding_rate is not None:
        fr = pd.to_numeric(pd.Series(funding_rate), errors="coerce")
        fr = fr.reindex(index).fillna(0.0).to_numpy(dtype="float64")
        funding_cost = positions * fr

    total_cost = fee_cost + slip_cost + funding_cost
    r_net = r_gross - total_cost

    ret_gross = pd.Series(r_gross, index=index, name="returns_gross")
    ret_net = pd.Series(r_net, index=index, name="returns_net")
    equity = pd.Series(
        float(notional) * (1.0 + r_net).cumprod(), index=index, name="equity"
    )
    pos_ser = pd.Series(positions, index=index, name="positions")
    turn_ser = pd.Series(turnover, index=index, name="turnover")

    metrics = compute_metrics(
        ret_net,
        equity=equity,
        periods_per_year=periods_per_year,
        turnover=turn_ser,
        positions=pos_ser,
    )
    gross_metrics = compute_metrics(
        ret_gross,
        periods_per_year=periods_per_year,
        turnover=turn_ser,
        positions=pos_ser,
    )

    n_trades = int((turnover > _EPS).sum())
    costs = {
        "total": float(total_cost.sum()),
        "fee": float(fee_cost.sum()),
        "slippage": float(slip_cost.sum()),
        "funding": float(funding_cost.sum()),
        "mean_per_bar": float(total_cost.mean()) if n else 0.0,
        "bps_charged_per_traded_notional": float(fee_rate + slip_rate) * 1e4,
        "model": cost_model,
    }

    return {
        "positions": pos_ser,
        "target_position": pd.Series(target, index=index, name="target_position"),
        "returns_gross": ret_gross,
        "returns_net": ret_net,
        "equity": equity,
        "turnover": turn_ser,
        "costs": costs,
        "metrics": metrics,
        "metrics_gross": gross_metrics,
        "asset_returns": pd.Series(exit_price / O - 1.0, index=index, name="asset_returns"),
        "funding_cost": pd.Series(funding_cost, index=index, name="funding_cost"),
        "fill_price": pd.Series(fill_price, index=index, name="fill_price"),
        "n_trades": n_trades,
        "params": {
            "fee_bps": float(fee_bps),
            "slippage_bps": float(slippage_bps),
            "maker_fee_bps": float(maker_fee_bps),
            "target_vol": float(target_vol),
            "vol_window": int(vol_window),
            "notional": float(notional),
            "cost_model": cost_model,
            "sizing": sizing,
            "max_leverage": float(max_leverage),
            "vol_floor": float(vol_floor),
            "signal_lag_bars": int(signal_lag_bars),
            "periods_per_year": int(periods_per_year),
            "n_bars": int(n),
        },
    }


def run_panel_backtest(
    panels: Mapping[str, Tuple[pd.DataFrame, pd.DataFrame]],
    *,
    weights: Optional[Mapping[str, float]] = None,
    equal_risk: bool = True,
    **bt_kwargs,
) -> dict:
    """Multi-instrument backtest.

    ``panels`` maps ``symbol -> (bars, signal)``.  Each symbol is run
    independently with :func:`run_backtest` and the per-symbol **net return
    series** are combined with a capital weight.

    Equal risk contribution (``equal_risk=True``, the default) is achieved by
    combining *vol-targeted* per-symbol returns with equal capital weights:
    each symbol's position is scaled to the same annualised target vol, so an
    equal capital weight gives an equal risk contribution (assuming
    uncorrelated instruments; correlations are **not** modelled here and that
    limitation is stated in the docs).

    Returns a dict with the combined ``returns_net``/``equity``/``metrics``,
    the per-symbol metrics and the weights actually used.
    """
    if not panels:
        raise ValueError("panels is empty")
    symbols = list(panels.keys())
    if weights is None:
        w = {s: 1.0 / len(symbols) for s in symbols}
    else:
        missing = [s for s in symbols if s not in weights]
        if missing:
            raise ValueError(f"missing weights for {missing}")
        total = float(sum(weights[s] for s in symbols))
        if total <= 0:
            raise ValueError("weights must sum to a positive number")
        w = {s: float(weights[s]) / total for s in symbols}

    per_symbol: Dict[str, dict] = {}
    series: Dict[str, pd.Series] = {}
    for sym in symbols:
        bars, signal = panels[sym]
        res = run_backtest(bars, signal, **bt_kwargs)
        per_symbol[sym] = {
            "metrics": res["metrics"],
            "metrics_gross": res["metrics_gross"],
            "costs": res["costs"],
            "n_trades": res["n_trades"],
        }
        series[sym] = res["returns_net"]

    # align on the union of timestamps (missing bars contribute 0 return)
    aligned = pd.concat(series, axis=1).sort_index().fillna(0.0)
    combined = pd.Series(0.0, index=aligned.index, name="returns_net")
    for sym in symbols:
        combined += w[sym] * aligned[sym]

    equity = (1.0 + combined).cumprod()
    metrics = compute_metrics(
        combined,
        equity=equity,
        periods_per_year=int(bt_kwargs.get("periods_per_year", PERIODS_PER_YEAR)),
    )
    return {
        "returns_net": combined,
        "returns_gross": pd.Series(0.0, index=aligned.index),
        "equity": equity,
        "weights": w,
        "metrics": metrics,
        "per_symbol": per_symbol,
        "symbols": symbols,
    }
