"""Performance metrics for the yukaCTA validation harness.

Conventions (see docs/05_validation.md for the full methodology):

* ``returns`` are simple periodic (per-bar) returns of a self-financing account,
  e.g. the net return series produced by ``yuka.backtest.run_backtest``.
* ``equity`` is the cumulative equity curve.  If it is not supplied it is built
  as ``equity[0] * prod(1 + returns)`` with a starting level of 1.0.
* ``periods_per_year`` defaults to ``365 * 24`` (60-minute crypto bars, 24/7).
* ``max_drawdown`` is non-positive (0.0 = no drawdown, -0.23 = lost 23% from a
  running peak).
* ``avg_turnover`` is the mean per-bar traded notional as a fraction of account
  notional; ``exposure`` is the mean absolute position (same units).  Both are
  ``NaN`` unless the caller passes the ``turnover`` / ``positions`` series
  (``run_backtest`` does).
* Degenerate cases follow explicit rules so the dict is always complete:
  zero volatility -> sharpe/sortino 0.0; no losing bars with positive PnL ->
  profit_factor +inf; flat equity -> calmar 0.0.  ``NaN`` means "undefined" and
  is rendered as ``null`` by the CLI JSON writer.

Pure python + numpy/pandas only.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

__all__ = ["compute_metrics", "PERIODS_PER_YEAR", "periods_per_year_for_timeframe"]

PERIODS_PER_YEAR = 365 * 24  # 60-minute bars, crypto trades 24/7


def periods_per_year_for_timeframe(timeframe: str) -> int:
    """Annualisation factor for a 24/7 crypto bar timeframe (e.g. 4h -> 2190)."""
    minutes = float(pd.Timedelta(timeframe).total_seconds() / 60.0)
    if not math.isfinite(minutes) or minutes <= 0:
        raise ValueError(f"timeframe must be positive, got {timeframe!r}")
    return int(round(365.0 * 24.0 * 60.0 / minutes))

#: Contract keys that ``compute_metrics`` always returns (order preserved).
METRIC_KEYS = (
    "total_return",
    "cagr",
    "ann_vol",
    "sharpe",
    "sortino",
    "max_drawdown",
    "calmar",
    "hit_rate",
    "profit_factor",
    "avg_turnover",
    "n_bars",
    "exposure",
)


def _safe_ratio(mean: float, std: float, periods_per_year: int) -> float:
    """``mean / std * sqrt(periods_per_year)`` with a degenerate-vol guard.

    A constant return series has a standard deviation of ~1e-19 rather than
    exactly 0 (floating point noise around the mean), which would produce an
    astronomically large Sharpe.  Any dispersion that is negligible relative
    to the mean is therefore reported as a zero-volatility strategy
    (Sharpe 0.0), as documented in the module docstring.
    """
    if not math.isfinite(std) or std <= 0.0:
        return 0.0
    if std <= 1e-12 * max(abs(mean), 1e-9):
        return 0.0
    value = mean / std * math.sqrt(periods_per_year)
    return value if math.isfinite(value) else 0.0


def _clean_returns(returns: pd.Series) -> pd.Series:
    """Return a float64 Series of finite returns (NaN rows dropped)."""
    if not isinstance(returns, pd.Series):
        returns = pd.Series(returns)
    r = pd.to_numeric(returns, errors="coerce").astype("float64")
    r = r.replace([np.inf, -np.inf], np.nan).dropna()
    return r


def compute_metrics(
    returns: pd.Series,
    equity: pd.Series | None = None,
    periods_per_year: int = PERIODS_PER_YEAR,
    turnover: pd.Series | None = None,
    positions: pd.Series | None = None,
) -> dict:
    """Compute the standard performance-metric dict.

    Parameters
    ----------
    returns:
        Per-bar simple returns (net of costs for headline metrics).
    equity:
        Optional equity curve on the same index.  When omitted the curve is
        compounded from ``returns`` starting at 1.0.  When supplied it is used
        for the drawdown path only: ``total_return``/``cagr`` are always
        derived from ``returns`` so the first bar is never dropped (the
        convention is ``equity[t]`` = account value *after* bar ``t``).
    periods_per_year:
        Annualisation factor (default 60-minute crypto bars: 365 * 24).
    turnover, positions:
        Optional per-bar traded-notional fraction and position series; enable
        ``avg_turnover`` and ``exposure`` (otherwise those are NaN).

    Returns
    -------
    dict with exactly the keys in ``METRIC_KEYS`` (values are Python floats or
    ints; ``NaN`` where a metric is undefined).
    """
    r = _clean_returns(returns)
    n = int(r.shape[0])

    # --- equity curve -----------------------------------------------------
    if equity is not None:
        eq = pd.to_numeric(pd.Series(equity), errors="coerce").astype("float64")
        if len(eq) != len(returns):
            raise ValueError("equity must have the same length as returns")
        if not np.isfinite(eq.to_numpy()).all():
            raise ValueError("equity contains non-finite values")
        if (eq <= 0).any():
            raise ValueError("equity must stay positive (compounding account)")
    else:
        eq = (1.0 + r).cumprod()
    # ``total_return``/``cagr`` always come from the return series so that the
    # first bar is never dropped (an equity curve given by the caller starts
    # *after* bar 0, so eq[0] would silently swallow r[0]).
    gross = float((1.0 + r).prod()) if n else float("nan")
    total_return = gross - 1.0 if n else float("nan")

    # --- return / risk ----------------------------------------------------
    if n == 0:
        return {k: (0 if k == "n_bars" else float("nan")) for k in METRIC_KEYS}

    if n >= 2 and gross > 0.0:
        cagr = gross ** (periods_per_year / n) - 1.0
    else:
        cagr = float("nan")

    if n >= 2:
        ann_vol = float(r.std(ddof=1)) * math.sqrt(periods_per_year)
    else:
        ann_vol = 0.0

    std = float(r.std(ddof=1)) if n >= 2 else 0.0
    sharpe = _safe_ratio(float(r.mean()), std, periods_per_year)

    downside = np.minimum(r.to_numpy(), 0.0)
    downside_dev = float(np.sqrt(np.mean(downside**2))) if n else 0.0
    sortino = _safe_ratio(float(r.mean()), downside_dev, periods_per_year)
    if downside_dev <= 0.0 and float(r.mean()) < 0.0:
        sortino = float("-inf")

    # The account starts at 1.0, so the running peak must include that
    # baseline: otherwise a loss on the very first bar is invisible.
    eq_with_base = pd.concat(
        [pd.Series([1.0], index=eq.index[:1] if len(eq.index) else [0]), eq],
        ignore_index=True,
    )
    running_peak = eq_with_base.cummax()
    dd = eq_with_base / running_peak - 1.0
    dd = dd.iloc[1:]
    if len(dd) == 0:
        dd = pd.Series([0.0])
    max_drawdown = float(dd.min())  # non-positive by construction

    if max_drawdown == 0.0:
        calmar = 0.0 if cagr <= 0.0 else float("inf")
    elif math.isfinite(cagr):
        calmar = cagr / abs(max_drawdown)
    else:
        calmar = float("nan")

    # --- trade statistics -------------------------------------------------
    nonzero = r[r != 0.0]
    if len(nonzero) > 0:
        hit_rate = float((nonzero > 0).mean())
    else:
        hit_rate = 0.0

    gains = float(r[r > 0.0].sum())
    losses = float(-r[r < 0.0].sum())
    if losses == 0.0:
        profit_factor = float("inf") if gains > 0.0 else float("nan")
    else:
        profit_factor = gains / losses

    if turnover is not None:
        tv = pd.to_numeric(pd.Series(turnover), errors="coerce").astype("float64")
        avg_turnover = float(tv.mean()) if len(tv) else float("nan")
    else:
        avg_turnover = float("nan")

    if positions is not None:
        pos = pd.to_numeric(pd.Series(positions), errors="coerce").astype("float64")
        exposure = float(pos.abs().mean()) if len(pos) else float("nan")
    else:
        exposure = float("nan")

    return {
        "total_return": float(total_return),
        "cagr": float(cagr),
        "ann_vol": float(ann_vol),
        "sharpe": float(sharpe),
        "sortino": float(sortino),
        "max_drawdown": float(max_drawdown),
        "calmar": float(calmar),
        "hit_rate": float(hit_rate),
        "profit_factor": float(profit_factor),
        "avg_turnover": float(avg_turnover),
        "n_bars": int(n),
        "exposure": float(exposure),
    }
