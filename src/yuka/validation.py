"""Walk-forward, IS/OOS, Monte-Carlo and white-hat validation for yukaCTA.

Everything in this module is deterministic (every stochastic test takes an
explicit ``seed``) and depends only on numpy/pandas -- qlib is not involved.

The tests implemented here, their null hypotheses and their pass criteria
are documented in ``docs/05_validation.md``; the docstrings below repeat the
null hypothesis so a caller never has to leave the code to interpret a
``passes`` flag.

Public API (stable -- other workers import these names):

* :func:`walk_forward`
* :func:`is_oos_split`
* :func:`monte_carlo`
* :func:`white_hat_tests`
* :func:`cost_sensitivity`
* :func:`regime_stability`
"""

from __future__ import annotations

import math
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .backtest import _prepare_bars, _prepare_signal, realised_volatility, run_backtest
from .metrics import PERIODS_PER_YEAR, compute_metrics

__all__ = [
    "walk_forward",
    "is_oos_split",
    "monte_carlo",
    "white_hat_tests",
    "cost_sensitivity",
    "regime_stability",
    "TURNOVER_SANITY_MAX",
    "FLIP_FRACTION_MAX",
    "EXPOSURE_CONCENTRATION_MAX",
]

#: A strategy that trades more than this fraction of the book per bar is
#: (almost always) a cost illusion rather than an edge.
TURNOVER_SANITY_MAX = 0.5
#: Fraction of bars on which the side may flip before the signal is called
#: "excessively noisy".
FLIP_FRACTION_MAX = 0.5
#: Maximum share of the total exposure a single hour / weekday may carry.
EXPOSURE_CONCENTRATION_MAX = 0.5
#: Minimum Sharpe gap that makes a feature "dead weight".
DEAD_FEATURE_TOL = 0.02


# ==========================================================================
# 1. walk-forward with purge + embargo
# ==========================================================================
def walk_forward(
    bars: pd.DataFrame,
    signal: pd.DataFrame,
    *,
    train_window_bars: int,
    test_window_bars: int,
    step_bars: int,
    purge_bars: int = 24,
    embargo_bars: int = 24,
    **bt_kwargs,
) -> dict:
    """Rolling walk-forward evaluation with purging and embargo.

    Window layout (bar indices, ``train``/``test`` are half-open ``[start, end)``):

    * ``test_start_k = k * step_bars``
    * ``train_end_k   = test_start_k - purge_bars`` -- the **purge** gap of
      ``purge_bars`` bars between the end of the training window and the
      start of the test window.  The purge must cover the longest label /
      holding horizon of the strategy (the model lags its inputs by one bar
      and the default purge of 24 bars ~ 1 day is deliberately conservative).
    * ``train_start_k = train_end_k - train_window_bars``, pushed forward to
      ``previous_test_end + embargo_bars`` when the **embargo** requires it.
      The embargo forbids the bars right after a test window from being used
      for training (they may be contaminated by the test set).
      When the embargo shortens the training window, the actual (shorter)
      window is reported and the window is flagged ``short_train_window``.
    * ``test_end_k = test_start_k + test_window_bars``.

    Overlapping test windows are skipped (they would double-count OOS PnL).

    Returns
    -------
    dict with ``windows`` (list of per-window dicts), ``is_oos`` (DataFrame,
    one row per window), ``oos_returns`` (net return series on the original
    index, ``NaN`` outside the test windows), ``summary`` (aggregate metrics
    over the concatenated OOS) and ``n_windows``.
    """
    bars = _prepare_bars(bars)
    n = len(bars)
    for name, value in (
        ("train_window_bars", train_window_bars),
        ("test_window_bars", test_window_bars),
        ("step_bars", step_bars),
    ):
        if int(value) <= 0:
            raise ValueError(f"{name} must be positive")
    if purge_bars < 0 or embargo_bars < 0:
        raise ValueError("purge_bars and embargo_bars must be >= 0")

    windows: List[dict] = []
    oos = pd.Series(np.nan, index=bars.index, dtype="float64", name="oos_returns_net")
    oos_gross = pd.Series(np.nan, index=bars.index, dtype="float64", name="oos_returns_gross")
    rows: List[dict] = []
    prev_test_end: Optional[int] = None
    k = 0
    while True:
        test_start = k * int(step_bars)
        if test_start + int(test_window_bars) > n:
            break
        test_end = test_start + int(test_window_bars)
        if prev_test_end is not None and test_start < prev_test_end:
            k += 1  # overlapping test window -> skip (would double count)
            continue

        train_end = test_start - int(purge_bars)
        train_start = train_end - int(train_window_bars)
        short = False
        if prev_test_end is not None and train_end > prev_test_end:
            # the embargo bars directly after the previous test window must
            # not enter the training set.  A training window that ends
            # *before* the previous test window never touches them and stays
            # untouched; a training window that reaches into the embargo
            # zone is pushed forward (and shortened).
            embargo_floor = prev_test_end + int(embargo_bars)
            if train_start < embargo_floor:
                train_start = embargo_floor
                short = True
        if train_start < 0 or train_end <= train_start or train_end > test_start:
            k += 1
            continue

        train_bars = bars.iloc[train_start:train_end]
        train_sig = _slice_signal(signal, train_bars.index)
        test_bars = bars.iloc[test_start:test_end]
        test_sig = _slice_signal(signal, test_bars.index)

        tr = run_backtest(train_bars, train_sig, **bt_kwargs)
        te = run_backtest(test_bars, test_sig, **bt_kwargs)

        oos.iloc[test_start:test_end] = te["returns_net"].to_numpy()
        oos_gross.iloc[test_start:test_end] = te["returns_gross"].to_numpy()

        row = {
            "window": len(windows),
            "train_start": bars.index[train_start],
            "train_end": bars.index[train_end - 1],
            "test_start": bars.index[test_start],
            "test_end": bars.index[test_end - 1],
            "train_start_idx": int(train_start),
            "train_end_idx": int(train_end),
            "test_start_idx": int(test_start),
            "test_end_idx": int(test_end),
            "purge_bars": int(purge_bars),
            "embargo_bars": int(embargo_bars),
            "short_train_window": bool(short),
            "train_bars": int(train_end - train_start),
            "test_bars": int(test_end - test_start),
            "is_sharpe": tr["metrics"]["sharpe"],
            "is_cagr": tr["metrics"]["cagr"],
            "is_max_drawdown": tr["metrics"]["max_drawdown"],
            "is_total_return": tr["metrics"]["total_return"],
            "oos_sharpe": te["metrics"]["sharpe"],
            "oos_sharpe_gross": te["metrics_gross"]["sharpe"],
            "oos_cagr": te["metrics"]["cagr"],
            "oos_max_drawdown": te["metrics"]["max_drawdown"],
            "oos_total_return": te["metrics"]["total_return"],
            "oos_hit_rate": te["metrics"]["hit_rate"],
            "oos_avg_turnover": te["metrics"]["avg_turnover"],
            "oos_n_trades": int(te["n_trades"]),
            "oos_cost": float(te["costs"]["total"]),
        }
        rows.append(row)
        windows.append(row)
        prev_test_end = test_end
        k += 1

    is_oos = pd.DataFrame(rows)
    summary = _summarise_oos(oos, is_oos, oos_gross=oos_gross,
                             periods_per_year=int(bt_kwargs.get("periods_per_year", PERIODS_PER_YEAR)))
    summary["n_windows"] = len(windows)
    summary["train_window_bars"] = int(train_window_bars)
    summary["test_window_bars"] = int(test_window_bars)
    summary["step_bars"] = int(step_bars)
    summary["purge_bars"] = int(purge_bars)
    summary["embargo_bars"] = int(embargo_bars)
    return {
        "windows": windows,
        "is_oos": is_oos,
        "oos_returns": oos,
        "oos_returns_gross": oos_gross,
        "summary": summary,
        "n_windows": len(windows),
    }


def _slice_signal(signal, index: pd.Index):
    """Restrict the signal frame to ``index`` (keeps ``side``/``conf`` cols)."""
    if isinstance(signal, pd.Series):
        return signal.reindex(index)
    if isinstance(signal, pd.DataFrame):
        return signal.reindex(index)
    raise TypeError("signal must be a DataFrame or Series")


def _summarise_oos(
    oos: pd.Series,
    is_oos: pd.DataFrame,
    oos_gross: Optional[pd.Series] = None,
    periods_per_year: int = PERIODS_PER_YEAR,
) -> dict:
    clean = oos.dropna()
    if len(clean) == 0:
        return {
            "sharpe": float("nan"),
            "total_return": float("nan"),
            "max_drawdown": float("nan"),
            "n_bars": 0,
            "profitable_window_fraction": float("nan"),
            "mean_window_sharpe": float("nan"),
        }
    metrics = compute_metrics(clean, periods_per_year=periods_per_year)
    sharpes = is_oos["oos_sharpe"] if len(is_oos) else pd.Series(dtype="float64")
    return {
        "sharpe": metrics["sharpe"],
        "sharpe_gross": (
            compute_metrics(oos_gross.dropna(), periods_per_year=periods_per_year)["sharpe"]
            if oos_gross is not None and len(oos_gross.dropna())
            else float("nan")
        ),
        "sortino": metrics["sortino"],
        "total_return": metrics["total_return"],
        "cagr": metrics["cagr"],
        "ann_vol": metrics["ann_vol"],
        "max_drawdown": metrics["max_drawdown"],
        "hit_rate": metrics["hit_rate"],
        "profit_factor": metrics["profit_factor"],
        "avg_turnover": metrics["avg_turnover"],
        "n_bars": int(metrics["n_bars"]),
        "profitable_window_fraction": float((sharpes > 0).mean()) if len(sharpes) else float("nan"),
        "mean_window_sharpe": float(sharpes.mean()) if len(sharpes) else float("nan"),
        "std_window_sharpe": float(sharpes.std(ddof=1)) if len(sharpes) > 1 else float("nan"),
    }


# ==========================================================================
# 2. chronological IS/OOS split
# ==========================================================================
def is_oos_split(
    bars: pd.DataFrame,
    signal: pd.DataFrame,
    *,
    split_ratio: float = 0.7,
    **bt_kwargs,
) -> dict:
    """Chronological in-sample / out-of-sample split (no shuffling).

    The first ``split_ratio`` of the bars form the in-sample leg, the rest
    the out-of-sample leg.  Each leg is back-tested independently (the
    position is reset to zero at the start of the OOS leg -- documented
    simplification: the OOS leg does not inherit the IS position).

    Returns the metrics of both legs plus an ``overfit`` block that flags the
    classic signature "IS much better than OOS".
    """
    if not 0.0 < split_ratio < 1.0:
        raise ValueError("split_ratio must be in (0, 1)")
    bars = _prepare_bars(bars)
    n = len(bars)
    split = int(n * split_ratio)
    if split < 2 or n - split < 2:
        raise ValueError("not enough bars to split")

    is_bars = bars.iloc[:split]
    oos_bars = bars.iloc[split:]
    is_res = run_backtest(is_bars, _slice_signal(signal, is_bars.index), **bt_kwargs)
    oos_res = run_backtest(oos_bars, _slice_signal(signal, oos_bars.index), **bt_kwargs)

    is_sharpe = is_res["metrics"]["sharpe"]
    oos_sharpe = oos_res["metrics"]["sharpe"]
    materially_better = bool(is_sharpe > 0 and (oos_sharpe < 0 or oos_sharpe < 0.5 * is_sharpe))
    if is_sharpe > 0 and oos_sharpe <= 0:
        verdict = "oos_nonpositive"
    elif materially_better:
        verdict = "is_materially_better_than_oos"
    else:
        verdict = "consistent"

    return {
        "split_ratio": float(split_ratio),
        "split_index": split,
        "split_time": bars.index[split] if split < n else None,
        "n_is": int(len(is_bars)),
        "n_oos": int(len(oos_bars)),
        "is_metrics": is_res["metrics"],
        "is_metrics_gross": is_res["metrics_gross"],
        "oos_metrics": oos_res["metrics"],
        "oos_metrics_gross": oos_res["metrics_gross"],
        "is_costs": is_res["costs"],
        "oos_costs": oos_res["costs"],
        "is_equity": is_res["equity"],
        "oos_equity": oos_res["equity"],
        "overfit": {
            "is_sharpe": is_sharpe,
            "oos_sharpe": oos_sharpe,
            "sharpe_ratio": float(oos_sharpe / is_sharpe) if is_sharpe else float("nan"),
            "materially_better": materially_better,
            "verdict": verdict,
            "note": (
                "IS materially better than OOS is the classic overfit signature; "
                "it is reported, never silently averaged away."
            ),
        },
    }


# ==========================================================================
# 3. Monte Carlo
# ==========================================================================
def monte_carlo(
    returns: pd.Series,
    *,
    n_sims: int = 2000,
    method: str = "block_bootstrap",
    block_size: int = 24,
    seed: int = 0,
    periods_per_year: int = PERIODS_PER_YEAR,
) -> dict:
    """Resample the return path and report the distribution of outcomes.

    Methods
    -------
    ``"block_bootstrap"``
        Circular moving-block bootstrap: the series is cut into blocks of
        ``block_size`` bars and blocks are resampled with replacement (the
        block preserves short-horizon autocorrelation, which an i.i.d.
        bootstrap would destroy).
    ``"bootstrap"``
        i.i.d. resampling of single bars.
    ``"parametric"``
        Gaussian resampling with the observed mean and standard deviation.

    Returns
    -------
    dict with the simulated distributions (``terminal_equity``, ``sharpe``,
    ``max_drawdown``), the summary percentiles ``p5_sharpe`` / ``p50_sharpe``
    / ``p95_sharpe``, ``prob_positive`` (P[Sharpe > 0]),
    ``prob_sharpe_nonpositive`` (P[Sharpe <= 0]), ``prob_terminal_above_1``
    (P[terminal equity > starting equity]) and
    ``prob_drawdown_worse_than_observed`` (P[simulated drawdown is deeper
    than the observed one]).

    Deterministic for a fixed ``seed``.
    """
    if method not in ("block_bootstrap", "bootstrap", "parametric"):
        raise ValueError(
            f"unknown method {method!r}; expected block_bootstrap/bootstrap/parametric"
        )
    if int(block_size) <= 0:
        raise ValueError("block_size must be positive")
    r = pd.to_numeric(pd.Series(returns), errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    r = r.to_numpy(dtype="float64")
    n = len(r)
    if n < 2:
        raise ValueError("need at least 2 return observations for Monte Carlo")

    rng = np.random.default_rng(int(seed))
    n_sims = int(n_sims)
    block = int(block_size)
    if method == "bootstrap":
        block = 1

    observed = compute_metrics(pd.Series(r), periods_per_year=periods_per_year)
    obs_dd = float(observed["max_drawdown"])

    sharpes = np.empty(n_sims, dtype="float64")
    terminal = np.empty(n_sims, dtype="float64")
    maxdds = np.empty(n_sims, dtype="float64")

    chunk = max(1, min(200, n_sims))
    done = 0
    while done < n_sims:
        m = min(chunk, n_sims - done)
        if method == "parametric":
            sim = rng.normal(r.mean(), r.std(ddof=1) if n > 1 else 0.0, size=(m, n))
        elif method == "bootstrap":
            sim = r[rng.integers(0, n, size=(m, n))]
        else:  # circular moving-block bootstrap
            n_blocks = int(math.ceil(n / block))
            starts = rng.integers(0, n, size=(m, n_blocks))
            offsets = np.arange(block)
            idx = (starts[:, :, None] + offsets[None, None, :]) % n
            sim = r[idx.reshape(m, -1)[:, :n]]
        eq = np.cumprod(1.0 + sim, axis=1)
        peak = np.maximum.accumulate(np.concatenate([np.ones((m, 1)), eq], axis=1), axis=1)
        dd = np.concatenate([np.ones((m, 1)), eq], axis=1) / peak - 1.0
        maxdds[done:done + m] = dd.min(axis=1)
        terminal[done:done + m] = eq[:, -1]
        mu = sim.mean(axis=1)
        sd = sim.std(axis=1, ddof=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            raw = np.where(sd > 0, mu / sd * math.sqrt(periods_per_year), 0.0)
        # a resampled path without dispersion must not produce a huge Sharpe
        degenerate = sd <= 1e-12 * np.maximum(np.abs(mu), 1e-9)
        sharpes[done:done + m] = np.where(degenerate | ~np.isfinite(raw), 0.0, raw)
        done += m

    p5, p50, p95 = np.percentile(sharpes, [5, 50, 95])
    return {
        "method": method,
        "block_size": int(block),
        "n_sims": int(n_sims),
        "seed": int(seed),
        "n_observations": int(n),
        "sharpe": sharpes,
        "terminal_equity": terminal,
        "max_drawdown": maxdds,
        "p5_sharpe": float(p5),
        "p50_sharpe": float(p50),
        "p95_sharpe": float(p95),
        "mean_sharpe": float(sharpes.mean()),
        "std_sharpe": float(sharpes.std(ddof=1)),
        "prob_positive": float((sharpes > 0).mean()),
        "prob_sharpe_nonpositive": float((sharpes <= 0).mean()),
        "prob_terminal_above_1": float((terminal > 1.0).mean()),
        "prob_drawdown_worse_than_observed": float((maxdds < obs_dd).mean()),
        "observed": {
            "sharpe": observed["sharpe"],
            "max_drawdown": obs_dd,
            "total_return": observed["total_return"],
        },
        "percentiles": {
            "terminal_equity_p5": float(np.percentile(terminal, 5)),
            "terminal_equity_p50": float(np.percentile(terminal, 50)),
            "terminal_equity_p95": float(np.percentile(terminal, 95)),
            "max_drawdown_p5": float(np.percentile(maxdds, 5)),
            "max_drawdown_p50": float(np.percentile(maxdds, 50)),
            "max_drawdown_p95": float(np.percentile(maxdds, 95)),
        },
    }


# ==========================================================================
# 4. cost sensitivity
# ==========================================================================
def cost_sensitivity(
    bars: pd.DataFrame,
    signal: pd.DataFrame,
    *,
    fee_bps: float = 5.0,
    slippage_bps: float = 2.0,
    multiples: Sequence[float] = (0.5, 1.0, 2.0, 5.0),
    **bt_kwargs,
) -> dict:
    """Net Sharpe as a function of the cost multiplier.

    ``multiples`` are applied to *both* the fee and the slippage.  The
    break-even multiple is the cost level at which the net Sharpe crosses
    zero (found on a fine grid and linearly interpolated); ``None`` means the
    strategy is still profitable at 20x the base cost.
    """
    base_fee = float(fee_bps)
    base_slip = float(slippage_bps)
    rows = []
    for mult in multiples:
        res = run_backtest(
            bars,
            signal,
            fee_bps=base_fee * mult,
            slippage_bps=base_slip * mult,
            **bt_kwargs,
        )
        rows.append(
            {
                "multiple": float(mult),
                "fee_bps": base_fee * mult,
                "slippage_bps": base_slip * mult,
                "net_sharpe": res["metrics"]["sharpe"],
                "gross_sharpe": res["metrics_gross"]["sharpe"],
                "net_total_return": res["metrics"]["total_return"],
                "cost_total": res["costs"]["total"],
            }
        )
    table = pd.DataFrame(rows)

    def _sharpe_at(mult: float) -> float:
        res = run_backtest(
            bars,
            signal,
            fee_bps=base_fee * mult,
            slippage_bps=base_slip * mult,
            **bt_kwargs,
        )
        return float(res["metrics"]["sharpe"])

    # coarse grid first, then a fine refinement around the first crossing
    grid = np.round(np.arange(0.0, 20.01, 0.25), 4)
    curve = np.array([_sharpe_at(g) for g in grid], dtype="float64")
    breakeven = None
    for i in range(1, len(grid)):
        if curve[i - 1] > 0 >= curve[i]:
            lo, hi = grid[i - 1], grid[i]
            fine = np.round(np.arange(lo, hi + 1e-9, 0.01), 4)
            fine_curve = np.array([_sharpe_at(g) for g in fine], dtype="float64")
            for j in range(1, len(fine)):
                if fine_curve[j - 1] > 0 >= fine_curve[j]:
                    span = fine_curve[j - 1] - fine_curve[j]
                    frac = (fine_curve[j - 1] / span) if span > 0 else 0.0
                    breakeven = float(fine[j - 1] + frac * (fine[j] - fine[j - 1]))
                    break
            break

    base = run_backtest(bars, signal, fee_bps=base_fee, slippage_bps=base_slip, **bt_kwargs)
    return {
        "base_fee_bps": base_fee,
        "base_slippage_bps": base_slip,
        "table": table,
        "sharpe_by_multiple": {float(r["multiple"]): float(r["net_sharpe"]) for r in rows},
        "gross_sharpe": base["metrics_gross"]["sharpe"],
        "net_sharpe": base["metrics"]["sharpe"],
        "breakeven_multiple": breakeven,
        "breakeven_note": (
            "cost multiplier at which the net Sharpe crosses zero; None = still "
            "profitable at 20x the base cost"
        ),
    }


# ==========================================================================
# 5. regime stability
# ==========================================================================
def regime_stability(
    bars: pd.DataFrame,
    returns: pd.Series,
    *,
    vol_window: int = 30 * 24,
    periods_per_year: int = PERIODS_PER_YEAR,
) -> dict:
    """Metrics per calendar half-year and per realised-volatility tercile.

    The volatility regime is defined by the *realised* volatility of the bar
    the return was earned in (the same rolling estimator the sizing uses),
    cut into terciles over the whole sample.
    """
    bars = _prepare_bars(bars)
    if not isinstance(bars.index, pd.DatetimeIndex):
        raise ValueError("regime_stability requires a DatetimeIndex")
    r = pd.Series(returns).reindex(bars.index)
    rv = realised_volatility(bars, vol_window, periods_per_year)

    df = pd.DataFrame({"returns": r, "rv": rv})
    df["year"] = df.index.year
    df["half"] = np.where(df.index.month <= 6, 1, 2)
    df["halfyear"] = df["year"].astype(str) + "-H" + df["half"].astype(str)

    half_rows = []
    for key, grp in df.groupby("halfyear", sort=True):
        m = compute_metrics(grp["returns"].dropna(), periods_per_year=periods_per_year)
        m["period"] = key
        m["n_bars"] = int(m["n_bars"])
        half_rows.append(m)
    by_half = pd.DataFrame(half_rows).set_index("period") if half_rows else pd.DataFrame()

    valid = df.dropna(subset=["rv"])
    edges: List[float] = []
    if len(valid) >= 3:
        edges = [float(valid["rv"].quantile(q)) for q in (1 / 3, 2 / 3)]
        labels = ["low_vol", "mid_vol", "high_vol"]
        bins = [-np.inf] + edges + [np.inf]
        df["regime"] = pd.cut(df["rv"], bins=bins, labels=labels)
    else:
        df["regime"] = "unknown"
        labels = ["unknown"]

    regime_rows = []
    for key in labels:
        grp = df[df["regime"] == key] if key != "unknown" else df.iloc[0:0]
        m = compute_metrics(grp["returns"].dropna(), periods_per_year=periods_per_year)
        m["regime"] = key
        m["n_bars"] = int(m["n_bars"])
        regime_rows.append(m)
    by_regime = pd.DataFrame(regime_rows).set_index("regime") if regime_rows else pd.DataFrame()

    return {
        "by_half_year": by_half,
        "by_vol_regime": by_regime,
        "vol_tercile_edges": edges,
        "n_half_years": int(len(by_half)),
        "summary": {
            "half_years_with_data": int(len(by_half)),
            "profitable_half_years": int((by_half["sharpe"] > 0).sum()) if len(by_half) else 0,
            "profitable_regimes": int((by_regime["sharpe"] > 0).sum()) if len(by_regime) else 0,
            "worst_half_year": (by_half["sharpe"].idxmin() if len(by_half) else None),
            "best_half_year": (by_half["sharpe"].idxmax() if len(by_half) else None),
        },
    }


# ==========================================================================
# 6. white-hat battery
# ==========================================================================
def _run_sharpe(bars, signal, bt_kwargs) -> float:
    res = run_backtest(bars, signal, **bt_kwargs)
    return float(res["metrics"]["sharpe"])


def _shift_signal(signal, bars_index: pd.Index, bars: pd.DataFrame, k: int) -> pd.DataFrame:
    """Shift the signal by ``k`` bars.

    ``k > 0`` moves the signal *later* in time (each bar now carries the
    signal of ``k`` bars ago -- the classic "one bar too late" test).
    ``k < 0`` moves it *earlier* (each bar carries the signal of ``|k|``
    bars in the future -- a deliberate look-ahead).
    """
    if isinstance(signal, pd.Series):
        sig = signal.to_frame("side")
    else:
        sig = signal.copy()
    # pandas shift(k) -> out[t] = sig[t - k]:
    #   k > 0 : the signal is used ``k`` bars LATE (delayed / "forward" shift)
    #   k < 0 : the signal is used ``|k|`` bars EARLY (future information)
    shifted = sig.shift(k) if k else sig.copy()
    shifted = shifted.reindex(bars_index)
    if "side" in sig.columns:
        shifted["side"] = shifted["side"].fillna(0.0)
    if "conf" in shifted.columns:
        shifted["conf"] = shifted["conf"].fillna(0.0)
    return shifted


def white_hat_tests(
    bars: pd.DataFrame,
    signal: pd.DataFrame,
    *,
    feature_signals: Optional[pd.DataFrame] = None,
    feature_model: Optional[callable] = None,
    feature_columns: Optional[Sequence[str]] = None,
    signal_lag_bars: int = 0,
    n_sign_flips: int = 50,
    shift_bars: int = 1,
    seed: int = 0,
    **bt_kwargs,
) -> dict:
    """Diagnostic battery against look-ahead and self-deception.

    Every entry of the returned ``tests`` list has the shape
    ``{'name', 'statistic', 'null_hypothesis', 'passes', 'detail'}``.

    Parameters
    ----------
    signal_lag_bars:
        How many bars of lag the delivered signal already carries relative to
        the data it was computed from.  ``0`` (default) means "computed from
        bar ``t``'s data, usable at bar ``t+1``'s open"; ``1`` means the
        model already applies a one-bar ``REF(x, 1)`` (the yukaCTA TDX head
        does), so ``published[t]`` reflects the close of bar ``t-1``.

        This value decides **where the look-ahead probe starts**.  The
        harness itself always trades ``target[i-1]`` at ``open[i]``, i.e. it
        contributes one bar of its own conservatism on top of the model's
        lag.  To inject look-ahead *relative to the model's information set*
        the probe must therefore use ``signal_lag_bars + 1`` bars, and not
        one (see :func:`_shift_signal` and the ``shift_backward`` test).

    The tests:

    1. ``shift_forward``  -- the signal is delayed by ``shift_bars`` bars.
       Null: a signal with no look-ahead loses its edge when it is used one
       bar late.  Pass: the delayed Sharpe is strictly below the baseline.
    2. ``shift_backward`` -- ``signal_lag_bars + 1`` bars of *future*
       information are injected into the signal.  Null: a clean signal does
       not profit from information it could not have had.  Pass: the
       probe's Sharpe is strictly below the baseline; if the strategy is
       still profitable the feature layer is flagged as look-ahead.
    3. ``sign_flip`` -- the null flips the sign of random **runs** of the
       baseline signal, which preserves the run-length structure and hence
       the turnover (a per-bar flip is *not* a valid null for a
       low-turnover strategy; it is reported as a diagnostic only).  Pass:
       the baseline **gross** Sharpe beats the 95th percentile of the
       turnover-matched null and the empirical p <= 0.05.
    4. ``feature_permutation`` -- one input feature at a time is shuffled and
       the drop in the strategy metric is measured.  Features whose removal
       changes nothing are dead weight.  Requires ``feature_model`` (a
       callable ``features -> signal frame``) or ``feature_signals`` (one
       ablation signal per feature column); when neither is available the
       test reports ``skipped`` instead of faking a result.
    5. ``turnover_sanity`` -- average traded notional per bar.  Null: the
       strategy is not a per-bar flip machine (which is a cost illusion).
    6. ``signal_persistence`` -- distribution of the run lengths of ``side``
       and the fraction of bars on which the side flips.
    7. ``exposure_concentration`` -- exposure by UTC hour and by weekday.
    """
    bars = _prepare_bars(bars)
    rng = np.random.default_rng(int(seed))
    tests: List[dict] = []
    lag_bars = int(signal_lag_bars)

    base = run_backtest(bars, signal, **bt_kwargs)
    base_sharpe = float(base["metrics"]["sharpe"])
    base_gross = float(base["metrics_gross"]["sharpe"])
    base_turnover = float(base["metrics"]["avg_turnover"])

    # --- 1. shift forward: the signal is used one bar late ----------------
    fwd_sig = _shift_signal(signal, bars.index, bars, abs(int(shift_bars)))
    fwd = run_backtest(bars, fwd_sig, **bt_kwargs)
    fwd_sharpe = float(fwd["metrics"]["sharpe"])
    tests.append(
        {
            "name": "shift_forward",
            "statistic": {
                "baseline_sharpe": base_sharpe,
                "shifted_sharpe": fwd_sharpe,
                "delta": fwd_sharpe - base_sharpe,
                "shift_bars": int(shift_bars),
                "signal_lag_bars": lag_bars,
                "convention": "sig_shift[t] = sig[t - shift_bars] (signal used one bar late)",
            },
            "null_hypothesis": (
                "A signal with no look-ahead loses its edge when it is applied one "
                "bar late; a strategy that survives the delay is suspicious."
            ),
            "passes": bool(fwd_sharpe < base_sharpe),
            "detail": (
                f"delaying the signal by {int(shift_bars)} bar(s) moved the net Sharpe "
                f"from {base_sharpe:.3f} to {fwd_sharpe:.3f} "
                f"({'degraded as expected' if fwd_sharpe < base_sharpe else 'NO degradation - suspicious'})"
            ),
        }
    )

    # --- 2. shift backward: inject look-ahead relative to the model -------
    # The harness trades target[i-1] at open[i].  If the delivered signal
    # already carries `lag_bars` bars of lag, then out[t] = sig[t + L]
    # reflects the data through the close of bar t + L - 1 - lag_bars.  The
    # execution happens at open[i] (the price at the close of bar i-1), so
    # information through the close of bar i-1 is NOT look-ahead (it is
    # exactly the live-trading timing) and information through the close of
    # bar i is.  Hence L = lag_bars is the last honest offset and
    # L = lag_bars + 1 is the smallest look-ahead injection.
    look_ahead_offset = lag_bars + 1
    bwd_sig = _shift_signal(signal, bars.index, bars, -look_ahead_offset)
    bwd = run_backtest(bars, bwd_sig, **bt_kwargs)
    bwd_sharpe = float(bwd["metrics"]["sharpe"])
    still_profitable = bool(bwd_sharpe > 0 and base_sharpe > 0)
    vacuous = look_ahead_offset <= 0
    tests.append(
        {
            "name": "shift_backward",
            "statistic": {
                "baseline_sharpe": base_sharpe,
                "shifted_sharpe": bwd_sharpe,
                "delta": bwd_sharpe - base_sharpe,
                "shift_bars": int(shift_bars),
                "signal_lag_bars": lag_bars,
                "look_ahead_probe_offset_bars": int(look_ahead_offset),
                "convention": (
                    "sig_shift[t] = sig[t + look_ahead_probe_offset_bars] "
                    "(the signal carries information from the future)"
                ),
            },
            "null_hypothesis": (
                "A signal whose features are free of look-ahead does not profit from "
                "information it could not have had.  The probe injects "
                f"{look_ahead_offset} bar(s) of look-ahead relative to the model's "
                f"information set (signal_lag_bars={lag_bars} plus the harness's own "
                "one-bar conservatism), so it cannot be confused with the harness "
                "merely removing its own extra lag."
            ),
            "passes": bool(vacuous or bwd_sharpe < base_sharpe),
            "detail": (
                (
                    "probe is vacuous (0 bars of look-ahead injected) - test skipped"
                    if vacuous
                    else (
                        f"injecting {look_ahead_offset} bar(s) of look-ahead "
                        f"(signal_lag_bars={lag_bars}) moved the net Sharpe from "
                        f"{base_sharpe:.3f} to {bwd_sharpe:.3f}"
                    )
                )
                + (
                    "; the strategy is STILL profitable -> look-ahead in the feature layer suspected"
                    if still_profitable
                    else ""
                )
            ),
        }
    )

    # --- 3. sign flip: turnover-matched null -------------------------------
    side_arr, conf_arr = _prepare_signal(signal, bars.index)
    sig_df = pd.DataFrame({"side": side_arr, "conf": conf_arr}, index=bars.index)
    n_flips = int(n_sign_flips)
    matched_gross = np.empty(n_flips, dtype="float64")
    matched_net = np.empty(n_flips, dtype="float64")
    matched_turn = np.empty(n_flips, dtype="float64")
    perbar_gross = np.empty(n_flips, dtype="float64")
    perbar_net = np.empty(n_flips, dtype="float64")
    perbar_turn = np.empty(n_flips, dtype="float64")
    for i in range(n_flips):
        # (a) turnover-matched null: flip the sign of random *runs*, so the
        #     run-length structure (and therefore the trading frequency and
        #     the turnover) of the baseline is preserved.
        flipped = sig_df.copy()
        flipped["side"] = _flip_runs(side_arr, rng)
        res = run_backtest(bars, flipped, **bt_kwargs)
        matched_gross[i] = float(res["metrics_gross"]["sharpe"])
        matched_net[i] = float(res["metrics"]["sharpe"])
        matched_turn[i] = float(res["metrics"]["avg_turnover"])
        # (b) per-bar flip: a diagnostic about cost sensitivity, NOT the null
        signs = rng.choice(np.array([-1.0, 1.0]), size=len(sig_df))
        flipped2 = sig_df.copy()
        flipped2["side"] = side_arr * signs
        res2 = run_backtest(bars, flipped2, **bt_kwargs)
        perbar_gross[i] = float(res2["metrics_gross"]["sharpe"])
        perbar_net[i] = float(res2["metrics"]["sharpe"])
        perbar_turn[i] = float(res2["metrics"]["avg_turnover"])

    gross_p95 = float(np.percentile(matched_gross, 95))
    gross_mean = float(matched_gross.mean())
    p_gross = (1.0 + int((matched_gross >= base_gross).sum())) / (n_flips + 1.0)
    p_net = (1.0 + int((matched_net >= base_sharpe).sum())) / (n_flips + 1.0)
    p_perbar = (1.0 + int((perbar_gross >= base_gross).sum())) / (n_flips + 1.0)
    null_turn = float(matched_turn.mean())
    perbar_turn_mean = float(perbar_turn.mean())
    ratio = (null_turn / base_turnover) if base_turnover else float("nan")
    perbar_ratio = (perbar_turn_mean / base_turnover) if base_turnover else float("nan")
    tests.append(
        {
            "name": "sign_flip",
            "statistic": {
                # the verdict is taken on the GROSS Sharpe: the matched null
                # pays the same costs as the baseline, so gross isolates the
                # directional edge from the cost effect.
                "baseline_sharpe": float(base_gross),
                "null_mean_sharpe": gross_mean,
                "null_p95_sharpe": gross_p95,
                "null_std_sharpe": float(matched_gross.std(ddof=1)) if n_flips > 1 else 0.0,
                "empirical_p_value": float(p_gross),
                "n_draws": n_flips,
                "null_model": "run-preserving (turnover-matched) sign flips",
                "baseline_net_sharpe": float(base_sharpe),
                "null_net_mean_sharpe": float(matched_net.mean()),
                "null_net_p95_sharpe": float(np.percentile(matched_net, 95)),
                "empirical_p_value_net": float(p_net),
                "baseline_turnover": float(base_turnover),
                "null_mean_turnover": null_turn,
                "null_turnover_ratio": float(ratio),
                "per_bar_flip_diagnostic": {
                    "mean_sharpe": float(perbar_gross.mean()),
                    "p95_sharpe": float(np.percentile(perbar_gross, 95)),
                    "mean_net_sharpe": float(perbar_net.mean()),
                    "mean_turnover": perbar_turn_mean,
                    "turnover_ratio": float(perbar_ratio),
                    "empirical_p_value": float(p_perbar),
                    "note": (
                        "a per-bar sign flip destroys the run structure and inflates the "
                        "turnover by an order of magnitude; it measures the cost "
                        "difference, not directional skill, and is therefore NOT the "
                        "test's null"
                    ),
                },
            },
            "null_hypothesis": (
                "The strategy's directional edge is indistinguishable from a null that "
                "keeps the baseline's run-length structure (and therefore its turnover) "
                "but randomises the direction of each run.  A per-bar sign flip is NOT "
                "a valid null for a low-turnover strategy: it flips ~50% of the bars "
                "instead of the baseline's few percent, pays vastly more costs and "
                "would certify the cost difference as skill."
            ),
            "passes": bool(base_gross > gross_p95 and p_gross <= 0.05),
            "detail": (
                f"baseline gross Sharpe {base_gross:.3f} vs the turnover-matched null "
                f"p95 {gross_p95:.3f} (null gross mean {gross_mean:.3f}, empirical "
                f"p = {p_gross:.3f}); turnover baseline {base_turnover:.5f} vs null "
                f"{null_turn:.5f} (ratio {ratio:.2f}); net: baseline {base_sharpe:.3f} "
                f"vs null mean {matched_net.mean():.3f} (p = {p_net:.3f})"
            ),
        }
    )

    # --- 4. feature permutation -------------------------------------------
    tests.append(
        _feature_permutation_test(
            bars, signal, base_sharpe, base_gross, feature_signals=feature_signals,
            feature_model=feature_model, feature_columns=feature_columns, rng=rng,
            bt_kwargs=bt_kwargs,
        )
    )

    # --- 5. turnover sanity ------------------------------------------------
    turnover = base["turnover"]
    avg_turnover = float(turnover.mean())
    p99_turnover = float(turnover.quantile(0.99))
    turnover_per_year = avg_turnover * int(bt_kwargs.get("periods_per_year", PERIODS_PER_YEAR))
    tests.append(
        {
            "name": "turnover_sanity",
            "statistic": {
                "avg_turnover_per_bar": avg_turnover,
                "p99_turnover_per_bar": p99_turnover,
                "turnover_per_year": turnover_per_year,
                "n_trades": int(base["n_trades"]),
                "threshold": TURNOVER_SANITY_MAX,
            },
            "null_hypothesis": (
                "The strategy does not re-trade the whole book on every bar (a per-bar "
                "flip machine is a cost illusion, not an edge)."
            ),
            "passes": bool(avg_turnover <= TURNOVER_SANITY_MAX),
            "detail": (
                f"average traded notional {avg_turnover:.4f} of the book per bar "
                f"({turnover_per_year:.1f}x per year); threshold {TURNOVER_SANITY_MAX}"
            ),
        }
    )

    # --- 6. signal persistence --------------------------------------------
    runs, flips = _run_lengths(side_arr)
    flip_fraction = float(flips)
    run_lens = runs if len(runs) else np.array([0])
    tests.append(
        {
            "name": "signal_persistence",
            "statistic": {
                "flip_fraction": flip_fraction,
                "n_runs": int(len(runs)),
                "mean_run_length": float(run_lens.mean()),
                "median_run_length": float(np.median(run_lens)),
                "max_run_length": int(run_lens.max()),
                "run_length_histogram": {
                    int(k): int(v) for k, v in zip(*np.unique(run_lens, return_counts=True))
                },
                "threshold": FLIP_FRACTION_MAX,
            },
            "null_hypothesis": (
                "The side is persistent: it does not flip on more than half of the bars "
                "(excessive flipping is cost death)."
            ),
            "passes": bool(flip_fraction <= FLIP_FRACTION_MAX),
            "detail": (
                f"side flips on {flip_fraction:.2%} of the bars; mean run length "
                f"{run_lens.mean():.2f} bars, longest run {int(run_lens.max())} bars"
            ),
        }
    )

    # --- 7. exposure concentration ----------------------------------------
    positions = base["positions"]
    exposure = positions.abs()
    by_hour = exposure.groupby(exposure.index.hour).mean()
    by_hour_share = by_hour / by_hour.sum() if by_hour.sum() > 0 else by_hour
    by_weekday = exposure.groupby(exposure.index.dayofweek).mean()
    by_weekday_share = by_weekday / by_weekday.sum() if by_weekday.sum() > 0 else by_weekday
    max_hour_share = float(by_hour_share.max()) if len(by_hour_share) else 0.0
    max_weekday_share = float(by_weekday_share.max()) if len(by_weekday_share) else 0.0
    tests.append(
        {
            "name": "exposure_concentration",
            "statistic": {
                "max_hour_exposure_share": max_hour_share,
                "max_weekday_exposure_share": max_weekday_share,
                "exposure_by_hour": {int(k): float(v) for k, v in by_hour.items()},
                "exposure_by_weekday": {int(k): float(v) for k, v in by_weekday.items()},
                "threshold": EXPOSURE_CONCENTRATION_MAX,
            },
            "null_hypothesis": (
                "The exposure is spread over the clock and the week; a single hour or "
                "weekday carrying most of the exposure means the result is a regime "
                "artefact rather than a stable edge."
            ),
            "passes": bool(max_hour_share <= EXPOSURE_CONCENTRATION_MAX
                           and max_weekday_share <= EXPOSURE_CONCENTRATION_MAX),
            "detail": (
                f"largest hourly exposure share {max_hour_share:.2%}, largest weekday "
                f"share {max_weekday_share:.2%} (threshold {EXPOSURE_CONCENTRATION_MAX:.0%})"
            ),
        }
    )

    return {
        "tests": tests,
        "n_tests": len(tests),
        "n_failed": int(sum(1 for t in tests if not t["passes"])),
        "all_passed": bool(all(t["passes"] for t in tests)),
        "baseline": {
            "net_sharpe": base_sharpe,
            "gross_sharpe": base_gross,
            "avg_turnover": base_turnover,
            "metrics": base["metrics"],
            "costs": base["costs"],
        },
        "signal_lag_bars": lag_bars,
        "seed": int(seed),
    }


def _flip_runs(side: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Flip the sign of each maximal run of equal values with probability 0.5.

    This is the **turnover-matched** null: the run-length structure of the
    baseline signal (and therefore its trading frequency and its turnover) is
    preserved, only the direction of each run is randomised.  A per-bar sign
    flip would instead flip ~50% of the bars and turn a low-turnover strategy
    into a cost-illusion machine, which makes the comparison meaningless.
    """
    if len(side) == 0:
        return side.copy()
    run_id = np.cumsum(
        np.concatenate(([0], (np.diff(side) != 0).astype(np.int64)))
    )
    n_runs = int(run_id[-1]) + 1
    flip = rng.random(n_runs) < 0.5
    mult = np.where(flip[run_id], -1.0, 1.0)
    return side * mult


def _run_lengths(side: np.ndarray) -> Tuple[np.ndarray, float]:
    """Run lengths of the side series and the fraction of bars on which it flips."""
    if len(side) == 0:
        return np.array([0]), 0.0
    changes = np.nonzero(np.diff(side))[0]
    runs = np.diff(np.concatenate([[-1], changes, [len(side) - 1]]))
    flips = float(len(changes)) / float(len(side))
    return runs, flips


def _feature_permutation_test(
    bars: pd.DataFrame,
    signal: pd.DataFrame,
    base_sharpe: float,
    base_gross: float,
    *,
    feature_signals: Optional[pd.DataFrame],
    feature_model: Optional[callable],
    feature_columns: Optional[Sequence[str]],
    rng: np.random.Generator,
    bt_kwargs: Mapping,
) -> dict:
    """Shuffle one input feature at a time and measure the metric drop.

    The *gross* Sharpe drop is the statistic: the net Sharpe of a permuted
    run is contaminated by the turnover change (a shuffled feature usually
    makes the signal flip more often, which costs money and dilutes the
    equity path), so the net drop is reported next to the turnover change
    but the dead-weight verdict is taken on the gross drop.

    ``feature_columns`` selects exactly which columns are permuted (the
    model's inputs).  When it is not given, every column of the signal frame
    other than ``side``/``conf`` is permuted -- which, for a signal frame that
    also carries derived columns such as ``tssum`` or ``ready``, would flag
    columns the model never reads as dead weight.  Pass the model's input
    columns explicitly.
    """
    entries: List[dict] = []
    status = "ok"

    extra_cols = []
    if isinstance(signal, pd.DataFrame):
        extra_cols = [c for c in signal.columns if c not in ("side", "conf")]
    if feature_columns is not None:
        cols = [c for c in feature_columns if isinstance(signal, pd.DataFrame) and c in signal.columns]
        missing = [c for c in feature_columns if c not in cols]
    else:
        cols = list(extra_cols)
        missing = []

    base_turnover = float(
        run_backtest(bars, signal, **bt_kwargs)["metrics"]["avg_turnover"]
    )

    if feature_model is not None:
        # The model can be re-evaluated: permute each feature column of the
        # signal frame (which is expected to carry the feature matrix) and
        # recompute side/conf.
        for col in cols:
            values = pd.to_numeric(signal[col], errors="coerce").to_numpy(dtype="float64")
            permuted = signal.copy()
            valid = np.isfinite(values)
            if valid.sum() > 1:
                shuffled = values.copy()
                shuffled[valid] = values[valid][rng.permutation(int(valid.sum()))]
                permuted[col] = shuffled
            new_signal = feature_model(permuted)
            res = run_backtest(bars, new_signal, **bt_kwargs)
            gross = float(res["metrics_gross"]["sharpe"])
            net = float(res["metrics"]["sharpe"])
            turnover = float(res["metrics"]["avg_turnover"])
            drop_gross = base_gross - gross
            entries.append(
                {
                    "feature": col,
                    "sharpe_gross": gross,
                    "sharpe_net": net,
                    "sharpe_drop": drop_gross,          # gross drop = information effect
                    "sharpe_drop_net": base_sharpe - net,
                    "avg_turnover": turnover,
                    "turnover_change": turnover - base_turnover,
                    "dead": bool(abs(drop_gross) <= DEAD_FEATURE_TOL),
                }
            )
    elif feature_signals is not None and len(feature_signals.columns) > 0:
        # One ablation signal per feature column: shuffle the side of that
        # ablation and re-run.
        for col in feature_signals.columns:
            values = pd.to_numeric(feature_signals[col], errors="coerce").fillna(0.0).to_numpy()
            values = np.where(values > 0, 1.0, np.where(values < 0, -1.0, 0.0))
            order = rng.permutation(len(values))
            alt = pd.DataFrame({"side": values[order], "conf": np.ones(len(values))}, index=bars.index)
            res = run_backtest(bars, alt, **bt_kwargs)
            gross = float(res["metrics_gross"]["sharpe"])
            net = float(res["metrics"]["sharpe"])
            turnover = float(res["metrics"]["avg_turnover"])
            drop_gross = base_gross - gross
            entries.append(
                {
                    "feature": str(col),
                    "sharpe_gross": gross,
                    "sharpe_net": net,
                    "sharpe_drop": drop_gross,
                    "sharpe_drop_net": base_sharpe - net,
                    "avg_turnover": turnover,
                    "turnover_change": turnover - base_turnover,
                    "dead": bool(abs(drop_gross) <= DEAD_FEATURE_TOL),
                }
            )
    else:
        status = "skipped"

    if status == "skipped":
        return {
            "name": "feature_permutation",
            "statistic": {
                "status": "skipped",
                "n_features_tested": 0,
                "n_dead_features": None,
                "unconsumed_columns": extra_cols,
                "required_inputs": (
                    "feature_model=callable(features)->signal frame, or "
                    "feature_signals=DataFrame with one ablation side-series per column"
                ),
            },
            "null_hypothesis": (
                "Every input feature carries information: permuting it changes the "
                "strategy metric; features whose permutation changes nothing are dead weight."
            ),
            "passes": True,
            "detail": (
                "skipped: the harness cannot recompute the signal from raw features "
                "(no feature model / ablation signals supplied), and the "
                f"{len(extra_cols)} extra signal column(s) are not consumed by the "
                "backtest, so permuting them would trivially change nothing. "
                "Nothing was faked."
            ),
        }

    n_dead = int(sum(1 for e in entries if e["dead"]))
    dropped = sorted(entries, key=lambda e: e["sharpe_drop"])
    return {
        "name": "feature_permutation",
        "statistic": {
            "status": status,
            "n_features_tested": len(entries),
            "n_dead_features": n_dead,
            "dead_feature_tolerance": DEAD_FEATURE_TOL,
            "baseline_gross_sharpe": base_gross,
            "baseline_net_sharpe": base_sharpe,
            "baseline_avg_turnover": base_turnover,
            "statistic_used": "gross Sharpe drop (the net drop is contaminated by the turnover change)",
            "missing_columns": missing,
            "features": entries,
            "most_influential": [e["feature"] for e in dropped[:5]],
            "least_influential": [e["feature"] for e in dropped[-5:]],
        },
        "null_hypothesis": (
            "Every input feature carries information: permuting it changes the "
            "strategy metric; features whose permutation changes nothing are dead weight."
        ),
        "passes": bool(n_dead == 0),
        "detail": (
            f"{n_dead} of {len(entries)} features are dead weight "
            f"(gross Sharpe drop <= {DEAD_FEATURE_TOL} after permutation); "
            f"most influential: {', '.join(e['feature'] for e in dropped[:3])}"
        ),
    }
