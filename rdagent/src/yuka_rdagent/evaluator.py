"""Turn an RD-Agent factor into a measured strategy.

The RD-Agent qlib scenario normally hands the factor values to **qlib**, trains
a LightGBM model on them and reads the metrics out of an mlflow recorder.
That path needs the qlib binary dataset, a multi-GB docker image and torch —
none of which exist here, and none of which would measure *our* strategy the
way the rest of this project measures it.

So we measure the factor with **the project's own harness**
(``src/yuka/backtest.py``):

1. the factor series is turned into a position signal (direction + confidence),
2. the signal is backtested with the project's honest execution model
   (positions formed at bar *t*, filled at bar *t+1*'s open, fee + slippage),
3. the in-sample / out-of-sample split uses the project's purge + embargo
   convention,
4. the information coefficient is computed against the forward 1-bar return,
5. the result is emitted as a ``pandas.Series`` keyed by metric names.

The metric names required by RD-Agent's feedback summarizer
(``rdagent/scenarios/qlib/developer/feedback.py::IMPORTANT_METRICS``) are
emitted verbatim, plus explicit ``1h.*`` aliases so nobody has to guess what
the ``1day.`` prefix means on hourly bars.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from . import ensure_repo_on_path

ensure_repo_on_path()

from yuka.backtest import run_backtest  # noqa: E402

PERIODS_PER_YEAR_1H = 365 * 24


def align_to_bars(factor: pd.Series, bars_index: pd.Index) -> pd.Series:
    """Align a factor series to the bars' index.

    The bars are UTC-aware; factor values come either from the HDF5 data
    folder (naive UTC) or from the LLM's ``result.h5`` (naive or aware).
    """
    f = pd.Series(factor)
    target = pd.DatetimeIndex(bars_index)
    src = pd.DatetimeIndex(f.index)
    if len(src) and len(target):
        if src.tz is None and target.tz is not None:
            src = src.tz_localize("UTC")
        elif src.tz is not None and target.tz is None:
            src = src.tz_convert("UTC").tz_localize(None)
        f = pd.Series(f.to_numpy(), index=src)
    return f.reindex(target)


# --------------------------------------------------------------------------
# signal construction
# --------------------------------------------------------------------------
def factor_to_signal(
    factor: pd.Series,
    mode: str = "sign",
    z_window: int | None = None,
    quantile: float = 0.2,
) -> pd.DataFrame:
    """Convert a factor value series into a ``side``/``conf`` signal frame.

    Parameters
    ----------
    factor:
        Series indexed like the bars.
    mode:
        * ``"sign"`` (default) — long when the factor is positive, short when
          negative.  This is the classic single-instrument factor test.
        * ``"quantile"`` — long the top ``quantile`` of the rolling window,
          short the bottom ``quantile``, flat in between.
    z_window:
        Look-back used to standardise the factor before taking the sign.  With
        ``None`` the factor is standardised over the whole in-sample window.
    quantile:
        Quantile width for ``mode="quantile"``.
    """
    f = pd.to_numeric(pd.Series(factor), errors="coerce").astype("float64")

    if z_window:
        mean = f.rolling(z_window, min_periods=max(2, z_window // 2)).mean()
        std = f.rolling(z_window, min_periods=max(2, z_window // 2)).std(ddof=0)
    else:
        mean = pd.Series(f.mean(), index=f.index)
        std = pd.Series(f.std(ddof=0), index=f.index)
    scale = std.where(std > 0)
    z = (f - mean) / scale

    if mode == "quantile":
        lo = f.rolling(z_window or 240, min_periods=max(2, (z_window or 240) // 2)).quantile(quantile)
        hi = f.rolling(z_window or 240, min_periods=max(2, (z_window or 240) // 2)).quantile(1 - quantile)
        side = pd.Series(np.where(f >= hi, 1.0, np.where(f <= lo, -1.0, 0.0)), index=f.index)
    else:
        side = pd.Series(np.sign(z.to_numpy()), index=f.index)

    side = side.where(np.isfinite(f), 0.0).fillna(0.0)
    conf = z.abs().clip(lower=0.0, upper=3.0) / 3.0
    conf = conf.where(side != 0, 0.0).fillna(0.0).clip(lower=1e-6, upper=1.0)
    return pd.DataFrame({"side": side.astype("float64"), "conf": conf.astype("float64")}, index=f.index)


# --------------------------------------------------------------------------
# information coefficient
# --------------------------------------------------------------------------
def information_coefficient(factor: pd.Series, bars: pd.DataFrame, horizon: int = 1) -> dict[str, float]:
    """Pearson / Spearman IC of the factor against the forward return."""
    f = pd.to_numeric(pd.Series(factor), errors="coerce").astype("float64")
    close = bars["close"].astype("float64")
    fwd = close.shift(-horizon) / close - 1.0
    df = pd.concat([f.rename("f"), fwd.rename("fwd")], axis=1).dropna()
    if len(df) < 30:
        return {"ic": float("nan"), "rank_ic": float("nan"), "ic_ir": float("nan"), "n": int(len(df))}
    ic = float(df["f"].corr(df["fwd"]))
    rank_ic = float(df["f"].corr(df["fwd"], method="spearman"))
    # IC information ratio: mean(IC)/std(IC) over rolling windows
    roll = df["f"].rolling(240, min_periods=60).corr(df["fwd"])
    ic_ir = float(roll.mean() / roll.std(ddof=0)) if roll.notna().sum() > 2 else float("nan")
    return {"ic": ic, "rank_ic": rank_ic, "ic_ir": ic_ir, "n": int(len(df))}


# --------------------------------------------------------------------------
# main entry point
# --------------------------------------------------------------------------
def split_windows(
    n: int, ratio: float = 0.7, purge_bars: int = 24, embargo_bars: int = 24
) -> tuple[int, int]:
    """Return ``(is_end, oos_start)`` bar positions honouring purge+embargo."""
    split_i = int(n * ratio)
    is_end = max(1, split_i - purge_bars)
    oos_start = min(n - 1, split_i + embargo_bars)
    return is_end, oos_start


def evaluate_factor_series(
    factor: pd.Series,
    bars: pd.DataFrame,
    cfg: dict[str, Any],
    *,
    label: str = "factor",
) -> dict[str, Any]:
    """Measure one factor series.  Returns metrics + a round-record skeleton."""
    costs = cfg.get("costs", {})
    fee_bps = float(costs.get("fee_bps", 5.0))
    slip_bps = float(costs.get("slippage_bps", 2.0))
    split_cfg = cfg.get("split", {})
    ratio = float(split_cfg.get("ratio", 0.7))
    purge = int(split_cfg.get("purge_bars", 24))
    embargo = int(split_cfg.get("embargo_bars", 24))
    sig_cfg = cfg.get("signal", {})

    factor = align_to_bars(pd.to_numeric(pd.Series(factor), errors="coerce").astype("float64"), bars.index)
    signal = factor_to_signal(
        factor,
        mode=str(sig_cfg.get("mode", "sign")),
        z_window=sig_cfg.get("z_window"),
        quantile=float(sig_cfg.get("quantile", 0.2)),
    )

    is_end, oos_start = split_windows(len(bars), ratio, purge, embargo)
    is_bars, is_sig = bars.iloc[:is_end], signal.iloc[:is_end]
    oos_bars, oos_sig = bars.iloc[oos_start:], signal.iloc[oos_start:]

    is_res = run_backtest(is_bars, is_sig, fee_bps=fee_bps, slippage_bps=slip_bps)
    oos_res = run_backtest(oos_bars, oos_sig, fee_bps=fee_bps, slippage_bps=slip_bps)
    full_res = run_backtest(bars, signal, fee_bps=fee_bps, slippage_bps=slip_bps)

    ic_all = information_coefficient(factor, bars)
    ic_is = information_coefficient(factor.iloc[:is_end], is_bars)
    ic_oos = information_coefficient(factor.iloc[oos_start:], oos_bars)

    m_net = oos_res["metrics"]
    m_gross = oos_res["metrics_gross"]

    metrics = pd.Series(dtype="float64", name="0")
    # --- names RD-Agent's feedback summarizer hard-codes -------------------
    metrics["IC"] = ic_is["ic"]
    metrics["1day.excess_return_with_cost.annualized_return"] = float(m_net["cagr"])
    metrics["1day.excess_return_with_cost.max_drawdown"] = float(m_net["max_drawdown"])
    # RD-Agent's *prompt* templates (scenarios.qlib.prompts:hypothesis_and_feedback,
    # last_hypothesis_and_feedback, sota_hypothesis_and_feedback) index the result
    # with the **without_cost** names, so a round-2+ hypothesis generation raises
    # jinja UndefinedError when they are missing.  Gross == without cost here.
    m_gross_oos = oos_res["metrics_gross"]
    metrics["1day.excess_return_without_cost.annualized_return"] = float(m_gross_oos["cagr"])
    metrics["1day.excess_return_without_cost.max_drawdown"] = float(m_gross_oos["max_drawdown"])
    # --- explicit 1h aliases + the rest of the picture ----------------------
    metrics["1h.net.annualized_return"] = float(m_net["cagr"])
    metrics["1h.net.sharpe"] = float(m_net["sharpe"])
    metrics["1h.net.max_drawdown"] = float(m_net["max_drawdown"])
    metrics["1h.net.total_return"] = float(m_net["total_return"])
    metrics["1h.net.vol"] = float(m_net["ann_vol"])
    metrics["1h.net.sortino"] = float(m_net["sortino"])
    metrics["1h.net.hit_rate"] = float(m_net["hit_rate"])
    metrics["1h.gross.sharpe"] = float(m_gross["sharpe"])
    metrics["1h.gross.annualized_return"] = float(m_gross["cagr"])
    metrics["1h.gross.max_drawdown"] = float(m_gross["max_drawdown"])
    metrics["1h.turnover_per_bar"] = float(oos_res["metrics"]["avg_turnover"])
    metrics["1h.n_trades"] = float(oos_res["n_trades"])
    metrics["IC_rank"] = ic_is["rank_ic"]
    metrics["IC_ir"] = ic_is["ic_ir"]
    metrics["IC_oos"] = ic_oos["ic"]
    metrics["IC_rank_oos"] = ic_oos["rank_ic"]
    metrics["IC_full"] = ic_all["ic"]
    metrics["IC_rank_full"] = ic_all["rank_ic"]

    oos_returns = oos_res["returns_net"].to_numpy(dtype="float64")
    subwindows = _subwindows(oos_bars, oos_sig, fee_bps, slip_bps, int(split_cfg.get("n_subwindows", 8)))

    record = {
        "label": label,
        "is_period": {
            "start": _iso(is_bars.index[0]),
            "end": _iso(is_bars.index[-1]),
        },
        "oos_period": {
            "start": _iso(oos_bars.index[0]),
            "end": _iso(oos_bars.index[-1]),
        },
        "n_bars_is": int(len(is_bars)),
        "n_bars_oos": int(len(oos_bars)),
        "purge_horizon_bars": purge,
        "embargo_horizon_bars": embargo,
        "purge_applied": True,
        "symbols": [str(cfg.get("symbol", ""))],
        "performance": {
            "sharpe_is_annual": float(is_res["metrics"]["sharpe"]),
            "sharpe_oos_annual": float(m_net["sharpe"]),
            "gross_sharpe_annual": float(m_gross["sharpe"]),
            "net_sharpe_annual": float(m_net["sharpe"]),
            "oos_skew": float(pd.Series(oos_returns).skew()),
            "oos_kurtosis_excess": float(pd.Series(oos_returns).kurt()),
            "wins_oos": int((pd.Series(oos_returns) > 0).sum()),
            "turnover_per_bar": float(oos_res["metrics"]["avg_turnover"]),
            "cost_sensitivity": [
                {
                    "cost_multiple": m,
                    "net_sharpe": float(
                        run_backtest(
                            oos_bars, oos_sig,
                            fee_bps=fee_bps * m, slippage_bps=slip_bps * m,
                        )["metrics"]["sharpe"]
                    ),
                }
                for m in (0.5, 1.0, 1.5, 2.0, 3.0)
            ],
            "subwindows": subwindows,
        },
        "oos_returns": [float(x) for x in oos_returns],
        "factor_stats": {
            "n_valid": int(factor.notna().sum()),
            "coverage": float(factor.notna().mean()),
            "mean": float(factor.mean(skipna=True)),
            "std": float(factor.std(ddof=0, skipna=True)),
            "n_unique": int(factor.nunique(dropna=True)),
        },
    }
    return {"metrics": metrics, "record": record, "signal": signal}


def _subwindows(oos_bars, oos_sig, fee_bps, slip_bps, n_sub) -> list[dict[str, Any]]:
    n = len(oos_bars)
    if n < 4 * n_sub:
        n_sub = max(2, n // 10)
    edges = np.linspace(0, n, n_sub + 1).astype(int)
    out = []
    for k in range(n_sub):
        a, b = edges[k], edges[k + 1]
        if b - a < 10:
            continue
        res = run_backtest(
            oos_bars.iloc[a:b], oos_sig.iloc[a:b], fee_bps=fee_bps, slippage_bps=slip_bps
        )
        out.append(
            {
                "label": f"OOS-{k + 1}",
                "net_return": float(res["metrics"]["total_return"]),
                "sharpe": float(res["metrics"]["sharpe"]),
            }
        )
    return out


def _iso(ts) -> str:
    return pd.Timestamp(ts).isoformat().replace("+00:00", "Z")


def finite_or_none(x: Any) -> Any:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None
