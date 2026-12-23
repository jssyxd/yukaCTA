#!/usr/bin/env python3
"""Run a crypto CTA signal through a qlib experiment + backtest.

Pipeline
--------
1.  ``qlib.init()`` on our 60-minute binary dataset (``--qlib-data``).
2.  Load a signal file (CSV / parquet) into qlib's native signal format: a
    ``(instrument, datetime)`` MultiIndex Series -- exactly what qlib's
    ``SignalRecord`` stores as ``pred.pkl``.
3.  Register everything in a qlib ``Recorder`` (mlflow-backed):
    ``pred.pkl``, ``label.pkl`` (forward return), ``signal_meta.json`` and, at
    the end, ``summary.json``.
4.  Backtest the signal **twice**:
      * ``cta``  -- our own intraday CTA engine (long/flat/short, flat fee +
        flat slippage, fill at the next bar's open).  This is the number we
        trust, because qlib's account cannot hold a short position.
      * ``qlib`` -- qlib's own ``SimulatorExecutor`` on the *long-only
        projection* of the signal, with qlib's cost config
        (open_cost / close_cost / min_cost).  This is the cross-check.
    The two engines are compared on the same long-only projection and the
    agreement is written into the summary (``cross_check``).
5.  Write a stable-schema summary JSON (``--out/<exp_name>.json``) that
    ``compare_rounds.py`` can diff across optimisation rounds.  The summary
    also carries a ``round_record`` block that follows the shared
    ``yuka.credal.round-record`` field names used by ``tools/build_round_record.py``.

Usage
-----
    /home/da/.cache/venvs/qlib/bin/python qlib_workflow/run_workflow.py \
        --exp-name round0_baseline \
        --signal qlib_workflow/signals/port_btcusdt_marginalize.csv \
        --symbols BTCUSDT \
        --cost-bps 5 --slippage-bps 2

Run it with the qlib venv, not the project venv (see qlib_workflow/README.md).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

warnings.filterwarnings("ignore")

# qlib reads QLIB_MLFLOW_URI at import time -> set it before importing qlib.
_REPO_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_RECORDS = _REPO_ROOT / "qlib_workflow" / "records"
_DEFAULT_SUMMARIES = _REPO_ROOT / "qlib_workflow" / "summaries"
os.environ.setdefault("QLIB_MLFLOW_URI", "file:" + str(_DEFAULT_RECORDS))
# mlflow >= 3 refuses the local-file tracking backend unless this is set.
# qlib's Recorder is mlflow-backed, and the file backend keeps every artefact
# inside our own records/ directory (a sqlite backend would scatter them into
# ./mlruns instead).
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

FREQ = "60min"  # qlib has no "1h"; 60-minute bars are "60min"
BARS_PER_YEAR = 24 * 365  # crypto trades 24/7
COST_MULTIPLES = (0.5, 1.0, 2.0, 5.0)


def log(msg: str) -> None:
    print(f"[run_workflow] {msg}", flush=True)


# --------------------------------------------------------------------------- #
# config / signal loading
# --------------------------------------------------------------------------- #
def load_config(path: Optional[str]) -> dict:
    if not path:
        return {}
    p = Path(path)
    if not p.exists():
        log(f"config {p} not found -> using defaults")
        return {}
    with p.open() as f:
        return yaml.safe_load(f) or {}


def _to_datetime_index(df: pd.DataFrame) -> pd.DataFrame:
    idx = df.index
    if isinstance(idx, pd.DatetimeIndex):
        out = df.copy()
        out.index = idx.tz_convert(None) if idx.tz is not None else idx
        return out
    for col in ("datetime", "timestamp", "time", "date", "bar_time"):
        if col in df.columns:
            out = df.copy()
            parsed = pd.to_datetime(out[col], utc=True)
            if parsed.dt.tz is not None:
                parsed = parsed.dt.tz_convert(None)
            out = out.drop(columns=[col])
            out.index = pd.DatetimeIndex(parsed.to_numpy())
            return out
    raise ValueError("signal file: no datetime index and no datetime column")


def load_signal(path: str) -> Tuple[pd.Series, pd.Series, dict]:
    """Load a signal file.

    Accepted layouts
    ----------------
    * long  : columns ``datetime``, ``symbol`` (or ``instrument``), ``side`` and
              optionally ``conf``  -> one row per (time, symbol)
    * wide  : datetime index, one column per symbol, values = side
    * single: columns ``datetime``, ``side`` (+ optional ``conf``) for one symbol

    Returns ``(side, conf, meta)``; ``side``/``conf`` are Series with a
    ``(instrument, datetime)`` MultiIndex.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(p)
    if p.suffix.lower() in (".parquet", ".pq"):
        raw = pd.read_parquet(p)
    else:
        raw = pd.read_csv(p)
    raw = _to_datetime_index(raw)

    symbol_col = next((c for c in ("symbol", "instrument", "ticker", "inst") if c in raw.columns), None)
    side_col = next((c for c in ("side", "signal", "position", "dir", "direction") if c in raw.columns), None)
    conf_col = next((c for c in ("conf", "confidence", "score", "strength") if c in raw.columns), None)

    if symbol_col and side_col:
        sides = pd.to_numeric(raw[side_col], errors="coerce")
        confs = (
            pd.to_numeric(raw[conf_col], errors="coerce")
            if conf_col
            else pd.Series(np.ones(len(raw)), index=raw.index)
        )
        idx = pd.MultiIndex.from_arrays(
            [raw[symbol_col].astype(str).to_numpy(), raw.index.to_numpy()],
            names=["instrument", "datetime"],
        )
        side = pd.Series(sides.to_numpy(), index=idx, name="side")
        conf = pd.Series(confs.to_numpy(), index=idx, name="conf")
        return side, conf, {"layout": "long", "symbols": sorted(raw[symbol_col].astype(str).unique().tolist())}

    if side_col:  # single symbol, wide frame
        sides = pd.to_numeric(raw[side_col], errors="coerce")
        confs = (
            pd.to_numeric(raw[conf_col], errors="coerce")
            if conf_col
            else pd.Series(np.ones(len(raw)), index=raw.index)
        )
        symbol = raw.attrs.get("symbol") or p.stem.upper()
        idx = pd.MultiIndex.from_arrays(
            [[symbol] * len(raw), raw.index.to_numpy()], names=["instrument", "datetime"]
        )
        side = pd.Series(sides.to_numpy(), index=idx, name="side")
        conf = pd.Series(confs.to_numpy(), index=idx, name="conf")
        return side, conf, {"layout": "single", "symbols": [symbol]}

    side = raw.apply(pd.to_numeric, errors="coerce")
    idx = pd.MultiIndex.from_arrays(
        [side.columns.to_numpy(), np.repeat(side.index.to_numpy(), len(side.columns))],
        names=["instrument", "datetime"],
    )
    side = pd.Series(side.to_numpy().ravel(), index=idx, name="side")
    conf = pd.Series(np.ones(len(side)), index=side.index, name="conf")
    return side, conf, {"layout": "wide", "symbols": [str(c) for c in raw.columns]}


# --------------------------------------------------------------------------- #
# metrics
# --------------------------------------------------------------------------- #
def compute_metrics(
    equity: pd.Series,
    returns: pd.Series,
    position: pd.Series,
    traded_notional: pd.Series,
    costs: pd.Series,
    bars_per_year: int = BARS_PER_YEAR,
) -> dict:
    """Net-of-cost metrics; the same schema is used for our engine and for qlib."""
    equity = equity.dropna()
    returns = returns.dropna()
    if len(equity) < 2:
        return {}
    total_return = float(equity.iloc[-1] / equity.iloc[0] - 1.0)
    years = max(len(equity) / bars_per_year, 1e-12)
    cagr = float((equity.iloc[-1] / equity.iloc[0]) ** (1.0 / years) - 1.0)
    std = float(returns.std(ddof=1)) if len(returns) > 1 else 0.0
    sharpe = float(returns.mean() / std * math.sqrt(bars_per_year)) if std > 0 else float("nan")
    downside = returns[returns < 0]
    dstd = float(downside.std(ddof=1)) if len(downside) > 1 else 0.0
    sortino = float(returns.mean() / dstd * math.sqrt(bars_per_year)) if dstd > 0 else float("nan")
    drawdown = equity / equity.cummax() - 1.0
    active = position.abs() > 0
    pos_sum = float(returns[active & (returns > 0)].sum())
    neg_sum = float(-returns[active & (returns < 0)].sum())
    return {
        "total_return": total_return,
        "cagr": cagr,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_drawdown": float(drawdown.min()),
        "volatility_annual": float(returns.std(ddof=1) * math.sqrt(bars_per_year)) if len(returns) > 1 else 0.0,
        "turnover": float(traded_notional.fillna(0).abs().sum() / max(equity.mean(), 1e-12)),
        "turnover_per_bar": float(
            traded_notional.fillna(0).abs().sum() / max(equity.mean() * len(equity), 1e-12)
        ),
        "n_trades": int((traded_notional.fillna(0) > 0).sum()),
        "hit_rate": float((returns[active] > 0).mean()) if active.any() else float("nan"),
        "profit_factor": float(pos_sum / neg_sum) if neg_sum > 0 else float("inf"),
        "exposure": float(active.mean()),
        "total_cost": float(costs.fillna(0).sum()),
        "bars": int(len(equity)),
        "years": years,
    }


def segment_metrics(frame: pd.DataFrame, lo: int, hi: int) -> dict:
    """Metrics on the bar range [lo, hi) of an engine frame.

    The first bar of a segment carries no return (it would straddle the
    boundary), so it is dropped.
    """
    seg = frame.iloc[lo:hi]
    if len(seg) < 3:
        return {}
    return compute_metrics(
        equity=seg["equity"],
        returns=seg["ret"].iloc[1:],
        position=seg["w"],
        traded_notional=seg["traded"],
        costs=seg["cost"],
    )


def sub_window_profit_fraction(returns: pd.Series, n_windows: int = 10) -> float:
    if len(returns) < n_windows * 2:
        return float("nan")
    chunks = np.array_split(returns.to_numpy(), n_windows)
    wins = [float(np.prod(1.0 + c) - 1.0) for c in chunks if len(c)]
    return float(np.mean([w > 0 for w in wins]))


def timeseries_ic(side: pd.Series, fwd_ret: pd.Series) -> float:
    """Pearson correlation between the signal and the forward return (time series).

    qlib's ``SigAnaRecord`` computes a *cross-sectional* IC (correlation across
    instruments on the same date); for a single-instrument time-series strategy
    that statistic is undefined, so we compute the time-series version instead
    and keep qlib's number in the summary for reference.
    """
    df = pd.concat([side.rename("side"), fwd_ret.rename("fwd")], axis=1).dropna()
    if len(df) < 3 or df["side"].std() == 0 or df["fwd"].std() == 0:
        return float("nan")
    return float(df["side"].corr(df["fwd"]))


# --------------------------------------------------------------------------- #
# our CTA engine
# --------------------------------------------------------------------------- #
def run_cta_engine(
    open_px: pd.Series,
    close_px: pd.Series,
    side: pd.Series,
    risk_degree: float,
    fee_rate: float,
    slip_rate: float,
) -> dict:
    """Intraday CTA P&L: position formed on bar t, filled at bar t+1's open.

    * target notional weight w_t in [-1, 1] (the side, optionally scaled by conf)
    * a change of w between consecutive bars is traded at the next bar's open
    * cost = (fee + slippage) * |traded notional|, slippage always adverse
    * equity is marked to market at every bar close
    """
    df = pd.DataFrame({"open": open_px, "close": close_px}).dropna()
    w = (side.reindex(df.index).fillna(0.0) * risk_degree).clip(-1.0, 1.0)

    cash = 1.0  # normalised equity
    qty = 0.0
    rows = []
    closes = df["close"].to_numpy()
    opens = df["open"].to_numpy()
    ws = w.to_numpy()
    for i in range(len(df)):
        if i == 0:
            rows.append((1.0, 0.0, 0.0, 0.0, 0.0, 0.0))
            continue
        target_w = float(ws[i - 1])  # signal of the previous (completed) bar
        fill_px = float(opens[i])
        equity_before = cash + qty * float(closes[i - 1])
        target_notional = target_w * equity_before
        trade_notional = target_notional - qty * fill_px
        cost = (fee_rate + slip_rate) * abs(trade_notional)
        qty = target_notional / fill_px
        cash = cash - trade_notional - cost
        equity = cash + qty * float(closes[i])
        rows.append((equity, qty, float(target_w), float(trade_notional), float(cost), 0.0))
    out = pd.DataFrame(
        rows, columns=["equity", "qty", "w", "traded", "cost", "_"], index=df.index
    )
    out["ret"] = out["equity"].pct_change().fillna(0.0)
    return {
        "equity": out["equity"],
        "returns": out["ret"],
        "position": out["w"],
        "traded": out["traded"],
        "cost": out["cost"],
        "frame": out,
    }


# --------------------------------------------------------------------------- #
# qlib native backtest (long-only projection)
# --------------------------------------------------------------------------- #
def run_qlib_backtest(
    symbol: str,
    signal_series: pd.Series,
    start_time: pd.Timestamp,
    end_time: pd.Timestamp,
    fee_rate: float,
    risk_degree: float,
    init_cash: float = 1_000_000.0,
) -> dict:
    """Run qlib's own SimulatorExecutor on the long-only projection of the signal."""
    from qlib.backtest.account import Account
    from qlib.backtest.backtest import backtest_loop
    from qlib.backtest.exchange import Exchange
    from qlib.backtest.executor import SimulatorExecutor
    from qlib.backtest.utils import CommonInfrastructure
    from qlib.contrib.strategy.signal_strategy import WeightStrategyBase

    class _LongOnlyWeightStrategy(WeightStrategyBase):
        """qlib's account cannot hold a short position (qlib/backtest/position.py
        raises when a sell would take the position below zero), so the native
        backtest can only express the long/flat part of the CTA."""

        def __init__(self, instrument: str, **kwargs):
            super().__init__(**kwargs)
            self.instrument = instrument

        def generate_target_weight_position(self, score, current, trade_start_time, trade_end_time):
            val = 0.0
            if score is not None and len(score) and self.instrument in score.index:
                val = float(score[self.instrument])
            return {self.instrument: float(np.clip(val, 0.0, 1.0))}

    exchange = Exchange(
        freq=FREQ,
        deal_price="$open",   # fill at the bar's open -> same timing as our engine
        open_cost=fee_rate,
        close_cost=fee_rate,
        min_cost=0.0,
        impact_cost=0.0,      # qlib's impact model is quadratic, not a flat slippage
        limit_threshold=None,
        volume_threshold=None,
        codes=[symbol],
        trade_unit=None,  # crypto trades in fractional units; qlib rounds to whole units by default
    )
    account = Account(init_cash=init_cash, freq=FREQ, benchmark_config={"benchmark": symbol})
    common_infra = CommonInfrastructure(trade_account=account, trade_exchange=exchange)
    executor = SimulatorExecutor(
        time_per_step=FREQ,
        generate_portfolio_metrics=True,
        common_infra=common_infra,
        trade_exchange=exchange,
        indicator_config={"show_indicator": False},
    )
    strategy = _LongOnlyWeightStrategy(
        instrument=symbol,
        signal=signal_series,
        risk_degree=risk_degree,
        trade_exchange=exchange,
        common_infra=common_infra,
    )
    portfolio_dict, indicator_dict = backtest_loop(start_time, end_time, strategy, executor)
    report, positions = portfolio_dict[FREQ]
    return {"report": report, "positions": positions, "indicator": indicator_dict[FREQ][0]}


def metrics_from_qlib_report(report: pd.DataFrame) -> dict:
    """Recompute our metric schema from qlib's own report frame."""
    return compute_metrics(
        equity=report["account"].astype(float),
        returns=report["return"].astype(float),
        position=pd.Series(0.0, index=report.index),
        traded_notional=report.get("turnover", pd.Series(0.0, index=report.index)),
        costs=report.get("cost", pd.Series(0.0, index=report.index)),
    )


# --------------------------------------------------------------------------- #
# one round
# --------------------------------------------------------------------------- #
def run_round(
    *,
    args,
    R,
    D,
    qlib_data: str,
    side: pd.Series,
    conf: pd.Series,
    sig_meta: dict,
    symbols: List[str],
    feats: pd.DataFrame,
    fwd: pd.Series,
    fee_rate: float,
    slip_rate: float,
) -> Optional[dict]:
    pred = side.rename("score").to_frame()
    label = fwd.rename("label").to_frame()

    results: Dict[str, dict] = {}
    qlib_ic: Dict[str, object] = {
        "ic": None,
        "icir": None,
        "note": "qlib SigAnaRecord computes a cross-sectional IC; with a single instrument it is undefined",
    }

    # ``R.start`` is a context manager that yields the *experiment*; the
    # recorder is reachable through ``R.get_recorder()``.
    with R.start(experiment_name=args.exp_name, recorder_name="run"):
        recorder = R.get_recorder()
        R.save_objects(
            **{
                "pred.pkl": pred,
                "label.pkl": label,
                "signal_meta.json": {
                    **sig_meta,
                    "signal_file": str(Path(args.signal).resolve()),
                    "position_mode": args.position_mode,
                    "symbols": symbols,
                },
            }
        )
        log(f"recorder: {recorder.uri}")

        try:
            from qlib.contrib.evaluate import calc_ic

            ic, ric = calc_ic(pred["score"], label["label"])
            qlib_ic = {
                "ic": float(ic.mean()),
                "icir": float(ic.mean() / ic.std()) if ic.std() else None,
                "note": "qlib cross-sectional IC (undefined for a single instrument)",
            }
        except Exception as exc:  # noqa: BLE001 - the statistic is simply not defined here
            qlib_ic["error"] = str(exc)[:200]

        for symbol in symbols:
            sub_side = side.xs(symbol, level="instrument")
            sub_conf = conf.xs(symbol, level="instrument")
            if args.position_mode == "conf":
                sub_side = sub_side * sub_conf
            px = feats.xs(symbol, level="instrument")
            px = px[~px.index.duplicated(keep="last")].sort_index()
            if args.start:
                px = px[px.index >= pd.Timestamp(args.start)]
            if args.end:
                px = px[px.index <= pd.Timestamp(args.end)]
            if args.max_bars and len(px) > args.max_bars:
                px = px.iloc[-args.max_bars:]
            if len(px) < 5:
                log(f"  {symbol}: not enough bars -> skipped")
                continue

            sig = pd.Series(sub_side.reindex(px.index).fillna(0.0).to_numpy(), index=px.index)
            sig_ml = pd.Series(
                sig.to_numpy(),
                index=pd.MultiIndex.from_arrays(
                    [[symbol] * len(sig), sig.index.to_numpy()], names=["instrument", "datetime"]
                ),
            )

            # --- our CTA engine (long / flat / short) -----------------------
            cta = run_cta_engine(
                open_px=px["$open"],
                close_px=px["$close"],
                side=sig,
                risk_degree=args.risk_degree,
                fee_rate=fee_rate,
                slip_rate=slip_rate,
            )
            cta_metrics = compute_metrics(
                equity=cta["equity"] * args.init_cash,
                returns=cta["returns"],
                position=cta["position"],
                traded_notional=cta["traded"] * args.init_cash,
                costs=cta["cost"] * args.init_cash,
            )
            cta_metrics["sub_window_profit_fraction"] = sub_window_profit_fraction(cta["returns"])
            cta_metrics["ts_ic"] = timeseries_ic(
                sig, pd.Series(fwd.xs(symbol, level="instrument").reindex(px.index).to_numpy(), index=px.index)
            )
            # gross (no cost) version of the same run
            cta_gross = run_cta_engine(
                open_px=px["$open"],
                close_px=px["$close"],
                side=sig,
                risk_degree=args.risk_degree,
                fee_rate=0.0,
                slip_rate=0.0,
            )
            gross_metrics = compute_metrics(
                equity=cta_gross["equity"] * args.init_cash,
                returns=cta_gross["returns"],
                position=cta_gross["position"],
                traded_notional=cta_gross["traded"] * args.init_cash,
                costs=cta_gross["cost"] * args.init_cash,
            )
            results[symbol] = {"cta": cta_metrics, "cta_gross": gross_metrics}

            # --- chronological in-sample / out-of-sample split ---------------
            n_bars = len(cta["frame"])
            k = int(n_bars * args.split_ratio)
            is_m = segment_metrics(cta["frame"], 0, k)
            oos_m = segment_metrics(cta["frame"], k, n_bars)
            results[symbol]["is"] = is_m
            results[symbol]["oos"] = oos_m
            results[symbol]["split"] = {
                "split_ratio": args.split_ratio,
                "is_bars": int(k),
                "oos_bars": int(n_bars - k),
                "is_start": str(cta["frame"].index[0]),
                "is_end": str(cta["frame"].index[max(k - 1, 0)]),
                "oos_start": str(cta["frame"].index[min(k, n_bars - 1)]),
                "oos_end": str(cta["frame"].index[-1]),
            }

            # --- cost sensitivity (our engine is fast) ----------------------
            cost_sensitivity = {}
            for mult in COST_MULTIPLES:
                run = run_cta_engine(
                    open_px=px["$open"],
                    close_px=px["$close"],
                    side=sig,
                    risk_degree=args.risk_degree,
                    fee_rate=fee_rate * mult,
                    slip_rate=slip_rate * mult,
                )
                m = compute_metrics(
                    equity=run["equity"] * args.init_cash,
                    returns=run["returns"],
                    position=run["position"],
                    traded_notional=run["traded"] * args.init_cash,
                    costs=run["cost"] * args.init_cash,
                )
                cost_sensitivity[str(mult)] = m.get("sharpe", float("nan"))
            results[symbol]["cost_sensitivity"] = cost_sensitivity

            # --- qlib native backtest on the long-only projection ------------
            if not args.skip_qlib_backtest:
                long_only = pd.Series(
                    np.where(sig.to_numpy() > 0, 1.0, 0.0),
                    index=pd.MultiIndex.from_arrays(
                        [[symbol] * len(sig), sig.index.to_numpy()], names=["instrument", "datetime"]
                    ),
                )
                qb = run_qlib_backtest(
                    symbol=symbol,
                    signal_series=long_only,
                    start_time=px.index[0],
                    end_time=px.index[-1],
                    fee_rate=fee_rate,
                    risk_degree=args.risk_degree,
                    init_cash=args.init_cash,
                )
                results[symbol]["qlib"] = metrics_from_qlib_report(qb["report"])

                lo_cta = run_cta_engine(
                    open_px=px["$open"],
                    close_px=px["$close"],
                    side=pd.Series(long_only.to_numpy(), index=px.index),
                    risk_degree=args.risk_degree,
                    fee_rate=fee_rate,
                    slip_rate=0.0,
                )
                our_total = float(lo_cta["equity"].iloc[-1] / lo_cta["equity"].iloc[0] - 1.0)
                qlib_total = float(qb["report"]["account"].iloc[-1] / qb["report"]["account"].iloc[0] - 1.0)
                results[symbol]["cross_check"] = {
                    "our_engine_long_only_total_return": our_total,
                    "qlib_native_long_only_total_return": qlib_total,
                    "abs_diff": abs(our_total - qlib_total),
                    "rel_diff": abs(our_total - qlib_total) / max(abs(qlib_total), 1e-12),
                    "note": "qlib native backtest is long-only (qlib cannot hold short positions); "
                    "both engines use the same fill (next bar open) and the same flat fee",
                }
                log(
                    f"  {symbol}: cta_net={cta_metrics['total_return']:+.4%} "
                    f"cta_gross={gross_metrics['total_return']:+.4%} "
                    f"qlib_long_only={qlib_total:+.4%} ours_long_only={our_total:+.4%}"
                )
            else:
                log(f"  {symbol}: cta_net={cta_metrics['total_return']:+.4%} "
                    f"cta_gross={gross_metrics['total_return']:+.4%}")

        if not results:
            log("ERROR: nothing was backtested")
            return None

        def _agg(engine: str) -> dict:
            keys: set = set()
            for v in results.values():
                keys |= set(v.get(engine, {}).keys())
            agg = {}
            for k in sorted(keys):
                vals = [
                    v[engine][k]
                    for v in results.values()
                    if engine in v and k in v[engine]
                ]
                vals = [
                    v for v in vals
                    if v is not None and not (isinstance(v, float) and math.isnan(v))
                ]
                agg[k] = float(np.mean(vals)) if vals else float("nan")
            return agg

        cta_agg = _agg("cta")
        gross_agg = _agg("cta_gross")
        is_agg = _agg("is")
        oos_agg = _agg("oos")
        px_start = min(feats.xs(s, level="instrument").index[0] for s in results)
        px_end = max(feats.xs(s, level="instrument").index[-1] for s in results)
        cost_sens = results[symbols[0]].get("cost_sensitivity", {}) if results else {}
        split_info = results[symbols[0]].get("split", {}) if results else {}

        summary = {
            "schema_version": 1,
            "exp_name": args.exp_name,
            "created_utc": pd.Timestamp.utcnow().isoformat(),
            "signal": {
                "file": str(Path(args.signal).resolve()),
                "layout": sig_meta["layout"],
                "symbols": symbols,
                "position_mode": args.position_mode,
                "rows": int(len(side)),
            },
            "dataset": {
                "qlib_data": qlib_data,
                "freq": FREQ,
                "symbol": symbols[0] if len(symbols) == 1 else symbols,
                "timeframe": "1h",
                "start": str(px_start),
                "end": str(px_end),
            },
            "costs": {
                "fee_bps": args.cost_bps,
                "slippage_bps": args.slippage_bps,
                "base_cost_multiple": 1.0,
                "cost_sensitivity": cost_sens,
                "qlib_open_cost": fee_rate,
                "qlib_close_cost": fee_rate,
                "qlib_min_cost": 0.0,
                "qlib_impact_cost": 0.0,
            },
            "config": {
                "init_cash": args.init_cash,
                "risk_degree": args.risk_degree,
                "recorder": recorder.uri,
                "iteration": args.iteration,
                "n_trials_so_far": args.n_trials,
            },
            "metrics": {
                "gross_sharpe": gross_agg.get("sharpe", float("nan")),
                "net_sharpe": cta_agg.get("sharpe", float("nan")),
                "max_drawdown": cta_agg.get("max_drawdown", float("nan")),
                "turnover": cta_agg.get("turnover", float("nan")),
                "turnover_per_bar": cta_agg.get("turnover_per_bar", float("nan")),
                "net_sharpe_is": is_agg.get("sharpe", float("nan")),
                "net_sharpe_oos": oos_agg.get("sharpe", float("nan")),
                "total_return_is": is_agg.get("total_return", float("nan")),
                "total_return_oos": oos_agg.get("total_return", float("nan")),
                "n_trades": int(sum(v["cta"]["n_trades"] for v in results.values())),
                "hit_rate": cta_agg.get("hit_rate", float("nan")),
                "cagr": cta_agg.get("cagr", float("nan")),
                "total_return": cta_agg.get("total_return", float("nan")),
                "gross_total_return": gross_agg.get("total_return", float("nan")),
                "exposure": cta_agg.get("exposure", float("nan")),
                "profit_factor": cta_agg.get("profit_factor", float("nan")),
                "sortino": cta_agg.get("sortino", float("nan")),
                "volatility_annual": cta_agg.get("volatility_annual", float("nan")),
                "sub_window_profit_fraction": cta_agg.get("sub_window_profit_fraction", float("nan")),
                "ts_ic": cta_agg.get("ts_ic", float("nan")),
                "qlib_cross_sectional_ic": qlib_ic.get("ic"),
                "qlib_cross_sectional_icir": qlib_ic.get("icir"),
            },
            "per_symbol": results,
            "engine_notes": {
                "cta": "our intraday engine: signal on completed bar t, fill at bar t+1 open, "
                "flat fee + flat slippage on traded notional, long/flat/short",
                "qlib": "qlib SimulatorExecutor on the long-only projection (qlib accounts cannot "
                "hold short positions), deal_price=$open, open_cost/close_cost/min_cost",
                "qlib_sig_ana": qlib_ic.get("note"),
            },
            # field names follow the shared round-record contract
            # (see docs/PLAN.md and tools/build_round_record.py)
            "round_record": {
                "iteration": args.iteration,
                "strategy_id": args.exp_name,
                "dataset": {
                    "symbol": symbols[0] if len(symbols) == 1 else symbols,
                    "timeframe": "1h",
                    "start": str(px_start),
                    "end": str(px_end),
                },
                "windows": {
                    "train_start": split_info.get("is_start"),
                    "train_end": split_info.get("is_end"),
                    "test_start": split_info.get("oos_start"),
                    "test_end": split_info.get("oos_end"),
                    "purge_bars": None,
                    "embargo_bars": None,
                },
                "metrics": {
                    "gross_sharpe": gross_agg.get("sharpe", float("nan")),
                    "net_sharpe": cta_agg.get("sharpe", float("nan")),
                    "max_drawdown": cta_agg.get("max_drawdown", float("nan")),
                    "turnover": cta_agg.get("turnover", float("nan")),
                    "turnover_per_bar": cta_agg.get("turnover_per_bar", float("nan")),
                    "n_trades": int(sum(v["cta"]["n_trades"] for v in results.values())),
                    "hit_rate": cta_agg.get("hit_rate", float("nan")),
                    "cagr": cta_agg.get("cagr", float("nan")),
                },
                "costs": {
                    "fee_bps": args.cost_bps,
                    "slippage_bps": args.slippage_bps,
                    "base_cost_multiple": 1.0,
                    "cost_sensitivity": cost_sens,
                },
                "sub_window_profit_fraction": cta_agg.get("sub_window_profit_fraction", float("nan")),
                "n_trials_so_far": args.n_trials,
                "improved_incumbent": False,
                "incumbent_metrics": {},
                "source": "qlib_workflow/run_workflow.py",
            },
        }

        R.log_metrics(**{k: float(v) for k, v in summary["metrics"].items()
                         if isinstance(v, (int, float)) and not math.isnan(float(v))})
        out_dir = Path(args.out).expanduser()
        out_dir.mkdir(parents=True, exist_ok=True)
        summary_path = out_dir / f"{args.exp_name}.json"
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str))
        R.save_objects(**{"summary.json": json.loads(json.dumps(summary, default=str))})
        log(f"summary -> {summary_path}")
    return summary


# --------------------------------------------------------------------------- #
def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp-name", required=True, help="experiment / round name")
    ap.add_argument("--signal", required=True, help="signal file (csv or parquet)")
    ap.add_argument("--symbols", default="", help="comma separated symbol filter")
    ap.add_argument("--cost-bps", type=float, default=5.0, help="trading fee in bps (per side)")
    ap.add_argument("--slippage-bps", type=float, default=2.0, help="slippage in bps (per side, adverse)")
    ap.add_argument("--qlib-data", default=os.path.expanduser("~/.qlib/qlib_data/crypto_1h"))
    ap.add_argument("--config", default=str(_REPO_ROOT / "qlib_workflow" / "config.yaml"))
    ap.add_argument("--out", default=str(_DEFAULT_SUMMARIES), help="directory for the round summary JSON")
    ap.add_argument("--records", default=str(_DEFAULT_RECORDS), help="directory for qlib recorder runs")
    ap.add_argument("--start", default="", help="backtest start (inclusive)")
    ap.add_argument("--end", default="", help="backtest end (inclusive)")
    ap.add_argument("--init-cash", type=float, default=1_000_000.0)
    ap.add_argument("--risk-degree", type=float, default=0.99,
                    help="fraction of equity deployed (qlib needs < 1.0 or the cost has no room)")
    ap.add_argument("--position-mode", choices=["binary", "conf"], default="binary",
                    help="binary: w = side; conf: w = side * conf")
    ap.add_argument("--skip-qlib-backtest", action="store_true",
                    help="skip qlib's native backtest (it is the slow part)")
    ap.add_argument("--max-bars", type=int, default=0,
                    help="only backtest the last N bars (0 = all)")
    ap.add_argument("--split-ratio", type=float, default=0.7,
                    help="fraction of the window used as in-sample (the rest is out-of-sample)")
    ap.add_argument("--iteration", type=int, default=0, help="optimisation-round index")
    ap.add_argument("--n-trials", type=int, default=0, help="number of hypotheses tried so far")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    qcfg = dict(cfg.get("qlib_config", {}))
    region = qcfg.pop("region", "us")
    qcfg.pop("provider_uri", None)
    for key in ("expression_cache", "dataset_cache", "redis", "auto_mount"):
        qcfg.pop(key, None)

    records_dir = Path(args.records).expanduser()
    records_dir.mkdir(parents=True, exist_ok=True)
    os.environ["QLIB_MLFLOW_URI"] = "file:" + str(records_dir)

    import qlib
    from qlib.data import D
    from qlib.workflow import R

    qlib_data = str(Path(args.qlib_data).expanduser())
    if not Path(qlib_data).exists():
        log(f"ERROR: qlib dataset {qlib_data} not found -> run dump_crypto_data.py first")
        return 2
    qlib.init(provider_uri=qlib_data, region=region, expression_cache=None, dataset_cache=None, **qcfg)
    log(f"qlib initialised on {qlib_data} (freq={FREQ})")

    side, conf, sig_meta = load_signal(args.signal)
    if args.symbols:
        keep = [s.strip() for s in args.symbols.split(",") if s.strip()]
        side = side[side.index.get_level_values("instrument").isin(keep)]
        conf = conf[conf.index.get_level_values("instrument").isin(keep)]
    if len(side) == 0:
        log("ERROR: empty signal after filtering")
        return 2
    symbols = sorted(set(side.index.get_level_values("instrument")))
    log(f"signal: {len(side)} rows, symbols={symbols}, layout={sig_meta['layout']}")

    feats = D.features(symbols, ["$open", "$close", "$volume"], freq=FREQ)
    if len(feats) == 0:
        log("ERROR: no price data in the qlib dataset for these symbols")
        return 2
    feats = feats.reset_index()
    feats["instrument"] = feats["instrument"].astype(str)
    feats = feats.set_index(["instrument", "datetime"]).sort_index()
    fwd = feats["$close"].groupby(level="instrument").pct_change().shift(-1)

    summary = run_round(
        args=args,
        R=R,
        D=D,
        qlib_data=qlib_data,
        side=side,
        conf=conf,
        sig_meta=sig_meta,
        symbols=symbols,
        feats=feats,
        fwd=fwd,
        fee_rate=args.cost_bps / 1e4,
        slip_rate=args.slippage_bps / 1e4,
    )
    if summary is None:
        return 2

    print()
    print(f"=== {args.exp_name} ===")
    for k, v in summary["metrics"].items():
        print(f"  {k:32s} {v}")
    print()
    for sym, v in summary["per_symbol"].items():
        cc = v.get("cross_check")
        if cc:
            print(
                f"  cross-check {sym}: ours(long-only)={cc['our_engine_long_only_total_return']:+.6f} "
                f"qlib={cc['qlib_native_long_only_total_return']:+.6f} "
                f"abs_diff={cc['abs_diff']:.2e}"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
