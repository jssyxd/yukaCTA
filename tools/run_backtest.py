#!/usr/bin/env python
"""Run the yukaCTA validation battery and write a JSON report.

Usage::

    python tools/run_backtest.py --symbol BTCUSDT
    python tools/run_backtest.py --symbol BTCUSDT --data-dir /path/to/data \
        --fee-bps 5 --slippage-bps 2 --target-vol 0.10 --n-sims 2000
    python tools/run_backtest.py --symbol BTCUSDT --skip-monte-carlo --out reports/x.json

The report is written to ``reports/<symbol>_backtest.json`` (override with
``--out``) and contains every section of the validation ladder: backtest
metrics (gross and net), the walk-forward with purge + embargo, the
chronological IS/OOS split, per-regime stability, the cost-sensitivity sweep,
the Monte-Carlo distribution and the white-hat battery.

If the crypto data or the model signal are not available yet, the CLI falls
back to a **clearly labelled** synthetic data set / synthetic signal so the
harness can be exercised end to end.  The report always states which source
was used: ``report["data_source"]`` and ``report["signal_source"]``.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import sys
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_REPO_ROOT, "src"))

from yuka.backtest import run_backtest  # noqa: E402
from yuka.metrics import PERIODS_PER_YEAR  # noqa: E402
from yuka.validation import (  # noqa: E402
    cost_sensitivity,
    is_oos_split,
    monte_carlo,
    regime_stability,
    walk_forward,
    white_hat_tests,
)

BAR_COLUMNS = ("open", "high", "low", "close", "volume")
# Optional columns the feature port uses when present: open interest and the
# 8h funding rate.  They are carried through untouched (NaN stays NaN).
OPTIONAL_BAR_COLUMNS = ("oi", "funding")
_COLUMN_ALIASES = {
    "open": "open", "o": "open", "openprice": "open",
    "high": "high", "h": "high", "highprice": "high",
    "low": "low", "l": "low", "lowprice": "low",
    "close": "close", "c": "close", "closeprice": "close", "last": "close",
    "volume": "volume", "vol": "volume", "v": "volume", "amount": "volume",
    "timestamp": "timestamp", "time": "timestamp", "date": "timestamp",
    "datetime": "timestamp", "symbol": "symbol",
}


# --------------------------------------------------------------------------
# json helpers
# --------------------------------------------------------------------------
def json_safe(obj: Any) -> Any:
    """Convert numpy/pandas values into JSON-serialisable Python objects."""
    if obj is None:
        return None
    if isinstance(obj, (str, bool, int)) and not isinstance(obj, np.generic):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    if isinstance(obj, pd.DataFrame):
        return [json_safe(rec) for rec in obj.to_dict(orient="records")]
    if isinstance(obj, pd.Series):
        return json_safe(obj.to_dict())
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return json_safe(obj.tolist())
    return str(obj)


# --------------------------------------------------------------------------
# data loading
# --------------------------------------------------------------------------
def _normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for col in df.columns:
        key = _COLUMN_ALIASES.get(str(col).strip().lower())
        if key and key not in out.columns:
            out[key] = df[col]
    return out


def _read_table(path: str) -> pd.DataFrame:
    if path.endswith(".parquet"):
        return pd.read_parquet(path)
    if path.endswith(".csv"):
        return pd.read_csv(path)
    if path.endswith(".feather"):
        return pd.read_feather(path)
    raise ValueError(f"unsupported file type: {path}")


def _candidate_files(data_dir: str, symbol: str) -> list:
    """Find candidate bar files for ``symbol`` under ``data_dir``.

    Two layouts are supported: flat (``data/BTCUSDT_1h.parquet``) and one
    directory per symbol (``data/BTCUSDT/1h.parquet``).  Files whose name
    starts with ``_`` are ignored (private/helper directories).
    """
    if not os.path.isdir(data_dir):
        return []

    def _rank(names: list) -> list:
        sym = symbol.lower()
        exact = [
            f for f in names
            if os.path.splitext(f)[0].lower() in (sym, f"{sym}_1h", f"{sym}_60m", f"{sym}_hourly")
        ]
        loose = [f for f in names if sym in f.lower() and f not in exact]
        return exact + loose

    found: list = []
    flat = [f for f in sorted(os.listdir(data_dir)) if f.endswith((".parquet", ".csv", ".feather"))]
    found += [os.path.join(data_dir, f) for f in _rank(flat)]

    for entry in sorted(os.listdir(data_dir)):
        if entry.startswith("_"):
            continue
        sub = os.path.join(data_dir, entry)
        if not os.path.isdir(sub) or symbol.lower() not in entry.lower():
            continue
        nested = [
            f for f in sorted(os.listdir(sub))
            if f.endswith((".parquet", ".csv", ".feather")) and not f.startswith("_")
        ]
        # Inside a per-symbol directory the file is usually named after the
        # timeframe ("1h.parquet"), so match on the timeframe too.
        hourly = [
            f for f in nested
            if os.path.splitext(f)[0].lower() in ("1h", "60m", "60", "hourly", "h1")
        ]
        found += [os.path.join(sub, f) for f in hourly]
        found += [os.path.join(sub, f) for f in _rank(nested) if f not in hourly]

    # de-duplicate, keep the order
    seen = set()
    out = []
    for c in found:
        if c not in seen:
            seen.add(c)
            out.append(c)
    return out


def load_bars(data_dir: str, symbol: str) -> Tuple[Optional[pd.DataFrame], str]:
    """Load 1h bars for ``symbol``; returns ``(bars, source_label)``."""
    for path in _candidate_files(data_dir, symbol):
        try:
            raw = _read_table(path)
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] could not read {path}: {exc}", file=sys.stderr)
            continue
        df = _normalise_columns(raw)
        if "symbol" in df.columns:
            df = df[df["symbol"].astype(str).str.upper() == symbol.upper()]
        if "close" not in df.columns or "open" not in df.columns:
            continue
        df = df.dropna(subset=[c for c in ("open", "high", "low", "close") if c in df.columns])
        if len(df) < 50:
            continue
        idx = pd.Index(df.index)
        if not isinstance(idx, pd.DatetimeIndex):
            ts_col = "timestamp" if "timestamp" in df.columns else None
            if ts_col is None:
                print(f"[warn] {path}: no usable time index", file=sys.stderr)
                continue
            df = df.set_index(pd.to_datetime(df[ts_col], utc=True))
        else:
            df.index = pd.to_datetime(df.index, utc=True)
        df.index.name = "timestamp"
        df = df.sort_index()
        # drop the still-forming bar: its close time is in the future, so the
        # market has not printed that price yet
        df = df[df.index <= pd.Timestamp.now(tz="UTC")]
        for col in ("open", "high", "low", "close", "volume"):
            if col not in df.columns:
                df[col] = np.nan
            df[col] = pd.to_numeric(df[col], errors="coerce")
        # keep open interest and funding when the source has them
        for col in OPTIONAL_BAR_COLUMNS:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
            else:
                df[col] = np.nan
        df = df[list(BAR_COLUMNS) + list(OPTIONAL_BAR_COLUMNS)]
        return df, f"file:{os.path.basename(path)}"
    return None, "synthetic"


def load_signal(
    data_dir: str,
    symbol: str,
    bars: pd.DataFrame,
    spec_path: Optional[str] = None,
) -> Tuple[Optional[pd.DataFrame], str]:
    """Load a model signal for ``symbol``.

    Returns the signal frame (indexed like ``bars``) and a label describing
    its source.  The frame may carry more than ``side``/``conf`` (the model
    port returns the whole feature matrix) -- the extra columns are used by
    the white-hat feature-permutation test.
    """
    # 1. explicit signal files
    search_dirs = [data_dir, os.path.join(data_dir, "signals"), os.path.join(data_dir, "signal")]
    sym = symbol.lower()
    for d in search_dirs:
        if not os.path.isdir(d):
            continue
        for f in sorted(os.listdir(d)):
            if not f.endswith((".parquet", ".csv", ".feather")):
                continue
            name = os.path.splitext(f)[0].lower()
            if sym not in name:
                continue
            # accept "<symbol>*.{parquet,csv}" inside a signals/ directory and
            # anything with "signal" in its name
            if "signal" not in name and name != sym:
                continue
            try:
                df = _read_table(os.path.join(d, f))
            except Exception:  # noqa: BLE001
                continue
            df = df.rename(columns={c: str(c).strip().lower() for c in df.columns})
            if "side" not in df.columns or "conf" not in df.columns:
                continue
            if not isinstance(df.index, pd.DatetimeIndex):
                ts = "timestamp" if "timestamp" in df.columns else None
                if ts is None:
                    continue
                df = df.set_index(pd.to_datetime(df[ts], utc=True))
            df.index = pd.to_datetime(df.index, utc=True)
            aligned = df[["side", "conf"]].reindex(bars.index)
            coverage = float(aligned["side"].notna().mean())
            if coverage < 0.5:
                # a signal file that barely overlaps the bars must not be
                # forward-filled into a constant signal
                print(f"[warn] {f}: only {coverage:.0%} of the bars have a signal; skipped",
                      file=sys.stderr)
                continue
            sig = aligned.ffill().fillna(0.0)
            for col in df.columns:
                if col not in sig.columns:
                    sig[col] = df[col].reindex(bars.index)
            return sig, f"file:{os.path.basename(f)}"

    # 2. the ported feature/signal model, if it has landed.  The whole
    #    returned frame is kept (not only side/conf): the feature-permutation
    #    test needs the model's input columns to re-evaluate the model.
    spec_path = os.path.join(_REPO_ROOT, "spec", "yuka_model.json")
    if os.path.exists(spec_path):
        for module_name in ("signal_builder", "signal"):
            try:
                signal_module = importlib.import_module(f"yuka.{module_name}")
            except Exception:  # noqa: BLE001
                continue
            for attr in ("build_signal", "compute_signal", "signal_from_features", "generate_signal"):
                fn = getattr(signal_module, attr, None)
                if fn is None or not callable(fn):
                    continue
                out = None
                for call in (lambda: fn(bars, spec_path), lambda: fn(bars)):
                    try:
                        out = call()
                        break
                    except TypeError:
                        continue  # wrong signature -> try the next calling convention
                    except Exception as exc:  # noqa: BLE001
                        print(f"[info] yuka.{module_name}.{attr} failed: {exc}", file=sys.stderr)
                        out = None
                        break
                if isinstance(out, pd.DataFrame) and {"side", "conf"} <= set(out.columns):
                    out = out.reindex(bars.index)
                    # ``side`` is 0 (flat) wherever the model is not ready, so the
                    # coverage that matters is the fraction of bars with a live
                    # ``conf`` — i.e. bars on which the model actually published.
                    coverage = float(out["conf"].notna().mean())
                    if coverage < 0.5:
                        print(f"[warn] model signal covers only {coverage:.0%} of the bars; skipped",
                              file=sys.stderr)
                    else:
                        return out.fillna(0.0), f"module:yuka.{module_name}.{attr}"
    return None, "synthetic"


def _is_feature_col(name: str) -> bool:
    """True for the model's feature columns (``f0`` .. ``f59``)."""
    name = str(name)
    return len(name) > 1 and name[0] == "f" and name[1:].isdigit()


def feature_columns_of(frame: pd.DataFrame) -> list:
    """The model's input columns carried by ``frame`` (in f0..f59 order)."""
    cols = [c for c in frame.columns if _is_feature_col(c)]
    return sorted(cols, key=lambda c: int(str(c)[1:]))


def build_feature_model(spec_path: str, cfg: Optional[dict] = None) -> Optional[callable]:
    """Return a callable that re-evaluates the model from a feature frame.

    ``model_from_features(features) -> DataFrame(side, conf)`` re-runs the
    parsed tree ensemble on the (possibly permuted) feature frame and
    re-assembles the TDX head, including its ``REF(x, 1)`` lag.  This is what
    the white-hat feature-permutation test needs: without it the test cannot
    recompute the signal after shuffling a feature and has to report
    ``skipped``.
    """
    if not spec_path or not os.path.exists(spec_path):
        return None
    try:
        from yuka.signal_builder import assemble_head
        from yuka.trees import evaluate_trees, load_spec
    except Exception as exc:  # noqa: BLE001
        print(f"[info] feature model unavailable ({exc})", file=sys.stderr)
        return None

    spec = load_spec(spec_path)

    def model_from_features(frame: pd.DataFrame) -> pd.DataFrame:
        cols = feature_columns_of(frame)
        if not cols:
            raise ValueError("feature frame carries no f* columns")
        feats = frame[cols]
        if "ready" in frame.columns:
            ready = frame["ready"].to_numpy(dtype=bool)
        else:
            ready = np.ones(len(frame), dtype=bool)
        out = evaluate_trees(spec, feats, cfg)
        side, conf, _ = assemble_head(
            out["tssum"].to_numpy(dtype="float64"),
            out["tmsum"].to_numpy(dtype="float64"),
            ready,
        )
        return pd.DataFrame(
            {
                "side": np.asarray(side, dtype="float64"),
                "conf": np.asarray(conf, dtype="float64"),
            },
            index=frame.index,
        )

    return model_from_features


def synthetic_bars(n: int = 4000, seed: int = 0) -> pd.DataFrame:
    """Deterministic synthetic 1h bar frame (labelled as synthetic)."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC")
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.004, n)))
    open_ = np.concatenate([[100.0], close[:-1]])
    return pd.DataFrame(
        {
            "open": open_,
            "high": np.maximum(open_, close) * 1.001,
            "low": np.minimum(open_, close) * 0.999,
            "close": close,
            "volume": rng.random(n) * 1000.0,
        },
        index=idx,
    )


def synthetic_signal(bars: pd.DataFrame, seed: int = 0, lookback: int = 24) -> pd.DataFrame:
    """A random-walk-derived momentum signal, clearly labelled as synthetic.

    ``side[t] = sign(mean(log return over the last ``lookback`` bars))`` and
    ``conf[t] = |z-score|`` clipped to ``(0, 1]`` -- a plausible, *honest*
    placeholder that exercises the whole harness (it has no real edge; the
    reports must therefore say "no edge demonstrated").
    """
    rng = np.random.default_rng(seed + 1)
    logret = np.log(bars["close"]).diff()
    momentum = logret.rolling(lookback, min_periods=lookback // 2).mean()
    std = logret.rolling(lookback, min_periods=lookback // 2).std(ddof=1)
    z = (momentum / std.replace(0.0, np.nan)).fillna(0.0)
    side = np.sign(momentum.fillna(0.0).to_numpy())
    conf = np.clip(np.abs(z.fillna(0.0).to_numpy()) / 3.0, 0.05, 1.0)
    conf = np.where(side == 0, 0.0, conf)
    # tiny jitter so the sign-flip / permutation tests are not degenerate
    conf = conf * (0.9 + 0.2 * rng.random(len(conf)))
    return pd.DataFrame({"side": side, "conf": conf}, index=bars.index)


# --------------------------------------------------------------------------
# report assembly
# --------------------------------------------------------------------------
def build_report(args, bars, signal, data_source, signal_source) -> dict:
    bt_kwargs = dict(
        fee_bps=args.fee_bps,
        slippage_bps=args.slippage_bps,
        target_vol=args.target_vol,
        vol_window=args.vol_window,
        cost_model=args.cost_model,
        max_leverage=args.max_leverage,
        notional=1.0,
    )
    n = len(bars)
    test_window = min(args.test_window, max(24, n // 3))
    train_window = min(args.train_window, max(24, n // 2))
    step = max(1, min(args.step, test_window))

    base = run_backtest(bars, signal, **bt_kwargs)

    wf = walk_forward(
        bars, signal,
        train_window_bars=train_window,
        test_window_bars=test_window,
        step_bars=step,
        purge_bars=args.purge_bars,
        embargo_bars=args.embargo_bars,
        **bt_kwargs,
    )
    split = is_oos_split(bars, signal, split_ratio=args.split_ratio, **bt_kwargs)
    regimes = regime_stability(bars, base["returns_net"], vol_window=args.vol_window)
    core_kwargs = {k: v for k, v in bt_kwargs.items()
                   if k not in ("fee_bps", "slippage_bps")}
    costs = cost_sensitivity(bars, signal, fee_bps=args.fee_bps,
                              slippage_bps=args.slippage_bps, **core_kwargs)
    mc = None
    if not args.skip_monte_carlo:
        mc = monte_carlo(base["returns_net"], n_sims=args.n_sims, method=args.mc_method,
                         block_size=args.mc_block, seed=args.seed)
    # --- white-hat battery -------------------------------------------------
    # The look-ahead probe is placed relative to the model's information set:
    # `signal_lag_bars` says how many bars of lag the delivered signal
    # already carries (the yukaCTA TDX head applies REF(x,1) -> 1).
    feature_model = None
    feature_columns = None
    if not args.skip_feature_permutation:
        feature_model = build_feature_model(args.spec)
        if feature_model is not None:
            feature_columns = feature_columns_of(signal)
            if args.max_permutation_features and args.max_permutation_features > 0:
                feature_columns = feature_columns[: args.max_permutation_features]
    wh = white_hat_tests(
        bars,
        signal,
        feature_model=feature_model,
        feature_columns=feature_columns,
        signal_lag_bars=args.signal_lag_bars,
        n_sign_flips=args.n_sign_flips,
        seed=args.seed,
        **bt_kwargs,
    )

    m = base["metrics"]
    mg = base["metrics_gross"]
    strategy_id = "yuka-port-" + "".join(
        ch if ch.isalnum() or ch in "-_" else "_" for ch in str(signal_source)
    )
    round_record = {
        "iteration": 0,
        "strategy_id": strategy_id,
        "dataset": {
            "symbol": args.symbol,
            "timeframe": "1h",
            "start": str(bars.index[0]),
            "end": str(bars.index[-1]),
            "n_bars": int(n),
            "data_source": data_source,
        },
        "windows": {
            "train_window_bars": int(train_window),
            "test_window_bars": int(test_window),
            "step_bars": int(step),
            "purge_bars": int(args.purge_bars),
            "embargo_bars": int(args.embargo_bars),
            "n_windows": int(wf["n_windows"]),
        },
        "metrics": {
            "gross_sharpe": float(mg["sharpe"]),
            "net_sharpe": float(m["sharpe"]),
            "max_drawdown": float(m["max_drawdown"]),
            "turnover": float(m["avg_turnover"]),
            "n_trades": int(base["n_trades"]),
            "hit_rate": float(m["hit_rate"]),
            "cagr": float(m["cagr"]),
        },
        "costs": {
            "fee_bps": float(args.fee_bps),
            "slippage_bps": float(args.slippage_bps),
            "base_cost_multiple": 1.0,
            "cost_sensitivity": {str(k): float(v) for k, v in costs["sharpe_by_multiple"].items()},
        },
        "sub_window_profit_fraction": float(wf["summary"].get("profitable_window_fraction", float("nan"))),
        "n_trials_so_far": 1,
        "improved_incumbent": False,
        "incumbent_metrics": {},
    }

    return {
        "meta": {
            "generated_at": str(pd.Timestamp.now("UTC").isoformat()),
            "symbol": args.symbol,
            "data_source": data_source,
            "signal_source": signal_source,
            "cost_model": args.cost_model,
            "seed": int(args.seed),
            "params": {
                "fee_bps": float(args.fee_bps),
                "slippage_bps": float(args.slippage_bps),
                "target_vol": float(args.target_vol),
                "vol_window": int(args.vol_window),
                "cost_model": args.cost_model,
                "max_leverage": float(args.max_leverage),
                "periods_per_year": int(PERIODS_PER_YEAR),
                "signal_lag_bars": int(args.signal_lag_bars),
                "signal_lag_note": (
                    "bars of lag the delivered signal already carries (the yukaCTA TDX "
                    "head applies REF(x,1) -> 1).  Informational for the execution "
                    "timing; it places the look-ahead probe relative to the model's "
                    "information set."
                ),
            },
        },
        "data": {
            "n_bars": int(n),
            "start": str(bars.index[0]),
            "end": str(bars.index[-1]),
        },
        "backtest": {
            "metrics_net": m,
            "metrics_gross": mg,
            "costs": base["costs"],
            "n_trades": int(base["n_trades"]),
            "final_equity": float(base["equity"].iloc[-1]),
        },
        "walk_forward": {
            "n_windows": int(wf["n_windows"]),
            "windows": wf["is_oos"],
            "summary": wf["summary"],
        },
        "is_oos": {
            "split_ratio": split["split_ratio"],
            "split_time": split["split_time"],
            "is_metrics": split["is_metrics"],
            "oos_metrics": split["oos_metrics"],
            "overfit": split["overfit"],
        },
        "regimes": {
            "by_half_year": regimes["by_half_year"],
            "by_vol_regime": regimes["by_vol_regime"],
            "vol_tercile_edges": regimes["vol_tercile_edges"],
            "summary": regimes["summary"],
        },
        "cost_sensitivity": {
            "table": costs["table"],
            "sharpe_by_multiple": costs["sharpe_by_multiple"],
            "gross_sharpe": costs["gross_sharpe"],
            "net_sharpe": costs["net_sharpe"],
            "breakeven_multiple": costs["breakeven_multiple"],
        },
        "monte_carlo": (
            {
                "method": mc["method"],
                "block_size": mc["block_size"],
                "n_sims": mc["n_sims"],
                "seed": mc["seed"],
                "p5_sharpe": mc["p5_sharpe"],
                "p50_sharpe": mc["p50_sharpe"],
                "p95_sharpe": mc["p95_sharpe"],
                "prob_positive": mc["prob_positive"],
                "prob_sharpe_nonpositive": mc["prob_sharpe_nonpositive"],
                "prob_terminal_above_1": mc["prob_terminal_above_1"],
                "prob_drawdown_worse_than_observed": mc["prob_drawdown_worse_than_observed"],
                "percentiles": mc["percentiles"],
                "observed": mc["observed"],
            }
            if mc is not None
            else {"skipped": True}
        ),
        "white_hat": {
            "tests": wh["tests"],
            "n_tests": wh["n_tests"],
            "n_failed": wh["n_failed"],
            "all_passed": wh["all_passed"],
            "baseline": wh["baseline"],
        },
        "round_record": round_record,
    }


def print_summary(report: dict, out_path: str) -> None:
    meta = report["meta"]
    bt = report["backtest"]
    m, mg = bt["metrics_net"], bt["metrics_gross"]
    print("=" * 78)
    print(f" yukaCTA validation report -- {meta['symbol']}")
    print(f" data source   : {meta['data_source']}")
    print(f" signal source : {meta['signal_source']}")
    print(f" bars          : {report['data']['n_bars']} "
          f"({report['data']['start']} -> {report['data']['end']})")
    print(f" costs         : {meta['cost_model']} fee={meta['params']['fee_bps']}bps "
          f"slippage={meta['params']['slippage_bps']}bps "
          f"target_vol={meta['params']['target_vol']}")
    print("-" * 78)
    print(f" gross Sharpe  : {mg['sharpe']:>8.3f}    CAGR {mg['cagr']*100:>8.2f}%   "
          f"maxDD {mg['max_drawdown']*100:>7.2f}%")
    print(f" net   Sharpe  : {m['sharpe']:>8.3f}    CAGR {m['cagr']*100:>8.2f}%   "
          f"maxDD {m['max_drawdown']*100:>7.2f}%")
    print(f" hit rate      : {m['hit_rate']*100:>8.2f}%   turnover/bar {m['avg_turnover']:.4f}   "
          f"trades {bt['n_trades']}   cost {bt['costs']['total']:.4f}")
    print("-" * 78)
    wf = report["walk_forward"]
    s = wf["summary"]
    print(f" walk-forward  : {wf['n_windows']} windows, OOS Sharpe {s.get('sharpe', float('nan')):.3f}, "
          f"profitable windows {s.get('profitable_window_fraction', float('nan')):.2f}")
    io = report["is_oos"]
    print(f" IS/OOS        : IS Sharpe {io['is_metrics']['sharpe']:.3f} | "
          f"OOS Sharpe {io['oos_metrics']['sharpe']:.3f} | verdict: {io['overfit']['verdict']}")
    cs = report["cost_sensitivity"]
    sens = "  ".join(f"{k}x={v:.3f}" for k, v in cs["sharpe_by_multiple"].items())
    print(f" cost sweep    : {sens}   break-even multiple: {cs['breakeven_multiple']}")
    mc = report["monte_carlo"]
    if not mc.get("skipped"):
        print(f" monte carlo   : Sharpe p5/p50/p95 = {mc['p5_sharpe']:.3f}/{mc['p50_sharpe']:.3f}/"
              f"{mc['p95_sharpe']:.3f}  P(Sharpe<=0)={mc['prob_sharpe_nonpositive']:.3f}  "
              f"P(dd worse)={mc['prob_drawdown_worse_than_observed']:.3f}")
    else:
        print(" monte carlo   : skipped")
    print("-" * 78)
    print(" white-hat:")
    for t in report["white_hat"]["tests"]:
        print(f"   [{'PASS' if t['passes'] else 'FAIL'}] {t['name']:<24} {t['detail'][:78]}")
    print("-" * 78)
    print(f" report written to {out_path}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="yukaCTA validation harness")
    p.add_argument("--symbol", default="BTCUSDT", help="instrument to validate (default BTCUSDT)")
    p.add_argument("--data-dir", default=os.environ.get(
        "YUKA_DATA_DIR", os.path.join(_REPO_ROOT, "data")),
        help="directory with the crypto bars (default $YUKA_DATA_DIR or <repo>/data)")
    p.add_argument("--fee-bps", type=float, default=5.0, help="taker fee, one way, bps of notional")
    p.add_argument("--slippage-bps", type=float, default=2.0, help="one-way slippage, bps")
    p.add_argument("--target-vol", type=float, default=0.10, help="annualised target volatility")
    p.add_argument("--vol-window", type=int, default=30 * 24, help="realised-vol window in bars")
    p.add_argument("--max-leverage", type=float, default=1.0, help="position cap (leverage)")
    p.add_argument("--cost-model", default="taker", choices=("taker", "maker", "none"))
    p.add_argument("--split-ratio", type=float, default=0.7, help="in-sample fraction")
    p.add_argument("--train-window", type=int, default=30 * 24 * 7, help="train window in bars")
    p.add_argument("--test-window", type=int, default=30 * 24, help="test window in bars")
    p.add_argument("--step", type=int, default=30 * 24, help="walk-forward step in bars")
    p.add_argument("--purge-bars", type=int, default=24, help="purge gap (label/holding horizon)")
    p.add_argument("--embargo-bars", type=int, default=24, help="embargo after each test window")
    p.add_argument("--skip-monte-carlo", action="store_true", help="skip the Monte-Carlo block")
    p.add_argument("--n-sims", type=int, default=2000, help="Monte-Carlo simulations")
    p.add_argument("--mc-method", default="block_bootstrap",
                   choices=("block_bootstrap", "bootstrap", "parametric"))
    p.add_argument("--mc-block", type=int, default=24, help="bootstrap block size in bars")
    p.add_argument("--n-sign-flips", type=int, default=50, help="sign-flip draws in the white-hat battery")
    p.add_argument("--signal-lag-bars", type=int, default=1,
                   help="bars of lag the delivered signal already carries relative to the data "
                        "it was computed from.  The default is 1 because this tool's model is "
                        "the yukaCTA TDX head, which publishes SCORE/SIDE/CONF as REF(x,1). "
                        "Informational for the execution timing; it places the look-ahead probe, "
                        "which must inject signal_lag_bars+1 bars of genuine future information.")
    p.add_argument("--spec", default=os.environ.get(
        "YUKA_SPEC", os.path.join(_REPO_ROOT, "spec", "yuka_model.json")),
        help="parsed model spec (used to build the signal and the feature model)")
    p.add_argument("--skip-feature-permutation", action="store_true",
                   help="skip the feature-permutation test (it re-evaluates the model per feature)")
    p.add_argument("--max-permutation-features", type=int, default=0,
                   help="permutation test only the first N model features (0 = all)")
    p.add_argument("--seed", type=int, default=0, help="seed for every stochastic test")
    p.add_argument("--out", default=None, help="report path (default reports/<symbol>_backtest.json)")
    args = p.parse_args(argv)

    bars, data_source = load_bars(args.data_dir, args.symbol)
    if bars is None:
        print(f"[info] no bars for {args.symbol} in {args.data_dir}; using SYNTHETIC data", file=sys.stderr)
        bars = synthetic_bars(seed=args.seed)
        data_source = "synthetic"

    signal, signal_source = load_signal(args.data_dir, args.symbol, bars, spec_path=args.spec)
    if signal is None:
        print(f"[info] no signal for {args.symbol}; using SYNTHETIC momentum signal", file=sys.stderr)
        signal = synthetic_signal(bars, seed=args.seed)
        signal_source = "synthetic"

    report = build_report(args, bars, signal, data_source, signal_source)

    out_path = args.out or os.path.join(_REPO_ROOT, "reports", f"{args.symbol}_backtest.json")
    if not os.path.isabs(out_path):
        out_path = os.path.join(_REPO_ROOT, out_path)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(json_safe(report), fh, indent=2, ensure_ascii=False, sort_keys=False)

    print_summary(report, out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
