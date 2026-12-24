#!/usr/bin/env python3
"""Wave 4 long-sample rolling matrix: rule ports + Kaggle LightGBM, 4h.

Every slice is evaluated on a rolling walk-forward fold with a 270-day training
window, 45-day validation window and a 120-day purged test window.  Folds use
``reports/wave4/folds_4h.json`` (6 folds, 2021-12-22..2025-09-10, pre-holdout).
Rule strategies are causal ports of the TradingView open-source strategies.
The ML path consumes the six rolling-retrained LightGBM folds from the Kaggle
kernel ``opclown1/yukacta-wave4-4h-train``.

Outputs:
  reports/wave4/matrix/stage_table_wave_d.csv
  reports/wave4/matrix/<slice>/result.json
  reports/wave4/rounds/records/<round_id>.json       (pooled + per-fold)
  reports/wave4/rounds/verdicts.json
  reports/wave4/rounds/verdicts.md
  reports/wave4/matrix/observation.md
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "src"))

from yuka.backtest import run_backtest  # noqa: E402
from yuka.data import load_governed_bars  # noqa: E402
from yuka.metrics import compute_metrics, periods_per_year_for_timeframe  # noqa: E402
from yuka.nautilus.bars import wrangle_frame  # noqa: E402
from yuka.nautilus.costs import COST_LADDER, CostModel, load_funding_events  # noqa: E402
from yuka.nautilus.ledger import run_share_ledger  # noqa: E402
from yuka.nautilus.runner import run_slice  # noqa: E402
from yuka.nautilus.strategy import load_signal_frame  # noqa: E402
from yuka.credal import review_record  # noqa: E402
from yuka.strategies import list_strategies  # noqa: E402
from tools.run_wave3_matrix import strategy_signal  # noqa: E402

TIMEFRAME = "4h"
HOLD_FROM = "2025-12-20T00:00:00Z"
DEFAULT_FOLDS = REPO / "reports" / "wave4" / "folds_4h.json"
DEFAULT_OUT = REPO / "reports" / "wave4" / "matrix"
DEFAULT_RECORDS = REPO / "reports" / "wave4" / "rounds"
DEFAULT_PRED = REPO / "reports" / "wave4" / "kaggle"
DEFAULT_N_TRIALS = 457  # 429 prior + 24 Wave D rule combos + 4 ML symbols


def _json_safe(obj: Any) -> Any:
    if obj is None:
        return None
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def _utc(value: str) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def _returns_stats(returns: list[float]) -> dict[str, float]:
    r = pd.Series(pd.to_numeric(returns, errors="coerce")).dropna()
    if len(r) < 2:
        return {"skew": 0.0, "kurtosis": 0.0, "wins": 0}
    return {
        "skew": float(r.skew()) if len(r) > 2 else 0.0,
        "kurtosis": float(r.kurt()) if len(r) > 3 else 0.0,
        "wins": int((r > 0).sum()),
    }


def _regime_stats(bars: pd.DataFrame) -> list[dict[str, Any]]:
    close = pd.to_numeric(bars["close"], errors="coerce")
    ret = np.log(close).diff()
    trend = ret.rolling(20, min_periods=5).sum()
    rows = [
        {
            "name": "all",
            "vol_per_bar": float(ret.std(ddof=1)) if len(ret.dropna()) > 1 else 0.0,
            "mean_return_per_bar": float(ret.mean()) if len(ret) else 0.0,
            "n_bars": int(ret.notna().sum()),
        }
    ]
    for name, mask in (("trend_up", trend > 0), ("trend_down", trend < 0)):
        rr = ret[mask].dropna()
        if len(rr) == 0:
            continue
        rows.append(
            {
                "name": name,
                "vol_per_bar": float(rr.std(ddof=1)) if len(rr) > 1 else 0.0,
                "mean_return_per_bar": float(rr.mean()),
                "n_bars": int(len(rr)),
            }
        )
    return rows


def _subwindows_by_fold(fold_returns: list[list[float]]) -> list[dict[str, Any]]:
    out = []
    for i, rr in enumerate(fold_returns):
        r = np.asarray(rr, dtype=float)
        out.append(
            {
                "label": f"fold_{i:02d}",
                "net_return": float(np.prod(1.0 + r) - 1.0) if len(r) else 0.0,
            }
        )
    return out


def _signal_frame_from_pos(bars: pd.DataFrame, pos: pd.Series) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "close_time": bars.index.astype("datetime64[ns, UTC]").astype(str),
            "side": np.sign(pd.to_numeric(pos, errors="coerce").fillna(0.0).to_numpy(dtype=float)),
            "conf": 1.0,
        }
    )


def _ladder_returns(
    frame: pd.DataFrame,
    signal_path: Path,
    funding_events: pd.DataFrame,
    *,
    periods_per_year: int,
) -> dict[str, tuple[dict[str, Any], list[float]]]:
    """Run the share ledger for every cost multiplier and gross zero-cost."""
    signal = load_signal_frame(str(signal_path), frame.index)
    target = pd.Series(
        pd.to_numeric(signal["side"], errors="coerce").fillna(0.0).to_numpy(dtype=float),
        index=frame.index,
    )
    out: dict[str, tuple[dict[str, Any], list[float]]] = {}
    models = {f"{m:g}": CostModel().scaled(m) for m in COST_LADDER}
    models["gross"] = CostModel(fee_bps=0.0, slippage_bps=0.0, label="gross_zero_fee_slip")
    for key, model in models.items():
        ledger = run_share_ledger(
            frame,
            target,
            funding_events=funding_events,
            cost_model=model,
            starting_balance=100000.0,
            periods_per_year=periods_per_year,
        )
        rets = pd.Series(ledger["net_returns"], dtype=float).fillna(0.0).tolist()
        out[key] = (dict(ledger["metrics"]), rets)
    return out


def _pooled_metrics(returns: list[float], periods_per_year: int) -> dict[str, Any]:
    return compute_metrics(
        pd.Series(returns, dtype=float), periods_per_year=periods_per_year
    )


def _build_record(
    *,
    round_id: str,
    strategy_name: str,
    symbol: str,
    fold: dict[str, Any] | None,
    folds: list[dict[str, Any]],
    returns: list[float],
    fold_returns: list[list[float]],
    sharpe_is: float,
    gross_sharpe: float,
    ladder: dict[str, float],
    turnover_per_bar: float,
    change_rate: float,
    is_frame: pd.DataFrame,
    oos_frame: pd.DataFrame,
    n_bars_is: int,
    n_trials: int,
    notes: str,
) -> dict[str, Any]:
    periods = periods_per_year_for_timeframe(TIMEFRAME)
    stats = _returns_stats(returns)
    first = fold if fold is not None else folds[0]
    last = fold if fold is not None else folds[-1]
    oos_start = first["test_start_ts"]
    oos_end = last["test_end_ts"]
    if fold is not None:
        is_start, is_end = first["train_start_ts"], first["train_end_ts"]
        purge = 25
        embargo = 24
    else:
        is_start, is_end = folds[0]["train_start_ts"], folds[0]["train_end_ts"]
        purge, embargo = 25, 24
    sharpe_oos = float(_pooled_metrics(returns, periods).get("sharpe", 0.0))
    record = {
        "schema_version": "yuka.credal.round-record/1",
        "round_id": round_id,
        "source": "harness",
        "created_at": pd.Timestamp.now("UTC").isoformat().replace("+00:00", "Z"),
        "notes": notes,
        "strategy": {
            "name": strategy_name,
            "bar_interval_minutes": 240,
            "signal_lag_bars": 0,
            "execution_price": "next_open",
            "signal_change_rate_per_bar": float(change_rate),
        },
        "data": {
            "is_period": {"start": is_start, "end": is_end},
            "oos_period": {"start": oos_start, "end": oos_end},
            "n_bars_is": int(n_bars_is),
            "n_bars_oos": int(len(returns)),
            "purge_horizon_bars": purge,
            "embargo_horizon_bars": embargo,
            "purge_applied": True,
            "symbols": [symbol],
            "oos_returns": [float(x) for x in returns],
            "regime_stats": _regime_stats(is_frame),
        },
        "performance": {
            "sharpe_is_annual": float(sharpe_is),
            "sharpe_oos_annual": sharpe_oos,
            "net_sharpe_annual": sharpe_oos,
            "gross_sharpe_annual": float(gross_sharpe),
            "oos_skew": stats["skew"],
            "oos_kurtosis_excess": stats["kurtosis"],
            "wins_oos": stats["wins"],
            "turnover_per_bar": float(turnover_per_bar),
            "cost_sensitivity": [
                {"cost_multiple": m, "net_sharpe": float(ladder.get(f"{m:g}", 0.0))}
                for m in COST_LADDER
            ],
            "subwindows": _subwindows_by_fold(fold_returns),
            "is_regime_stats": _regime_stats(is_frame),
            "oos_regime_stats": _regime_stats(oos_frame),
        },
        "hypothesis_search": {
            "n_trials": int(n_trials),
            "n_factor_expressions_tried": 7,
            "n_rounds_on_same_data": 3,
            "same_bars_reused_across_rounds": True,
            "selection_used_oos": False,
            "preregistered": True,
        },
    }
    return record


def _run_rule_matrix(args: argparse.Namespace, folds: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    records_dir = Path(args.records_dir) / "records"
    records_dir.mkdir(parents=True, exist_ok=True)
    periods = periods_per_year_for_timeframe(TIMEFRAME)
    for slug in args.strategies:
        for sym in args.symbols:
            try:
                bars_all = load_governed_bars(sym, TIMEFRAME)
                bars = bars_all.loc[bars_all.index < _utc(HOLD_FROM)]
                if len(bars) == 0:
                    raise ValueError("no pre-holdout bars")
                pos = strategy_signal(slug, bars)
                signal_df = _signal_frame_from_pos(bars, pos)
                pooled_returns: list[list[float]] = []
                pooled_fold_returns_1x: list[list[float]] = []
                pooled_ladders: dict[str, list[float]] = {f"{m:g}": [] for m in COST_LADDER}
                pooled_returns_gross: list[list[float]] = []
                fold_turnovers: list[float] = []
                change_rates: list[float] = []
                oos_frames: list[pd.DataFrame] = []
                fold_rows: list[dict[str, Any]] = []
                first_train_frame: pd.DataFrame | None = None
                fold_bars_map: dict[int, pd.DataFrame] = {}
                for fold in folds:
                    idx = int(fold["fold"])
                    sdir = Path(args.out_dir) / f"{slug}__{sym}__4h__rule__fold_{idx:02d}"
                    sdir.mkdir(parents=True, exist_ok=True)
                    sig_path = sdir / "signal.parquet"
                    signal_df.to_parquet(sig_path, index=False)
                    frame = wrangle_frame(
                        sym, TIMEFRAME,
                        start=fold["test_start_ts"], end=fold["test_end_ts"],
                    )
                    fold_bars_map[idx] = frame
                    oos_frames.append(frame)
                    test_sig = load_signal_frame(str(sig_path), frame.index)
                    change = float(np.abs(np.diff(test_sig["side"].to_numpy(dtype=float))).mean()) if len(test_sig) > 1 else 0.0
                    change_rates.append(change)
                    try:
                        res = run_slice(
                            sym, TIMEFRAME,
                            start=fold["test_start_ts"], end=fold["test_end_ts"],
                            fold_name=f"fold_{idx:02d}",
                            path="ml_direct", signal_file=str(sig_path),
                            sizing="full", cost_model=CostModel(),
                            include_cost_ladder=True, include_nautilus=True,
                            include_returns=True, max_bars=None,
                        )
                        naut = res.get("nautilus") or {}
                        nm = naut.get("metrics") or {}
                        ref = res.get("reference") or {}
                        oos_rets = [float(x) for x in (naut.get("returns_net") or res.get("reference_returns") or [])]
                        if not oos_rets:
                            oos_rets = [float(x) for x in (res.get("reference_returns") or [])]
                        ladder_out = _ladder_returns(
                            frame, sig_path, load_funding_events(sym), periods_per_year=periods
                        )
                        ladder_sharpes: dict[str, float] = {}
                        for mult in COST_LADDER:
                            key = f"{mult:g}"
                            m_led, rets_led = ladder_out[key]
                            ladder_sharpes[key] = float(m_led.get("sharpe", 0.0))
                            pooled_ladders[key].extend(rets_led)
                        gross_ret = ladder_out["gross"][1]
                        pooled_returns_gross.extend(gross_ret)
                        pooled_returns.extend(oos_rets)
                        pooled_fold_returns_1x.append(oos_rets)
                        fold_turnovers.append(float(nm.get("avg_turnover") or 0.0))

                        # Train-window reference for the Credal IS field.
                        if first_train_frame is None:
                            first_train_frame = wrangle_frame(
                                sym, TIMEFRAME,
                                start=folds[0]["train_start_ts"],
                                end=folds[0]["train_end_ts"],
                            )
                        is_res = run_slice(
                            sym, TIMEFRAME,
                            start=fold["train_start_ts"], end=fold["train_end_ts"],
                            fold_name=f"fold_{idx:02d}_is",
                            path="ml_direct", signal_file=str(sig_path),
                            sizing="full", cost_model=CostModel(),
                            include_cost_ladder=False, include_nautilus=False,
                            max_bars=None,
                        )
                        is_sharpe = float((is_res.get("reference") or {}).get("sharpe") or 0.0)
                        row = {
                            "slice": sdir.name,
                            "strategy": slug,
                            "symbol": sym,
                            "timeframe": TIMEFRAME,
                            "model": "rule",
                            "fold": f"fold_{idx:02d}",
                            "train_start": fold["train_start_ts"],
                            "train_end": fold["train_end_ts"],
                            "val_start": fold["val_start_ts"],
                            "val_end": fold["val_end_ts"],
                            "test_start": fold["test_start_ts"],
                            "test_end": fold["test_end_ts"],
                            "n_bars": res.get("n_bars"),
                            "n_bars_test": len(frame),
                            "sharpe_is": is_sharpe,
                            "net_sharpe": ref.get("sharpe"),
                            "nautilus_net_sharpe": nm.get("sharpe"),
                            "total_return": nm.get("total_return"),
                            "max_drawdown": nm.get("max_drawdown"),
                            "profit_factor": nm.get("profit_factor"),
                            "n_trades": nm.get("n_trades"),
                            "turnover": nm.get("avg_turnover"),
                            "funding_cost_usdt": nm.get("funding_cost_usdt"),
                            "fee_cost_usdt": nm.get("fee_cost_usdt"),
                            "slippage_cost_usdt": nm.get("slippage_cost_usdt"),
                            "reconciled": (res.get("reconciliation") or {}).get("passed"),
                            "status": "ok",
                        }
                        for mult in COST_LADDER:
                            row[f"cost_{mult:g}"] = ladder_sharpes[f"{mult:g}"]
                        row["cost_gross"] = float(ladder_out["gross"][0].get("sharpe", 0.0))
                        fold_rows.append(row)
                        rows.append(row)
                    except Exception as exc:
                        fold_rows.append({
                            "slice": sdir.name, "strategy": slug, "symbol": sym,
                            "timeframe": TIMEFRAME, "model": "rule", "fold": f"fold_{idx:02d}",
                            "status": "error", "error": str(exc),
                        })
                        rows.append(fold_rows[-1])
                        print(f"ERR {sdir.name}: {exc}", file=sys.stderr)

                if not pooled_returns or first_train_frame is None:
                    continue
                # Pooled Credal record across all rolling OOS folds.
                round_id = f"w4d-4h-{slug[:24]}-{sym.lower()}-pooled"
                ladder_pool = {
                    f"{m:g}": float(_pooled_metrics(pooled_ladders[f"{m:g}"], periods).get("sharpe", 0.0))
                    for m in COST_LADDER
                }
                gross_sharpe = float(_pooled_metrics(pooled_returns_gross, periods).get("sharpe", 0.0))
                is_sharpe = float(np.mean([r.get("sharpe_is", 0.0) for r in fold_rows if r.get("status") == "ok"])) if fold_rows else 0.0
                record = _build_record(
                    round_id=round_id,
                    strategy_name=f"{slug}__{sym}__4h",
                    symbol=sym,
                    fold=None,
                    folds=folds,
                    returns=pooled_returns,
                    fold_returns=pooled_fold_returns_1x,
                    sharpe_is=is_sharpe,
                    gross_sharpe=gross_sharpe,
                    ladder=ladder_pool,
                    turnover_per_bar=float(np.mean(fold_turnovers)) if fold_turnovers else 0.0,
                    change_rate=float(np.mean(change_rates)) if change_rates else 0.0,
                    is_frame=first_train_frame,
                    oos_frame=pd.concat(oos_frames) if oos_frames else first_train_frame,
                    n_bars_is=len(first_train_frame),
                    n_trials=args.n_trials,
                    notes=(
                        f"Wave D 4h rolling {slug} on {sym}; {len(folds)} folds "
                        "(270d train, 45d val, 120d purged test); pooled OOS "
                        "returns; Nautilus/share-ledger costs; no holdout rows."
                    ),
                )
                rec_path = records_dir / f"{round_id}.json"
                rec_path.write_text(json.dumps(_json_safe(record), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                verdict = review_record(record)
                verdict["provenance"]["record_path"] = str(rec_path)
                verdict["provenance"]["slice_type"] = "pooled"
                pooled_verdicts.append(verdict)
                # Attach pooled verdict and ladder to fold rows for observation.
                for row in fold_rows:
                    row["pooled_round_record"] = str(rec_path)
                    row["credal_verdict"] = verdict.get("verdict")
                    row["credal_s_worst"] = verdict.get("credal_sharpe_lower")
                    row["credal_s_best"] = verdict.get("credal_sharpe_upper")
                    row["credal_dsr"] = verdict.get("deflated_sharpe_probability")
                    row["credal_adjusted_p"] = verdict.get("adjusted_p_value")
                    row["pooled_sharpe"] = verdict.get("point_sharpe")
                    for m in COST_LADDER:
                        row[f"pooled_cost_{m:g}"] = ladder_pool[f"{m:g}"]
                print(
                    f"OK pooled {round_id} sharpe={verdict.get('point_sharpe')} "
                    f"verdict={verdict.get('verdict')} s_worst={verdict.get('credal_sharpe_lower')}"
                )
            except Exception as exc:
                print(f"ERR {slug}/{sym}: {exc}", file=sys.stderr)
    return rows


def _run_ml_matrix(args: argparse.Namespace, folds: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    pred_dir = Path(args.pred_dir)
    records_dir = Path(args.records_dir) / "records"
    records_dir.mkdir(parents=True, exist_ok=True)
    periods = periods_per_year_for_timeframe(TIMEFRAME)
    by_fold: dict[int, pd.DataFrame] = {}
    for fold in folds:
        idx = int(fold["fold"])
        pfile = pred_dir / f"predictions_fold{idx}.parquet"
        if not pfile.exists():
            print(f"missing {pfile}", file=sys.stderr)
            continue
        by_fold[idx] = pd.read_parquet(pfile)
    if not by_fold:
        return rows
    symbols = sorted({s for d in by_fold.values() for s in d["symbol"].dropna().unique()})
    for sym in symbols:
        pooled_returns: list[list[float]] = []
        pooled_fold_returns_1x: list[list[float]] = []
        pooled_ladders: dict[str, list[float]] = {f"{m:g}": [] for m in COST_LADDER}
        pooled_returns_gross: list[float] = []
        fold_turnovers: list[float] = []
        change_rates: list[float] = []
        oos_frames: list[pd.DataFrame] = []
        fold_rows: list[dict[str, Any]] = []
        first_train_frame: pd.DataFrame | None = None
        for fold in folds:
            idx = int(fold["fold"])
            pred = by_fold.get(idx)
            if pred is None:
                continue
            sdir = Path(args.out_dir) / f"yuka_lgbm__{sym}__4h__ml_direct__fold_{idx:02d}"
            sdir.mkdir(parents=True, exist_ok=True)
            sp = pred[(pred["symbol"] == sym) & (pred["split"] == "test")].copy()
            if len(sp) == 0:
                continue
            sp["ts"] = pd.to_datetime(sp["close_time"], utc=True)
            sp = sp.sort_values("ts")
            sig = sp[["ts", "prediction"]].rename(columns={"ts": "close_time"})
            sig["side"] = (sig["prediction"] > 0).astype(int) - (sig["prediction"] < 0).astype(int)
            sig["conf"] = 1.0
            sig_path = sdir / "signal.parquet"
            sig[["close_time", "side", "conf"]].to_parquet(sig_path, index=False)
            frame = wrangle_frame(sym, TIMEFRAME, start=fold["test_start_ts"], end=fold["test_end_ts"])
            oos_frames.append(frame)
            test_sig = load_signal_frame(str(sig_path), frame.index)
            change_rates.append(float(np.abs(np.diff(test_sig["side"].to_numpy(dtype=float))).mean()) if len(test_sig) > 1 else 0.0)
            try:
                res = run_slice(
                    sym, TIMEFRAME,
                    start=fold["test_start_ts"], end=fold["test_end_ts"],
                    fold_name=f"fold_{idx:02d}",
                    path="ml_direct", signal_file=str(sig_path),
                    sizing="full", cost_model=CostModel(),
                    include_cost_ladder=True, include_nautilus=True,
                    include_returns=True, max_bars=None,
                )
                naut = res.get("nautilus") or {}
                nm = naut.get("metrics") or {}
                ref = res.get("reference") or {}
                oos_rets = [float(x) for x in (naut.get("returns_net") or res.get("reference_returns") or [])]
                if not oos_rets:
                    oos_rets = [float(x) for x in (res.get("reference_returns") or [])]
                ladder_out = _ladder_returns(frame, sig_path, load_funding_events(sym), periods_per_year=periods)
                ladder_sharpes: dict[str, float] = {}
                for mult in COST_LADDER:
                    key = f"{mult:g}"
                    m_led, rets_led = ladder_out[key]
                    ladder_sharpes[key] = float(m_led.get("sharpe", 0.0))
                    pooled_ladders[key].extend(rets_led)
                pooled_returns_gross.extend(ladder_out["gross"][1])
                pooled_returns.extend(oos_rets)
                pooled_fold_returns_1x.append(oos_rets)
                fold_turnovers.append(float(nm.get("avg_turnover") or 0.0))

                # Validation window as a held-back in-sample reference.
                val_frame = wrangle_frame(
                    sym, TIMEFRAME, start=fold["val_start_ts"], end=fold["val_end_ts"]
                )
                vp = pred[(pred["symbol"] == sym) & (pred["split"] == "val")].copy()
                vsig = pd.DataFrame(index=val_frame.index, data={"side": 0.0, "conf": 1.0})
                if len(vp):
                    vp["ts"] = pd.to_datetime(vp["close_time"], utc=True)
                    vp = vp.sort_values("ts").set_index("ts")
                    vs = pd.Series(vp["prediction"], index=vp.index).reindex(val_frame.index).fillna(0.0)
                    vsig["side"] = np.sign(vs.to_numpy(dtype=float))
                val_res = run_backtest(
                    val_frame,
                    vsig,
                    fee_bps=CostModel().fee_bps,
                    slippage_bps=CostModel().slippage_bps,
                    funding_rate=None,
                    sizing="full",
                    cost_model="taker",
                    periods_per_year=periods,
                )
                is_sharpe = float((val_res.get("metrics") or {}).get("sharpe") or 0.0)
                if first_train_frame is None:
                    first_train_frame = wrangle_frame(
                        sym, TIMEFRAME,
                        start=folds[0]["train_start_ts"], end=folds[0]["train_end_ts"],
                    )
                row = {
                    "slice": sdir.name,
                    "strategy": "yuka_lgbm_4h",
                    "symbol": sym,
                    "timeframe": TIMEFRAME,
                    "model": "ml_direct",
                    "fold": f"fold_{idx:02d}",
                    "train_start": fold["train_start_ts"],
                    "train_end": fold["train_end_ts"],
                    "val_start": fold["val_start_ts"],
                    "val_end": fold["val_end_ts"],
                    "test_start": fold["test_start_ts"],
                    "test_end": fold["test_end_ts"],
                    "n_bars": res.get("n_bars"),
                    "n_bars_test": len(frame),
                    "sharpe_is": is_sharpe,
                    "net_sharpe": ref.get("sharpe"),
                    "nautilus_net_sharpe": nm.get("sharpe"),
                    "total_return": nm.get("total_return"),
                    "max_drawdown": nm.get("max_drawdown"),
                    "profit_factor": nm.get("profit_factor"),
                    "n_trades": nm.get("n_trades"),
                    "turnover": nm.get("avg_turnover"),
                    "funding_cost_usdt": nm.get("funding_cost_usdt"),
                    "fee_cost_usdt": nm.get("fee_cost_usdt"),
                    "slippage_cost_usdt": nm.get("slippage_cost_usdt"),
                    "reconciled": (res.get("reconciliation") or {}).get("passed"),
                    "status": "ok",
                }
                for mult in COST_LADDER:
                    row[f"cost_{mult:g}"] = ladder_sharpes[f"{mult:g}"]
                row["cost_gross"] = float(ladder_out["gross"][0].get("sharpe", 0.0))
                fold_rows.append(row)
                rows.append(row)
            except Exception as exc:
                blowup = "equity must stay positive" in str(exc)
                fold_rows.append({
                    "slice": sdir.name, "strategy": "yuka_lgbm_4h", "symbol": sym,
                    "timeframe": TIMEFRAME, "model": "ml_direct", "fold": f"fold_{idx:02d}",
                    "status": "blowup" if blowup else "error", "error": str(exc),
                })
                rows.append(fold_rows[-1])
                print(f"ERR {sdir.name}: {exc}", file=sys.stderr)

        if not pooled_returns or first_train_frame is None:
            continue
        round_id = f"w4d-4h-lgbm-{sym.lower()}-pooled"
        ladder_pool = {
            f"{m:g}": float(_pooled_metrics(pooled_ladders[f"{m:g}"], periods).get("sharpe", 0.0))
            for m in COST_LADDER
        }
        gross_sharpe = float(_pooled_metrics(pooled_returns_gross, periods).get("sharpe", 0.0))
        is_sharpe = float(np.mean([r.get("sharpe_is", 0.0) for r in fold_rows if r.get("status") == "ok"])) if fold_rows else 0.0
        record = _build_record(
            round_id=round_id,
            strategy_name=f"yuka_lgbm_4h__{sym}",
            symbol=sym,
            fold=None,
            folds=folds,
            returns=pooled_returns,
            fold_returns=pooled_fold_returns_1x,
            sharpe_is=is_sharpe,
            gross_sharpe=gross_sharpe,
            ladder=ladder_pool,
            turnover_per_bar=float(np.mean(fold_turnovers)) if fold_turnovers else 0.0,
            change_rate=float(np.mean(change_rates)) if change_rates else 0.0,
            is_frame=first_train_frame,
            oos_frame=pd.concat(oos_frames) if oos_frames else first_train_frame,
            n_bars_is=len(first_train_frame),
            n_trials=args.n_trials,
            notes=(
                f"Wave D 4h rolling LightGBM on {sym}; Kaggle kernel "
                "opclown1/yukacta-wave4-4h-train; 6 rolling retrains; pooled OOS "
                "returns; Nautilus/share-ledger costs; no holdout rows."
            ),
        )
        rec_path = records_dir / f"{round_id}.json"
        rec_path.write_text(json.dumps(_json_safe(record), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        verdict = review_record(record)
        verdict["provenance"]["record_path"] = str(rec_path)
        verdict["provenance"]["slice_type"] = "pooled"
        pooled_verdicts.append(verdict)
        for row in fold_rows:
            row["pooled_round_record"] = str(rec_path)
            row["credal_verdict"] = verdict.get("verdict")
            row["credal_s_worst"] = verdict.get("credal_sharpe_lower")
            row["credal_s_best"] = verdict.get("credal_sharpe_upper")
            row["credal_dsr"] = verdict.get("deflated_sharpe_probability")
            row["credal_adjusted_p"] = verdict.get("adjusted_p_value")
            row["pooled_sharpe"] = verdict.get("point_sharpe")
            for m in COST_LADDER:
                row[f"pooled_cost_{m:g}"] = ladder_pool[f"{m:g}"]
        print(f"OK pooled {round_id} sharpe={verdict.get('point_sharpe')} verdict={verdict.get('verdict')} s_worst={verdict.get('credal_sharpe_lower')}")
    return rows


def _write_outputs(args: argparse.Namespace, rows: list[dict[str, Any]], folds: list[dict[str, Any]]) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "stage_table_wave_d.csv"
    fields = sorted({k for r in rows for k in r})
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    (out_dir / "run_meta.json").write_text(
        json.dumps(_json_safe({
            "n_trials": args.n_trials,
            "folds": len(folds),
            "n_slices": len(rows),
            "n_ok": sum(1 for r in rows if r.get("status") == "ok"),
            "n_reconciled": sum(1 for r in rows if r.get("reconciled") is True),
            "timeframe": TIMEFRAME,
            "symbols": args.symbols,
            "strategies": args.strategies,
            "folds_source": args.folds_json,
        }), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    # Verdict markdown / JSON.
    records_dir = Path(args.records_dir)
    records_dir.mkdir(parents=True, exist_ok=True)
    verdicts_path = records_dir / "verdicts.json"
    verdicts_path.write_text(json.dumps(_json_safe(pooled_verdicts), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    lines = [
        "# Wave D rolling 4h Credal verdicts",
        "",
        "Pooled OOS across 6 rolling folds (720d train, 45d val, 120d purged test each).",
        "S_worst is the worst-case credal lower Sharpe; verdict is driven by it.",
        "",
        "| round | point Sharpe | S_worst | S_best | cost break-even | DSR | adj p | verdict |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for v in pooled_verdicts:
        lines.append(
            f"| {v.get('provenance', {}).get('round_id', '')} | {v.get('point_sharpe')} | "
            f"{v.get('credal_sharpe_lower')} | {v.get('credal_sharpe_upper')} | "
            f"{v.get('cost_break_even_multiple')} | {v.get('deflated_sharpe_probability')} | "
            f"{v.get('adjusted_p_value')} | {v.get('verdict')} |"
        )
    (records_dir / "verdicts.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {csv_path} ({len(rows)} rows), {len(pooled_verdicts)} pooled verdicts")


pooled_verdicts: list[dict[str, Any]] = []


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--symbols", nargs="+", default=["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT"])
    ap.add_argument("--strategies", nargs="+", default=list_strategies(status="fetched"))
    ap.add_argument("--folds-json", default=str(DEFAULT_FOLDS))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--records-dir", default=str(DEFAULT_RECORDS))
    ap.add_argument("--pred-dir", default=str(DEFAULT_PRED))
    ap.add_argument("--n-trials", type=int, default=DEFAULT_N_TRIALS)
    ap.add_argument("--skip-rule", action="store_true")
    ap.add_argument("--skip-ml", action="store_true")
    args = ap.parse_args(argv)
    folds = json.loads(Path(args.folds_json).read_text(encoding="utf-8"))["folds"]
    rows: list[dict[str, Any]] = []
    if not args.skip_rule:
        rows.extend(_run_rule_matrix(args, folds))
    if not args.skip_ml:
        rows.extend(_run_ml_matrix(args, folds))
    _write_outputs(args, rows, folds)
    return 0 if any(r.get("status") == "ok" for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
