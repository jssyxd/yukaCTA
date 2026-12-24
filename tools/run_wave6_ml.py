#!/usr/bin/env python3
"""Wave 6 nine-asset ML backtest: Kaggle LightGBM predictions -> Nautilus.

Consumes the downloaded Kaggle fold predictions
(``reports/wave6/ml/kaggle/<tf>/predictions_fold*.parquet``) and replays every
(symbol, fold) test window through the Nautilus adapter
(``yuka.nautilus.runner.run_slice``) on the nine governed Wave 5 assets, with

  * the event-driven share ledger at every cost multiple (0.5x/1x/1.5x/2x/3x)
    plus a gross zero-cost reference,
  * the monthly-cluster bootstrap 95% LCB (``tools/wave5_lcb.py``),
  * a Credal review of one pooled round record per symbol,
  * an append-only trial ledger (``spec/trials/wave6_ml.jsonl``).

Nothing is fitted here.  A fold whose prediction file or symbol rows are
missing is an **error row**, never a silently dropped fold: the stage table
carries one row per (symbol, fold) that was requested.

The sealed holdout ``2025-12-20T00:00:00Z`` is never read: bars come from the
governed lake cut at the holdout start and every fold window is asserted to end
before it.

Outputs:
    reports/wave6/ml/<tf>/stage_table.csv
    reports/wave6/ml/<tf>/pooled_summary.csv
    reports/wave6/ml/<tf>/run_meta.json
    reports/wave6/ml/rounds/records/<round_id>.json
    reports/wave6/ml/rounds/verdicts_<tf>.{json,md}
    spec/trials/wave6_ml.jsonl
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
sys.path.insert(0, str(REPO / "tools"))

from yuka.backtest import run_backtest  # noqa: E402
from yuka.credal import review_record  # noqa: E402
from yuka.metrics import compute_metrics, periods_per_year_for_timeframe  # noqa: E402
from yuka.nautilus.bars import wrangle_frame  # noqa: E402
from yuka.nautilus.costs import COST_LADDER, CostModel, load_funding_events  # noqa: E402
from yuka.nautilus.ledger import run_share_ledger  # noqa: E402
from yuka.nautilus.runner import run_slice  # noqa: E402
from yuka.nautilus.strategy import load_signal_frame  # noqa: E402
from tools.trial_ledger import append_trial  # noqa: E402
from tools.wave5_lcb import monthly_cluster_bootstrap  # noqa: E402

HOLD_FROM = "2025-12-20T00:00:00Z"
BAR_MINUTES = {"1h": 60, "4h": 240}
ROUND_ID = "wave6-ml"
LEDGER = REPO / "spec" / "trials" / "wave6_ml.jsonl"
DEFAULT_SYMBOLS = [
    "BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT",
    "DOGEUSDT", "ADAUSDT", "LINKUSDT", "AVAXUSDT",
]
LCB_SEED = 20261224
LCB_ITERATIONS = 2000


def _json_safe(obj: Any) -> Any:
    if obj is None:
        return None
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, np.bool_):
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


def _pooled(returns: list[float], periods_per_year: int) -> dict[str, Any]:
    return compute_metrics(pd.Series(returns, dtype=float), periods_per_year=periods_per_year)


def _ladder(
    frame: pd.DataFrame,
    signal_path: Path,
    funding_events: pd.DataFrame,
    *,
    periods_per_year: int,
) -> dict[str, tuple[dict[str, Any], list[float]]]:
    """Event-driven share-ledger replay at every cost multiple + gross."""
    signal = load_signal_frame(str(signal_path), frame.index)
    target = pd.Series(
        pd.to_numeric(signal["side"], errors="coerce").fillna(0.0).to_numpy(dtype=float),
        index=frame.index,
    )
    out: dict[str, tuple[dict[str, Any], list[float]]] = {}
    for mult in COST_LADDER:
        model = CostModel().scaled(mult)
        ledger = run_share_ledger(
            frame, target,
            funding_events=funding_events,
            cost_model=model,
            starting_balance=100000.0,
            periods_per_year=periods_per_year,
        )
        rets = pd.Series(ledger["net_returns"], dtype=float).fillna(0.0).tolist()
        out[f"{mult:g}"] = (dict(ledger["metrics"]), rets)
    gross_model = CostModel(fee_bps=0.0, slippage_bps=0.0, label="gross_zero_fee_slip")
    ledger = run_share_ledger(
        frame, target,
        funding_events=funding_events,
        cost_model=gross_model,
        starting_balance=100000.0,
        periods_per_year=periods_per_year,
    )
    out["gross"] = (
        dict(ledger["metrics"]),
        pd.Series(ledger["net_returns"], dtype=float).fillna(0.0).tolist(),
    )
    return out


def _record(
    *,
    round_id: str,
    strategy_name: str,
    symbol: str,
    timeframe: str,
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
    stats = _returns_stats(returns)
    periods = periods_per_year_for_timeframe(timeframe)
    sharpe_oos = float(_pooled(returns, periods).get("sharpe", 0.0))
    return {
        "schema_version": "yuka.credal.round-record/1",
        "round_id": round_id,
        "source": "harness",
        "created_at": pd.Timestamp.now("UTC").isoformat().replace("+00:00", "Z"),
        "notes": notes,
        "strategy": {
            "name": strategy_name,
            "bar_interval_minutes": BAR_MINUTES[timeframe],
            "signal_lag_bars": 0,
            "execution_price": "next_open",
            "signal_change_rate_per_bar": float(change_rate),
        },
        "data": {
            "is_period": {"start": folds[0]["train_start_ts"], "end": folds[0]["train_end_ts"]},
            "oos_period": {"start": folds[0]["test_start_ts"], "end": folds[-1]["test_end_ts"]},
            "n_bars_is": int(n_bars_is),
            "n_bars_oos": int(len(returns)),
            "purge_horizon_bars": 49,
            "embargo_horizon_bars": 49,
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
            "subwindows": [
                {
                    "label": f"fold_{i:02d}",
                    "net_return": float(np.prod(1.0 + np.asarray(r, dtype=float)) - 1.0) if r else 0.0,
                }
                for i, r in enumerate(fold_returns)
            ],
            "is_regime_stats": _regime_stats(is_frame),
            "oos_regime_stats": _regime_stats(oos_frame),
        },
        "hypothesis_search": {
            "n_trials": int(n_trials),
            "n_factor_expressions_tried": 7,
            "n_rounds_on_same_data": 5,
            "same_bars_reused_across_rounds": True,
            "selection_used_oos": False,
            "preregistered": True,
        },
    }


def _review(record: dict[str, Any], rec_path: Path, lcb: dict[str, Any]) -> dict[str, Any] | None:
    """Credal review of one pooled record; a contract failure is an error."""
    try:
        verdict = review_record(record)
    except Exception as exc:
        print(f"ERR credal {rec_path.name}: {exc}", file=sys.stderr)
        return None
    verdict["provenance"]["record_path"] = str(rec_path)
    verdict["provenance"]["slice_type"] = "pooled"
    verdict["lcb"] = _json_safe(lcb)
    return verdict


def _ledger_trial_count() -> int:
    if not LEDGER.exists():
        return 0
    n = 0
    with open(LEDGER, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("record_type", "trial") == "trial":
                n += 1
    return n


def _prior_ledger_trial_count() -> int:
    """Count every existing trial ledger except this wave's own ledger."""
    total = 0
    trials_dir = REPO / "spec" / "trials"
    for path in sorted(trials_dir.glob("*.jsonl")):
        if path == LEDGER:
            continue
        if not path.exists():
            continue
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if row.get("record_type", "trial") == "trial":
                    total += 1
    return total


def _total_trials(prior: int) -> int:
    """Search size seen by Credal: every prior ledger plus this wave's trials."""
    return int(prior) + _ledger_trial_count()


def _trial(args: argparse.Namespace, **kwargs: Any) -> None:
    if getattr(args, "no_ledger", False):
        return
    append_trial(LEDGER, round_id=ROUND_ID, **kwargs)


def run_ml(args: argparse.Namespace, folds: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    pooled_verdicts: list[dict[str, Any]] = []
    records_dir = Path(args.records_dir) / "records"
    records_dir.mkdir(parents=True, exist_ok=True)
    periods = periods_per_year_for_timeframe(args.timeframe)
    pred_dir = Path(args.pred_dir)
    strategy = f"yuka_lgbm_{args.timeframe}"

    by_fold: dict[int, pd.DataFrame] = {}
    missing_files: list[str] = []
    for fold in folds:
        idx = int(fold["fold"])
        pfile = pred_dir / f"predictions_fold{idx}.parquet"
        if not pfile.exists():
            missing_files.append(str(pfile))
            continue
        by_fold[idx] = pd.read_parquet(pfile)
    if missing_files:
        print(
            f"ERR missing {len(missing_files)} Kaggle prediction file(s): "
            + ", ".join(missing_files),
            file=sys.stderr,
        )

    for sym in args.symbols:
        pooled_returns: list[float] = []
        pooled_ts: list[str] = []
        pooled_fold_returns: list[list[float]] = []
        pooled_ladders: dict[str, list[float]] = {f"{m:g}": [] for m in COST_LADDER}
        pooled_gross: list[float] = []
        fold_turnovers: list[float] = []
        change_rates: list[float] = []
        oos_frames: list[pd.DataFrame] = []
        fold_rows: list[dict[str, Any]] = []
        val_sharpes: list[float] = []
        is_frame: pd.DataFrame | None = None

        for fold in folds:
            idx = int(fold["fold"])
            sdir = Path(args.out_dir) / f"yuka_lgbm__{sym}__{args.timeframe}__ml_direct__fold_{idx:02d}"
            sdir.mkdir(parents=True, exist_ok=True)
            pred = by_fold.get(idx)
            try:
                if pred is None:
                    raise FileNotFoundError(
                        f"missing Kaggle predictions for fold {idx} in {pred_dir}"
                    )
                sp = pred[(pred["symbol"] == sym) & (pred["split"] == "test")].copy()
                if len(sp) == 0:
                    raise RuntimeError(f"{sym} has no test rows in fold {idx} predictions")
                sp["ts"] = pd.to_datetime(sp["close_time"], utc=True)
                sp = sp.sort_values("ts")
                if sp["ts"].duplicated().any():
                    raise RuntimeError(f"{sym} fold {idx}: duplicate prediction timestamps")
                sig = pd.DataFrame(
                    {
                        "close_time": sp["ts"].astype(str).to_numpy(),
                        "side": np.sign(
                            pd.to_numeric(sp["prediction"], errors="coerce")
                            .fillna(0.0)
                            .to_numpy(dtype=float)
                        ),
                        "conf": 1.0,
                    }
                )
                sig_path = sdir / "signal.parquet"
                sig.to_parquet(sig_path, index=False)
                frame = wrangle_frame(
                    sym, args.timeframe,
                    start=fold["test_start_ts"], end=fold["test_end_ts"],
                    lake_dir=args.lake_dir, aux_dir=args.aux_dir,
                )
                if len(frame) == 0:
                    raise RuntimeError("empty test frame")
                if _utc(fold["test_end_ts"]) > _utc(HOLD_FROM):
                    raise RuntimeError("fold test window reaches the sealed holdout")
                oos_frames.append(frame)
                test_sig = load_signal_frame(str(sig_path), frame.index)
                change_rates.append(
                    float(np.abs(np.diff(test_sig["side"].to_numpy(dtype=float))).mean())
                    if len(test_sig) > 1 else 0.0
                )
                res = run_slice(
                    sym, args.timeframe,
                    start=fold["test_start_ts"], end=fold["test_end_ts"],
                    fold_name=f"fold_{idx:02d}",
                    lake_dir=args.lake_dir, aux_dir=args.aux_dir,
                    path="ml_direct", signal_file=str(sig_path),
                    sizing="full", cost_model=CostModel(),
                    include_cost_ladder=False, include_nautilus=True,
                    include_returns=True, max_bars=None,
                )
                recon = res.get("reconciliation") or {}
                if not recon.get("passed"):
                    raise RuntimeError(f"reconciliation failed: {recon}")
                naut = res.get("nautilus") or {}
                nm = naut.get("metrics") or {}
                oos_rets = [
                    float(x)
                    for x in (naut.get("returns_net") or res.get("reference_returns") or [])
                ]
                if len(oos_rets) != len(frame):
                    raise RuntimeError(f"returns length {len(oos_rets)} != bars {len(frame)}")
                funding_events = load_funding_events(sym, aux_dir=args.aux_dir)
                lad = _ladder(frame, sig_path, funding_events, periods_per_year=periods)
                for mult in COST_LADDER:
                    pooled_ladders[f"{mult:g}"].extend(lad[f"{mult:g}"][1])
                pooled_gross.extend(lad["gross"][1])
                pooled_returns.extend(oos_rets)
                pooled_ts.extend([str(x) for x in frame.index])
                pooled_fold_returns.append(oos_rets)
                fold_turnovers.append(float(nm.get("avg_turnover") or 0.0))
                if is_frame is None:
                    is_frame = wrangle_frame(
                        sym, args.timeframe,
                        start=folds[0]["train_start_ts"], end=folds[0]["train_end_ts"],
                        lake_dir=args.lake_dir, aux_dir=args.aux_dir,
                    )
                val_frame = wrangle_frame(
                    sym, args.timeframe,
                    start=fold["val_start_ts"], end=fold["val_end_ts"],
                    lake_dir=args.lake_dir, aux_dir=args.aux_dir,
                )
                vp = pred[(pred["symbol"] == sym) & (pred["split"] == "val")].copy()
                vsig = pd.DataFrame(index=val_frame.index, data={"side": 0.0, "conf": 1.0})
                if len(vp):
                    vp["ts"] = pd.to_datetime(vp["close_time"], utc=True)
                    vp = vp.sort_values("ts").set_index("ts")
                    vs = pd.Series(
                        pd.to_numeric(vp["prediction"], errors="coerce").fillna(0.0),
                        index=vp.index,
                    ).reindex(val_frame.index).fillna(0.0)
                    vsig["side"] = np.sign(vs.to_numpy(dtype=float))
                val_res = run_backtest(
                    val_frame, vsig,
                    fee_bps=CostModel().fee_bps,
                    slippage_bps=CostModel().slippage_bps,
                    funding_rate=None,
                    sizing="full", cost_model="taker", periods_per_year=periods,
                )
                val_sharpes.append(float((val_res.get("metrics") or {}).get("sharpe") or 0.0))
                row = {
                    "slice": sdir.name,
                    "strategy": strategy,
                    "symbol": sym,
                    "timeframe": args.timeframe,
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
                    "n_prediction_rows": int(len(sp)),
                    "sharpe_is": val_sharpes[-1],
                    "net_sharpe": (res.get("reference") or {}).get("sharpe"),
                    "nautilus_net_sharpe": nm.get("sharpe"),
                    "total_return": nm.get("total_return"),
                    "max_drawdown": nm.get("max_drawdown"),
                    "profit_factor": nm.get("profit_factor"),
                    "n_trades": nm.get("n_trades"),
                    "turnover": nm.get("avg_turnover"),
                    "funding_cost_usdt": nm.get("funding_cost_usdt"),
                    "fee_cost_usdt": nm.get("fee_cost_usdt"),
                    "slippage_cost_usdt": nm.get("slippage_cost_usdt"),
                    "signal_change_rate": change_rates[-1],
                    "reconciled": bool(recon.get("passed")),
                    "status": "ok",
                }
                for mult in COST_LADDER:
                    row[f"cost_{mult:g}"] = float(lad[f"{mult:g}"][0].get("sharpe", 0.0))
                row["cost_gross"] = float(lad["gross"][0].get("sharpe", 0.0))
                fold_rows.append(row)
                rows.append(row)
                _trial(
                    args,
                    symbol=sym,
                    strategy=strategy,
                    params={
                        "timeframe": args.timeframe,
                        "model": "ml_direct",
                        "fold": f"fold_{idx:02d}",
                        "n_folds": len(folds),
                        "test_start": fold["test_start_ts"],
                        "test_end": fold["test_end_ts"],
                        "kernel": args.kernel_slug,
                    },
                    train_net_sharpe=row.get("nautilus_net_sharpe"),
                    turnover_per_bar=row.get("turnover"),
                    status="ok",
                    role=f"wave6_{args.timeframe}_ml_fold",
                    extra={"n_trials_total": _total_trials(args.prior_n_trials)},
                )
                print(
                    f"ok {sdir.name} sharpe={nm.get('sharpe')} trades={nm.get('n_trades')} "
                    f"bars={len(frame)}"
                )
            except Exception as exc:
                blowup = "equity must stay positive" in str(exc)
                rows.append({
                    "slice": sdir.name, "strategy": strategy, "symbol": sym,
                    "timeframe": args.timeframe, "model": "ml_direct",
                    "fold": f"fold_{idx:02d}",
                    "status": "blowup" if blowup else "error",
                    "error": str(exc)[:400],
                })
                print(f"ERR {sdir.name}: {exc}", file=sys.stderr)
                _trial(
                    args,
                    symbol=sym,
                    strategy=strategy,
                    params={
                        "timeframe": args.timeframe,
                        "model": "ml_direct",
                        "fold": f"fold_{idx:02d}",
                        "n_folds": len(folds),
                        "kernel": args.kernel_slug,
                    },
                    status="blowup" if blowup else "error",
                    error=str(exc)[:400],
                    role=f"wave6_{args.timeframe}_ml_fold",
                    extra={"n_trials_total": _total_trials(args.prior_n_trials)},
                )

        if not pooled_returns or is_frame is None:
            print(f"ERR {sym}/{args.timeframe}: no fold produced pooled returns", file=sys.stderr)
            continue

        round_id = f"w6-{args.timeframe}-lgbm-{sym.lower()}-pooled"
        ladder_pool = {
            f"{m:g}": float(_pooled(pooled_ladders[f"{m:g}"], periods).get("sharpe", 0.0))
            for m in COST_LADDER
        }
        gross_sharpe = float(_pooled(pooled_gross, periods).get("sharpe", 0.0))
        lcb = monthly_cluster_bootstrap(
            pooled_returns, pooled_ts,
            periods_per_year=periods,
            n_iter=LCB_ITERATIONS, seed=LCB_SEED,
        )
        record = _record(
            round_id=round_id,
            strategy_name=f"{strategy}__{sym}",
            symbol=sym,
            timeframe=args.timeframe,
            folds=folds,
            returns=pooled_returns,
            fold_returns=pooled_fold_returns,
            sharpe_is=float(np.mean(val_sharpes)) if val_sharpes else 0.0,
            gross_sharpe=gross_sharpe,
            ladder=ladder_pool,
            turnover_per_bar=float(np.mean(fold_turnovers)) if fold_turnovers else 0.0,
            change_rate=float(np.mean(change_rates)) if change_rates else 0.0,
            is_frame=is_frame,
            oos_frame=pd.concat(oos_frames) if oos_frames else is_frame,
            n_bars_is=len(is_frame),
            n_trials=_total_trials(args.prior_n_trials),
            notes=(
                f"Wave 6 {args.timeframe} nine-asset rolling LightGBM on {sym}; Kaggle kernel "
                f"{args.kernel_slug}; {len(fold_rows)}/{len(folds)} folds pooled; "
                "Nautilus adapter + event-driven share ledger; monthly-cluster bootstrap "
                "LCB; no holdout rows."
            ),
        )
        rec_path = records_dir / f"{round_id}.json"
        rec_path.write_text(
            json.dumps(_json_safe(record), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        verdict = _review(record, rec_path, lcb)
        if verdict is None:
            continue
        pooled_verdicts.append(verdict)
        for row in fold_rows:
            row["pooled_round_record"] = str(rec_path)
            row["credal_verdict"] = verdict.get("verdict")
            row["credal_s_worst"] = verdict.get("credal_sharpe_lower")
            row["credal_s_best"] = verdict.get("credal_sharpe_upper")
            row["credal_dsr"] = verdict.get("deflated_sharpe_probability")
            row["credal_adjusted_p"] = verdict.get("adjusted_p_value")
            row["pooled_sharpe"] = verdict.get("point_sharpe")
            row["lcb_sharpe"] = lcb.get("lcb_sharpe")
            row["lcb_mean_return_per_bar"] = lcb.get("lcb_mean_return_per_bar")
            row["lcb_n_clusters"] = lcb.get("n_clusters")
            row["lcb_underpowered"] = lcb.get("underpowered")
            for m in COST_LADDER:
                row[f"pooled_cost_{m:g}"] = ladder_pool[f"{m:g}"]
        _trial(
            args,
            symbol=sym,
            strategy=strategy,
            params={
                "timeframe": args.timeframe,
                "model": "ml_direct",
                "scope": "pooled",
                "n_folds": len(folds),
                "kernel": args.kernel_slug,
            },
            train_net_sharpe=verdict.get("point_sharpe"),
            turnover_per_bar=record["performance"]["turnover_per_bar"],
            status="ok",
            role=f"wave6_{args.timeframe}_ml_pooled",
            extra={
                "credal_verdict": verdict.get("verdict"),
                "credal_s_worst": verdict.get("credal_sharpe_lower"),
                "lcb_sharpe": lcb.get("lcb_sharpe"),
                "n_trials_total": _total_trials(args.prior_n_trials),
                "record": str(rec_path),
            },
        )
        print(
            f"OK pooled {round_id} sharpe={verdict.get('point_sharpe')} "
            f"verdict={verdict.get('verdict')} lcb_sharpe={lcb.get('lcb_sharpe')} "
            f"clusters={lcb.get('n_clusters')} folds={len(fold_rows)}/{len(folds)}"
        )
    return rows, pooled_verdicts


def write_outputs(
    args: argparse.Namespace,
    rows: list[dict[str, Any]],
    pooled_verdicts: list[dict[str, Any]],
    folds: list[dict[str, Any]],
) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "stage_table.csv"
    fields = sorted({k for r in rows for k in r})
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    pooled_rows = []
    for v in pooled_verdicts:
        lcb = v.get("lcb") or {}
        pooled_rows.append({
            "round_id": v.get("provenance", {}).get("round_id"),
            "timeframe": args.timeframe,
            "point_sharpe": v.get("point_sharpe"),
            "credal_s_worst": v.get("credal_sharpe_lower"),
            "credal_s_best": v.get("credal_sharpe_upper"),
            "dsr": v.get("deflated_sharpe_probability"),
            "adjusted_p": v.get("adjusted_p_value"),
            "verdict": v.get("verdict"),
            "lcb_sharpe": lcb.get("lcb_sharpe"),
            "lcb_mean_return_per_bar": lcb.get("lcb_mean_return_per_bar"),
            "lcb_n_clusters": lcb.get("n_clusters"),
            "lcb_underpowered": lcb.get("underpowered"),
        })
    if pooled_rows:
        pfields = sorted({k for r in pooled_rows for k in r})
        with open(out_dir / "pooled_summary.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=pfields)
            w.writeheader()
            w.writerows(pooled_rows)
    (out_dir / "run_meta.json").write_text(
        json.dumps(_json_safe({
            "round_id": ROUND_ID,
            "timeframe": args.timeframe,
            "n_trials_prior": args.prior_n_trials,
            "n_trials_total": _total_trials(args.prior_n_trials),
            "n_folds": len(folds),
            "n_slices": len(rows),
            "n_ok": sum(1 for r in rows if r.get("status") == "ok"),
            "n_reconciled": sum(1 for r in rows if r.get("reconciled") is True),
            "n_errors": sum(1 for r in rows if r.get("status") in ("error", "blowup")),
            "n_blowups": sum(1 for r in rows if r.get("status") == "blowup"),
            "errors": [
                {"slice": r.get("slice"), "error": r.get("error")}
                for r in rows if r.get("status") in ("error", "blowup")
            ],
            "symbols": args.symbols,
            "pred_dir": args.pred_dir,
            "folds_source": args.folds_json,
            "lake_dir": args.lake_dir,
            "aux_dir": args.aux_dir,
            "kernel_slug": args.kernel_slug,
            "lcb": {
                "method": "monthly-cluster bootstrap",
                "iterations": LCB_ITERATIONS,
                "seed": LCB_SEED,
            },
            "holdout_excluded": True,
        }), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    records_dir = Path(args.records_dir)
    records_dir.mkdir(parents=True, exist_ok=True)
    (records_dir / f"verdicts_{args.timeframe}.json").write_text(
        json.dumps(_json_safe(pooled_verdicts), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    lines = [
        f"# Wave 6 nine-asset ML Credal verdicts ({args.timeframe})",
        "",
        "Pooled OOS over the reused Wave 5 rolling folds of the "
        f"`{args.timeframe}` nine-asset dataset.",
        "S_worst is the worst-case credal lower Sharpe; the verdict is driven by it.",
        "LCB is the 5th percentile of the monthly-cluster bootstrap Sharpe distribution.",
        "",
        "| round | point Sharpe | S_worst | S_best | LCB Sharpe | clusters | DSR | adj p | verdict |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for v in pooled_verdicts:
        lcb = v.get("lcb") or {}
        lines.append(
            f"| {v.get('provenance', {}).get('round_id', '')} | {v.get('point_sharpe')} | "
            f"{v.get('credal_sharpe_lower')} | {v.get('credal_sharpe_upper')} | "
            f"{lcb.get('lcb_sharpe')} | {lcb.get('n_clusters')} | "
            f"{v.get('deflated_sharpe_probability')} | "
            f"{v.get('adjusted_p_value')} | {v.get('verdict')} |"
        )
    (records_dir / f"verdicts_{args.timeframe}.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print(f"wrote {csv_path} ({len(rows)} rows), {len(pooled_verdicts)} pooled verdicts")


def merge_outputs(root: Path) -> int:
    """Combine the per-timeframe stage tables, pooled summaries and verdicts."""
    stage_rows: list[dict[str, Any]] = []
    pooled_rows: list[dict[str, Any]] = []
    verdicts: list[dict[str, Any]] = []
    for tf in sorted(BAR_MINUTES):
        stage = root / tf / "stage_table.csv"
        if stage.exists():
            with open(stage, newline="", encoding="utf-8") as fh:
                stage_rows.extend(csv.DictReader(fh))
        pooled = root / tf / "pooled_summary.csv"
        if pooled.exists():
            with open(pooled, newline="", encoding="utf-8") as fh:
                pooled_rows.extend(csv.DictReader(fh))
        vpath = root / "rounds" / f"verdicts_{tf}.json"
        if vpath.exists():
            verdicts.extend(json.loads(vpath.read_text(encoding="utf-8")))
    if stage_rows:
        fields = sorted({k for r in stage_rows for k in r})
        with open(root / "stage_table.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            w.writerows(stage_rows)
    if pooled_rows:
        fields = sorted({k for r in pooled_rows for k in r})
        with open(root / "pooled_summary.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            w.writerows(pooled_rows)
    records_dir = root / "rounds"
    records_dir.mkdir(parents=True, exist_ok=True)
    (records_dir / "verdicts.json").write_text(
        json.dumps(_json_safe(verdicts), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    lines = [
        "# Wave 6 nine-asset ML Credal verdicts (1h + 4h)",
        "",
        "Pooled OOS over the reused Wave 5 rolling folds of the nine-asset dataset.",
        "S_worst is the worst-case credal lower Sharpe; the verdict is driven by it.",
        "LCB is the 5th percentile of the monthly-cluster bootstrap Sharpe distribution.",
        "",
        "| round | point Sharpe | S_worst | S_best | LCB Sharpe | clusters | DSR | adj p | verdict |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for v in verdicts:
        lcb = v.get("lcb") or {}
        lines.append(
            f"| {v.get('provenance', {}).get('round_id', '')} | {v.get('point_sharpe')} | "
            f"{v.get('credal_sharpe_lower')} | {v.get('credal_sharpe_upper')} | "
            f"{lcb.get('lcb_sharpe')} | {lcb.get('n_clusters')} | "
            f"{v.get('deflated_sharpe_probability')} | "
            f"{v.get('adjusted_p_value')} | {v.get('verdict')} |"
        )
    (records_dir / "verdicts.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"merged {len(stage_rows)} stage rows, {len(pooled_rows)} pooled rows, "
          f"{len(verdicts)} verdicts under {root}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--timeframe", choices=sorted(BAR_MINUTES), default=None)
    ap.add_argument(
        "--merge-outputs",
        action="store_true",
        help="combine the per-timeframe outputs under reports/wave6/ml",
    )
    ap.add_argument("--symbols", nargs="+", default=DEFAULT_SYMBOLS)
    ap.add_argument("--folds-json", default=None)
    ap.add_argument("--pred-dir", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--records-dir", default=str(REPO / "reports" / "wave6" / "ml" / "rounds"))
    ap.add_argument("--lake-dir", default=str(REPO / "data" / "wave5" / "governed"))
    ap.add_argument("--aux-dir", default=str(REPO / "data" / "wave5" / "aux"))
    ap.add_argument("--kernel-slug", default=None)
    ap.add_argument("--prior-n-trials", type=int, default=None)
    ap.add_argument("--limit-folds", type=int, default=None)
    ap.add_argument("--no-ledger", action="store_true", help="do not append trial rows")
    args = ap.parse_args(argv)
    if args.prior_n_trials is None:
        args.prior_n_trials = _prior_ledger_trial_count()
    if args.merge_outputs:
        return merge_outputs(REPO / "reports" / "wave6" / "ml")
    if args.timeframe is None:
        ap.error("--timeframe is required unless --merge-outputs is given")
    tf = args.timeframe
    args.folds_json = args.folds_json or str(REPO / "reports" / "wave5" / f"folds_{tf}.json")
    args.pred_dir = args.pred_dir or str(REPO / "reports" / "wave6" / "ml" / "kaggle" / tf)
    args.out_dir = args.out_dir or str(REPO / "reports" / "wave6" / "ml" / tf)
    args.kernel_slug = args.kernel_slug or f"opclown1/yukacta-wave6-9assets-{tf}-train"
    folds = json.loads(Path(args.folds_json).read_text(encoding="utf-8"))["folds"]
    if args.limit_folds:
        folds = folds[: args.limit_folds]
    rows, pooled_verdicts = run_ml(args, folds)
    write_outputs(args, rows, pooled_verdicts, folds)
    return 0 if any(r.get("status") == "ok" for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
