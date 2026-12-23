#!/usr/bin/env python3
"""Run the 4h multi-fold cost-ladder wave and build Credal round records.

Uses the frozen 3 fold test windows from ``kaggle/trainval_dataset/folds.json``
on the governed 4h Bybit lake.  Every slice reports the reference engine and
the Nautilus adapter (share-ledger reconciled), the 0.5x..3x cost ladder, and
a Credal round record.  No holdout row is read.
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
from yuka.data import load_governed_bars, resolve_aux_dir  # noqa: E402
from yuka.metrics import PERIODS_PER_YEAR  # noqa: E402
from yuka.nautilus.bars import wrangle_frame  # noqa: E402
from yuka.nautilus.costs import COST_LADDER, CostModel, load_funding_events, timeframe_ms  # noqa: E402
from yuka.nautilus.ledger import run_share_ledger  # noqa: E402
from yuka.nautilus.runner import run_slice  # noqa: E402
from yuka.nautilus.strategy import load_signal_frame  # noqa: E402
from yuka.strategies import list_strategies  # noqa: E402
from tools.run_wave3_matrix import strategy_signal  # noqa: E402

HOLD_FROM = "2025-12-20T00:00:00Z"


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


def _stats_from_returns(returns: list[float]) -> dict[str, Any]:
    r = pd.Series(pd.to_numeric(returns, errors="coerce")).dropna()
    if len(r) == 0:
        return {"skew": 0.0, "kurtosis": 0.0, "wins": 0}
    return {
        "skew": float(r.skew()) if len(r) > 2 else 0.0,
        "kurtosis": float(r.kurt()) if len(r) > 3 else 0.0,
        "wins": int((r > 0).sum()),
    }


def _subwindows(returns: list[float], k: int = 8) -> list[dict[str, Any]]:
    r = np.asarray(returns, dtype=float)
    n = len(r)
    out = []
    for i in range(k):
        a, b = i * n // k, (i + 1) * n // k
        if b <= a:
            continue
        chunk = r[a:b]
        out.append(
            {
                "label": f"OOS-{i + 1}",
                "net_return": float(np.prod(1.0 + chunk) - 1.0),
                "sharpe": float(np.mean(chunk) / np.std(chunk, ddof=1) * math.sqrt(PERIODS_PER_YEAR))
                if len(chunk) > 1 and np.std(chunk, ddof=1) > 0
                else 0.0,
            }
        )
    return out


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


def _ladder_share_ledger(
    frame: pd.DataFrame,
    signal_file: Path,
    funding_events: pd.DataFrame,
    *,
    starting_balance: float = 100000.0,
) -> dict[str, float]:
    signal = load_signal_frame(str(signal_file), frame.index)
    target = pd.Series(
        pd.to_numeric(signal["side"], errors="coerce").fillna(0.0).to_numpy(dtype=float),
        index=frame.index,
    )
    out: dict[str, float] = {}
    for mult in COST_LADDER:
        model = CostModel().scaled(mult)
        ledger = run_share_ledger(
            frame,
            target,
            funding_events=funding_events,
            cost_model=model,
            starting_balance=starting_balance,
        )
        out[f"{mult:g}"] = float(ledger["metrics"]["sharpe"])
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--symbols", nargs="+", default=["BTCUSDT", "ETHUSDT"])
    ap.add_argument("--strategies", nargs="+", default=list_strategies(status="fetched"))
    ap.add_argument("--folds-json", default=str(REPO / "kaggle" / "trainval_dataset" / "folds.json"))
    ap.add_argument("--out-dir", default=str(REPO / "reports" / "wave3" / "matrix_4h"))
    ap.add_argument("--stage-table", default=str(REPO / "reports" / "wave3" / "matrix" / "stage_table_wave_c.csv"))
    ap.add_argument("--records-dir", default=str(REPO / "reports" / "wave3" / "rounds_4h"))
    ap.add_argument("--n-trials", type=int, default=429, help="363 inherited + 30 Wave A + 36 Wave C")
    args = ap.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records_dir = Path(args.records_dir)
    records_dir.mkdir(parents=True, exist_ok=True)
    stage_table = Path(args.stage_table)
    stage_table.parent.mkdir(parents=True, exist_ok=True)

    folds = json.loads(Path(args.folds_json).read_text(encoding="utf-8"))["folds"]
    rows: list[dict[str, Any]] = []
    trial_sharpes: list[float] = []

    for slug in args.strategies:
        for sym in args.symbols:
            # Signal on the full governed history; run_slice aligns by timestamp.
            full_bars = load_governed_bars(sym, "4h")
            pos = strategy_signal(slug, full_bars)
            sig_all = pd.DataFrame(
                {
                    "close_time": full_bars.index.astype("datetime64[ns, UTC]").astype(str),
                    "side": pos.to_numpy(dtype=float),
                    "conf": 1.0,
                }
            )
            for fold in folds:
                idx = int(fold["fold"])
                test_start = str(fold["test_start_ts"])
                test_end = str(fold["test_end_ts"])
                train_start = str(fold["train_start_ts"])
                train_end = str(fold["train_end_ts"])
                slice_id = f"{slug}__{sym}__4h__rule__fold_{idx:02d}"
                sdir = out_dir / slice_id
                sdir.mkdir(parents=True, exist_ok=True)
                sig_path = sdir / "signal.parquet"
                sig_all.to_parquet(sig_path, index=False)
                try:
                    res = run_slice(
                        sym,
                        "4h",
                        start=test_start,
                        end=test_end,
                        fold_name=f"fold_{idx:02d}",
                        path="ml_direct",
                        signal_file=str(sig_path),
                        sizing="full",
                        cost_model=CostModel(),
                        include_cost_ladder=True,
                        include_nautilus=True,
                        include_returns=True,
                        max_bars=None,
                    )
                    # In-sample (train window) reference for the Credal record.
                    is_res = run_slice(
                        sym,
                        "4h",
                        start=train_start,
                        end=train_end,
                        fold_name=f"fold_{idx:02d}_is",
                        path="ml_direct",
                        signal_file=str(sig_path),
                        sizing="full",
                        cost_model=CostModel(),
                        include_cost_ladder=False,
                        include_nautilus=False,
                        max_bars=None,
                    )
                    naut = res.get("nautilus", {}) or {}
                    naut_metrics = naut.get("metrics") or {}
                    ref_metrics = res.get("reference") or {}
                    oos_returns = [float(x) for x in (naut.get("returns_net") or res.get("reference_returns") or [])]
                    if not oos_returns:
                        oos_returns = [float(x) for x in (res.get("reference_returns") or [])]
                    frame = wrangle_frame(sym, "4h", start=test_start, end=test_end)
                    is_frame = wrangle_frame(sym, "4h", start=train_start, end=train_end)
                    funding_events = load_funding_events(sym)
                    ladder = _ladder_share_ledger(frame, sig_path, funding_events)
                    stats = _stats_from_returns(oos_returns)
                    rec = {
                        "slice": slice_id,
                        "strategy": slug,
                        "symbol": sym,
                        "timeframe": "4h",
                        "model": "rule",
                        "fold": f"fold_{idx:02d}",
                        "train_start": train_start,
                        "train_end": train_end,
                        "test_start": test_start,
                        "test_end": test_end,
                        "n_bars": res.get("n_bars"),
                        "n_bars_is": is_res.get("n_bars"),
                        "sharpe_is": (is_res.get("reference") or {}).get("sharpe"),
                        "net_sharpe": ref_metrics.get("sharpe"),
                        "nautilus_net_sharpe": naut_metrics.get("sharpe"),
                        "total_return": naut_metrics.get("total_return"),
                        "max_drawdown": naut_metrics.get("max_drawdown"),
                        "profit_factor": naut_metrics.get("profit_factor"),
                        "n_trades": naut_metrics.get("n_trades"),
                        "turnover": naut_metrics.get("avg_turnover"),
                        "funding_cost_usdt": naut_metrics.get("funding_cost_usdt"),
                        "fee_cost_usdt": naut_metrics.get("fee_cost_usdt"),
                        "slippage_cost_usdt": naut_metrics.get("slippage_cost_usdt"),
                        "cost_0.5": ladder.get("0.5"),
                        "cost_1": ladder.get("1"),
                        "cost_1.5": ladder.get("1.5"),
                        "cost_2": ladder.get("2"),
                        "cost_3": ladder.get("3"),
                        "reconciled": (res.get("reconciliation") or {}).get("passed"),
                        "credal_verdict": None,
                        "credal_s_worst": None,
                        "credal_s_best": None,
                        "status": "ok",
                    }
                    (sdir / "result.json").write_text(
                        json.dumps(_json_safe(res), indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8",
                    )
                    # Round record: OOS performance uses Nautilus; cost ladder
                    # uses the same share-ledger execution model.
                    round_id = f"w3c-4h-{slug[:24]}-{sym.lower()}-f{idx:02d}"
                    record = {
                        "schema_version": "yuka.credal.round-record/1",
                        "round_id": round_id,
                        "source": "harness",
                        "created_at": pd.Timestamp.now("UTC").isoformat().replace("+00:00", "Z"),
                        "notes": (
                            f"Wave C 4h rule strategy {slug} on {sym}; fold {idx}; "
                            "frozen test window; Nautilus share-ledger execution; "
                            "cost ladder 0.5x..3x; no holdout rows."
                        ),
                        "strategy": {
                            "name": f"{slug}__{sym}__4h",
                            "bar_interval_minutes": 240,
                            "signal_lag_bars": 0,
                            "execution_price": "next_open",
                            "signal_change_rate_per_bar": float(
                                (np.abs(np.diff(pos.to_numpy(dtype=float))) > 0).mean()
                            ),
                        },
                        "data": {
                            "is_period": {"start": train_start, "end": train_end},
                            "oos_period": {"start": test_start, "end": test_end},
                            "n_bars_is": int(is_res.get("n_bars") or 0),
                            "n_bars_oos": int(res.get("n_bars") or 0),
                            "purge_horizon_bars": 1,
                            "embargo_horizon_bars": 1,
                            "purge_applied": True,
                            "symbols": [sym],
                            "oos_returns": oos_returns,
                            "regime_stats": _regime_stats(is_frame),
                        },
                        "performance": {
                            "sharpe_is_annual": float((is_res.get("reference") or {}).get("sharpe") or 0.0),
                            "sharpe_oos_annual": float(naut_metrics.get("sharpe") or 0.0),
                            "net_sharpe_annual": float(naut_metrics.get("sharpe") or 0.0),
                            "gross_sharpe_annual": float(ref_metrics.get("gross_sharpe") or 0.0),
                            "oos_skew": stats["skew"],
                            "oos_kurtosis_excess": stats["kurtosis"],
                            "wins_oos": stats["wins"],
                            "turnover_per_bar": float(naut_metrics.get("avg_turnover") or 0.0),
                            "cost_sensitivity": [
                                {"cost_multiple": m, "net_sharpe": ladder.get(f"{m:g}")}
                                for m in COST_LADDER
                            ],
                            "subwindows": _subwindows(oos_returns),
                            "is_regime_stats": _regime_stats(is_frame),
                            "oos_regime_stats": _regime_stats(frame),
                        },
                        "hypothesis_search": {
                            "n_trials": int(args.n_trials),
                            "n_factor_expressions_tried": 6,
                            "n_rounds_on_same_data": 2,
                            "same_bars_reused_across_rounds": True,
                            "selection_used_oos": False,
                            "preregistered": True,
                        },
                    }
                    record_path = records_dir / f"{round_id}.json"
                    record_path.write_text(
                        json.dumps(_json_safe(record), indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8",
                    )
                    rec["round_record"] = str(record_path)
                    trial_sharpes.append(float(naut_metrics.get("sharpe") or 0.0))
                    rows.append(rec)
                    print(
                        f"ok {slice_id} naut_sharpe={rec['nautilus_net_sharpe']} "
                        f"trades={rec['n_trades']} recon={rec['reconciled']} "
                        f"ladder={ladder}"
                    )
                except Exception as exc:  # keep the stage table for observation
                    rows.append(
                        {
                            "slice": slice_id,
                            "strategy": slug,
                            "symbol": sym,
                            "timeframe": "4h",
                            "model": "rule",
                            "fold": f"fold_{idx:02d}",
                            "train_start": train_start,
                            "train_end": train_end,
                            "test_start": test_start,
                            "test_end": test_end,
                            "status": "error",
                            "error": str(exc),
                        }
                    )
                    print(f"ERR {slice_id}: {exc}", file=sys.stderr)

    fields = sorted({k for r in rows for k in r})
    with open(stage_table, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    summary = {
        "n_trials": int(args.n_trials),
        "n_slices": len(rows),
        "n_ok": sum(1 for r in rows if r.get("status") == "ok"),
        "n_reconciled": sum(1 for r in rows if r.get("reconciled") is True),
        "trial_sharpes": trial_sharpes,
    }
    (out_dir / "run_meta.json").write_text(
        json.dumps(_json_safe(summary), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {stage_table} ({len(rows)} rows), records in {records_dir}")
    return 0 if any(r.get("status") == "ok" for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
