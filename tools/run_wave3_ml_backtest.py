#!/usr/bin/env python3
"""Backtest downloaded Kaggle LightGBM predictions on the fold test windows.

Reads ``reports/wave3/kaggle/run2/predictions_fold*.parquet`` plus
``kaggle/trainval_dataset/folds.json`` and writes per-slice results into the
matrix stage table. Does not fit or retrain anything.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from yuka.nautilus.costs import CostModel  # noqa: E402
from yuka.nautilus.runner import run_slice  # noqa: E402


def main() -> int:
    folds = json.loads((REPO / "kaggle/trainval_dataset/folds.json").read_text())["folds"]
    pred_dir = REPO / "reports/wave3/kaggle/run2"
    out_dir = REPO / "reports/wave3/matrix"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for fold in folds:
        i = int(fold["fold"])
        pfile = pred_dir / f"predictions_fold{i}.parquet"
        if not pfile.exists():
            print(f"missing {pfile}", file=sys.stderr)
            continue
        pred = pd.read_parquet(pfile)
        pred = pred[pred["split"] == "test"].copy()
        pred["ts"] = pd.to_datetime(pred["close_time"], utc=True)
        for sym in sorted(pred["symbol"].dropna().unique()):
            sp = pred[pred["symbol"] == sym].sort_values("ts")
            slice_id = f"yuka_lgbm__{sym}__1h__ml_direct__fold_{i:02d}"
            sdir = out_dir / slice_id
            sdir.mkdir(parents=True, exist_ok=True)
            sig = sp[["ts", "prediction"]].rename(columns={"ts": "close_time"})
            sig["side"] = (sig["prediction"] > 0).astype(int) - (sig["prediction"] < 0).astype(int)
            sig["conf"] = 1.0
            sig_path = sdir / "signal.parquet"
            sig[["close_time", "side", "conf"]].to_parquet(sig_path, index=False)
            try:
                res = run_slice(
                    sym,
                    "1h",
                    start=fold["test_start_ts"],
                    end=fold["test_end_ts"],
                    fold_name=f"fold_{i:02d}",
                    path="ml_direct",
                    signal_file=str(sig_path),
                    sizing="full",
                    cost_model=CostModel(),
                    include_cost_ladder=False,
                    include_nautilus=True,
                    max_bars=None,
                )
                (sdir / "result.json").write_text(
                    json.dumps(res, indent=2, default=str, sort_keys=True) + "\n",
                    encoding="utf-8",
                )
                m = res.get("reference", {}) or {}
                nm = (res.get("nautilus") or {}).get("metrics") or {}
                rows.append(
                    {
                        "slice": slice_id,
                        "strategy": "yuka_lgbm",
                        "symbol": sym,
                        "timeframe": "1h",
                        "model": "ml_direct",
                        "fold": f"fold_{i:02d}",
                        "start": fold["test_start_ts"],
                        "end": fold["test_end_ts"],
                        "n_bars": res.get("n_bars"),
                        "net_sharpe": m.get("sharpe"),
                        "nautilus_net_sharpe": nm.get("sharpe"),
                        "total_return": m.get("total_return"),
                        "max_drawdown": m.get("max_drawdown"),
                        "turnover": m.get("avg_turnover"),
                        "n_trades": m.get("n_trades"),
                        "status": "ok",
                        "reconciled": res.get("reconciliation", {}).get("passed"),
                    }
                )
                print(f"ok {slice_id} sharpe={m.get('sharpe')} trades={m.get('n_trades')} recon={rows[-1]['reconciled']}")
            except Exception as exc:
                rows.append(
                    {
                        "slice": slice_id,
                        "strategy": "yuka_lgbm",
                        "symbol": sym,
                        "timeframe": "1h",
                        "model": "ml_direct",
                        "fold": f"fold_{i:02d}",
                        "start": fold["test_start_ts"],
                        "end": fold["test_end_ts"],
                        "status": "error",
                        "error": str(exc),
                    }
                )
                print(f"ERR {slice_id}: {exc}", file=sys.stderr)
    # Merge into existing TV stage table.
    stage_path = out_dir / "stage_table.csv"
    existing = []
    if stage_path.exists():
        existing = list(csv.DictReader(open(stage_path, encoding="utf-8")))
    # Drop previous yuka_lgbm rows, then append latest.
    existing = [r for r in existing if r.get("strategy") != "yuka_lgbm"]
    all_rows = existing + rows
    fields = sorted({k for r in all_rows for k in r})
    with open(stage_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(all_rows)
    print(f"wrote {stage_path} total={len(all_rows)} ml={len(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
