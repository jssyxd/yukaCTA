#!/usr/bin/env python
"""NautilusTrader backtest runner over governed Bybit data.

Produces per-symbol x fold metrics and two-layer reconciliation:

1. unit tape: fee/slippage/funding arithmetic vs the pure cost model (~1e-6);
2. full strategy: net return / Sharpe / turnover / trades / funding vs the
   legacy ``yuka.backtest`` reference with an explicit tolerance.

The window is intentionally guarded: pass a small ``--start``/``--end`` (or a
``--folds-json`` with small windows).  A full multi-month backtest is refused
unless ``--allow-large`` is given.

Usage::

    python tools/run_nautilus.py --symbols BTCUSDT \
        --start 2024-01-01T00:00:00Z --end 2024-01-04T00:00:00Z \
        --out reports/nautilus_smoke.json

Exit codes: 0 all slices reconciled, 1 reconciliation failure, 2 usage/data error.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Any

import numpy as np
import pandas as pd

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_REPO_ROOT, "src"))

from yuka.nautilus.costs import CostModel  # noqa: E402
from yuka.nautilus.runner import RECON_TOLERANCE, run_slice  # noqa: E402
from yuka.nautilus.strategy import runtime_info  # noqa: E402


def json_safe(obj: Any) -> Any:
    """Convert numpy/pandas/NaN values into JSON-serialisable Python objects."""
    if obj is None:
        return None
    if isinstance(obj, (str, bool, int)) and not isinstance(obj, np.generic):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, pd.DataFrame):
        return [json_safe(rec) for rec in obj.to_dict(orient="records")]
    if isinstance(obj, pd.Series):
        return json_safe(obj.to_dict())
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return json_safe(obj.tolist())
    return obj


def _load_folds(path: str | None, start: str | None, end: str | None) -> list[dict[str, Any]]:
    if path:
        with open(path, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
        folds = payload.get("folds", payload) if isinstance(payload, dict) else payload
        if not isinstance(folds, list) or not folds:
            raise ValueError("--folds-json must contain a non-empty 'folds' list")
        out = []
        for i, f in enumerate(folds):
            if not isinstance(f, dict) or "start" not in f or "end" not in f:
                raise ValueError(f"fold {i}: needs 'start' and 'end'")
            out.append(
                {
                    "name": str(f.get("name", f"fold{i}")),
                    "start": f["start"],
                    "end": f["end"],
                }
            )
        return out
    if not start or not end:
        raise ValueError("provide --start and --end (or --folds-json)")
    return [{"name": "full", "start": start, "end": end}]


def _symbols(values: list[str] | None) -> list[str]:
    raw = values or ["BTCUSDT"]
    out: list[str] = []
    for item in raw:
        for part in str(item).split(","):
            part = part.strip()
            if part and part not in out:
                out.append(part)
    if not out:
        raise ValueError("no symbols requested")
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="NautilusTrader governed-data backtest runner")
    p.add_argument("--symbols", nargs="+", default=None, help="space/comma separated symbols")
    p.add_argument("--timeframe", default="1h", choices=["1h", "4h"])
    p.add_argument("--start", default=None, help="UTC window start (bar close >= start)")
    p.add_argument("--end", default=None, help="UTC window end (bar close < end)")
    p.add_argument("--folds-json", default=None, help="JSON list of {name,start,end}")
    p.add_argument("--lake-dir", default=None, help="override YUKA_LAKE_DIR")
    p.add_argument("--aux-dir", default=None, help="override YUKA_AUX_DIR")
    p.add_argument("--path", default="rule", choices=["rule", "ml_direct", "ml_meta"])
    p.add_argument("--signal-file", default=None)
    p.add_argument("--meta-file", default=None)
    p.add_argument("--lookback", type=int, default=24)
    p.add_argument("--meta-threshold", type=float, default=0.5)
    p.add_argument("--sizing", default="full", choices=["full", "fixed", "vol_target"])
    p.add_argument("--target-vol", type=float, default=0.10)
    p.add_argument("--vol-window", type=int, default=720)
    p.add_argument("--max-leverage", type=float, default=1.0)
    p.add_argument("--cost-model", default="baseline", choices=["baseline", "legacy"])
    p.add_argument("--cost-multiplier", type=float, default=1.0)
    p.add_argument("--starting-balance", type=float, default=100000.0)
    p.add_argument("--max-bars", type=int, default=5000,
                   help="safety guard: refuse windows larger than this many bars")
    p.add_argument("--allow-large", action="store_true",
                   help="explicitly allow a window above --max-bars")
    p.add_argument("--no-cost-ladder", action="store_true")
    p.add_argument("--no-nautilus", action="store_true")
    p.add_argument("--out", default=None, help="write JSON report here")
    p.add_argument("--json", action="store_true", help="print JSON report to stdout")
    args = p.parse_args(argv)

    try:
        folds = _load_folds(args.folds_json, args.start, args.end)
        symbols = _symbols(args.symbols)
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        print(f"usage error: {exc}", file=sys.stderr)
        return 2

    base = CostModel() if args.cost_model == "baseline" else CostModel.legacy()
    model = base.scaled(args.cost_multiplier) if args.cost_multiplier != 1.0 else base

    report: dict[str, Any] = {
        "runner": "tools/run_nautilus.py",
        "runtime": runtime_info(),
        "config": {
            "symbols": symbols,
            "timeframe": args.timeframe,
            "folds": folds,
            "path": args.path,
            "sizing": args.sizing,
            "target_vol": args.target_vol,
            "vol_window": args.vol_window,
            "max_leverage": args.max_leverage,
            "cost_model": model.label,
            "fee_bps_one_way": model.fee_bps,
            "slippage_bps_one_way": model.slippage_bps,
            "starting_balance": args.starting_balance,
            "reconciliation_tolerance": RECON_TOLERANCE,
            "max_bars_guard": args.max_bars,
            "allow_large": bool(args.allow_large),
        },
        "results": [],
    }

    all_passed = True
    try:
        for symbol in symbols:
            for fold in folds:
                result = run_slice(
                    symbol,
                    args.timeframe,
                    start=fold["start"],
                    end=fold["end"],
                    fold_name=fold["name"],
                    lake_dir=args.lake_dir,
                    aux_dir=args.aux_dir,
                    path=args.path,
                    signal_file=args.signal_file,
                    meta_file=args.meta_file,
                    lookback=args.lookback,
                    meta_threshold=args.meta_threshold,
                    sizing=args.sizing,
                    target_vol=args.target_vol,
                    vol_window=args.vol_window,
                    max_leverage=args.max_leverage,
                    cost_model=model,
                    starting_balance=args.starting_balance,
                    include_cost_ladder=not args.no_cost_ladder,
                    include_nautilus=not args.no_nautilus,
                    max_bars=None if args.allow_large else args.max_bars,
                )
                report["results"].append(result)
                if not args.no_nautilus and not result["reconciliation"]["passed"]:
                    all_passed = False
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        print(f"data/runtime error: {exc}", file=sys.stderr)
        return 2

    report["summary"] = {
        "n_slices": len(report["results"]),
        "all_reconciled": bool(all_passed and not args.no_nautilus),
        "unit_tape_passed": bool(
            all(
                r.get("reconciliation", {}).get("unit_tape", {}).get("passed", False)
                for r in report["results"]
            )
        )
        if not args.no_nautilus
        else None,
    }

    safe = json_safe(report)
    if args.out:
        out_dir = os.path.dirname(os.path.abspath(args.out))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(safe, fh, indent=2, ensure_ascii=False, sort_keys=False)
    if args.json:
        print(json.dumps(safe, indent=2, ensure_ascii=False))
    else:
        print(
            f"ran {report['summary']['n_slices']} slice(s); "
            f"all_reconciled={report['summary']['all_reconciled']}"
        )
        for r in report["results"]:
            naut = r.get("nautilus", {})
            n_metrics = naut.get("metrics") or {}
            print(
                f"  {r['symbol']} {r['fold']}: bars={r['n_bars']} "
                f"ref_ret={r['reference'].get('total_return')} "
                f"naut_ret={n_metrics.get('total_return')} "
                f"recon={r.get('reconciliation', {}).get('passed')}"
            )
    if args.no_nautilus:
        return 0
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
