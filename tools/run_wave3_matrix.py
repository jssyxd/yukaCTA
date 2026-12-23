#!/usr/bin/env python3
"""Run a Wave 3 strategy x symbol x timeframe slice matrix.

Each slice generates a causal TV-strategy signal (position at bar close, filled
at the next open by Nautilus), writes a signal parquet, calls the Nautilus
adapter, and appends one row to the stage table.

The first run is a compact Wave A observation pass (one latest fold window)
before expanding the matrix; it is not a promotion or holdout read.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from yuka.data import load_governed_bars  # noqa: E402
from yuka.nautilus.costs import CostModel  # noqa: E402
from yuka.nautilus.runner import run_slice  # noqa: E402
import yuka.strategies as S  # noqa: E402
from yuka.strategies import btc_volume_breakout  # noqa: E402


def strategy_signal(slug: str, bars: pd.DataFrame) -> pd.Series:
    """Causal position-at-close series used as ``side`` for Nautilus.

    ``position`` is state after the bar's open fill; feeding it at the bar close
    means Nautilus executes at the next open (one bar slower than internal
    stop/fill state). This is documented and is intentionally causal.
    """
    if slug == btc_volume_breakout.SLUG and len(bars.index) > 1:
        step = bars.index[1] - bars.index[0]
        if step < pd.Timedelta(hours=4):
            out = btc_volume_breakout.run_on_1h(bars)
        else:
            out = S.run_strategy(slug, bars)
    else:
        out = S.run_strategy(slug, bars)
    pos = pd.to_numeric(out["position"], errors="coerce").fillna(0.0)
    return pos.clip(-1, 1)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--symbols", nargs="+", default=["BTCUSDT", "ETHUSDT"])
    ap.add_argument("--timeframes", nargs="+", default=["1h", "4h"], choices=["1h", "4h"])
    ap.add_argument("--strategies", nargs="+", default=S.list_strategies(status="fetched"))
    ap.add_argument("--start", default="2025-09-20T00:00:00Z")
    ap.add_argument("--end", default="2025-12-20T00:00:00Z")
    ap.add_argument("--out-dir", default=str(REPO / "reports" / "wave3" / "matrix"))
    ap.add_argument("--no-nautilus", action="store_true")
    ap.add_argument("--no-cost-ladder", action="store_true")
    args = ap.parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for slug in args.strategies:
        for sym in args.symbols:
            for tf in args.timeframes:
                slice_id = f"{slug}__{sym}__{tf}__rule__latest_fold"
                sdir = out_dir / slice_id
                sdir.mkdir(parents=True, exist_ok=True)
                try:
                    bars = load_governed_bars(sym, tf, start=None, end=None)
                    pos = strategy_signal(slug, bars)
                    # Align signal to the evaluation window; the runner also
                    # aligns by timestamp.
                    sig = pd.DataFrame(
                        {
                            "close_time": bars.index.astype("datetime64[ns, UTC]").astype(str),
                            "side": pos.to_numpy(dtype=float),
                            "conf": 1.0,
                        }
                    )
                    sig_path = sdir / "signal.parquet"
                    sig.to_parquet(sig_path, index=False)
                    res = run_slice(
                        sym,
                        tf,
                        start=args.start,
                        end=args.end,
                        fold_name="latest_fold",
                        path="ml_direct",
                        signal_file=str(sig_path),
                        sizing="full",
                        cost_model=CostModel(),
                        include_cost_ladder=not args.no_cost_ladder,
                        include_nautilus=not args.no_nautilus,
                        max_bars=None,
                    )
                    (sdir / "result.json").write_text(
                        json.dumps(res, indent=2, default=str, sort_keys=True) + "\n",
                        encoding="utf-8",
                    )
                    m = res.get("reference", {}) or res.get("metrics", {})
                    nm = (res.get("nautilus") or {}).get("metrics") or {}
                    rows.append(
                        {
                            "slice": slice_id,
                            "strategy": slug,
                            "symbol": sym,
                            "timeframe": tf,
                            "model": "rule",
                            "fold": "latest_fold",
                            "start": args.start,
                            "end": args.end,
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
                except Exception as exc:  # keep matrix rows for observation
                    rows.append(
                        {
                            "slice": slice_id,
                            "strategy": slug,
                            "symbol": sym,
                            "timeframe": tf,
                            "model": "rule",
                            "fold": "latest_fold",
                            "start": args.start,
                            "end": args.end,
                            "status": "error",
                            "error": str(exc),
                        }
                    )
                    print(f"ERR {slice_id}: {exc}", file=sys.stderr)
    csv_path = out_dir / "stage_table.csv"
    fields = sorted({k for r in rows for k in r})
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    (out_dir / "run_meta.json").write_text(
        json.dumps(
            {
                "start": args.start,
                "end": args.end,
                "symbols": args.symbols,
                "timeframes": args.timeframes,
                "strategies": args.strategies,
                "n_slices": len(rows),
                "n_ok": sum(1 for r in rows if r.get("status") == "ok"),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"wrote {csv_path} ({len(rows)} rows)")
    return 0 if any(r.get("status") == "ok" for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
