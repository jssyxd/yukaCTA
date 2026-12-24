#!/usr/bin/env python3
"""Wave 5 Nautilus vs independent share-ledger parity on pre-holdout data.

Runs a sample pre-holdout window on Wave 5 governed bars (4h and 1h) for
BTCUSDT and XRPUSDT, verifies the bar-timing / visibility / boundary-MTM
contracts, and records fills, net returns, Sharpe, funding and reconciliation
status.  Never uses timestamps at/after 2025-12-20T00:00:00Z.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from yuka.nautilus.bars import visible_frame, wrangle_frame  # noqa: E402
from yuka.nautilus.costs import CostModel  # noqa: E402
from yuka.nautilus.runner import run_slice  # noqa: E402

HOLDOUT_START_MS = 1766188800000
DEFAULT_LAKE = str(REPO / "data" / "wave5" / "governed")
DEFAULT_AUX = str(REPO / "data" / "wave5" / "aux")
OUT_DIR = REPO / "reports" / "wave5" / "nautilus"


def _timing_and_boundary_checks(symbol: str, tf: str, start: str, end: str,
                                lake_dir: str, aux_dir: str) -> dict:
    frame = wrangle_frame(symbol, tf, start=start, end=end,
                          lake_dir=lake_dir, aux_dir=aux_dir)
    step = int(frame["ts_init_ms"].iloc[0] - frame["ts_event_ms"].iloc[0])
    n = len(frame)
    idx = frame.index
    ts_event = frame["ts_event_ms"].to_numpy(dtype="int64")
    ts_init = frame["ts_init_ms"].to_numpy(dtype="int64")

    timing_ok = bool(
        (ts_init - ts_event == step).all()
        and (ts_event % step == 0).all()
        and (idx.asi8 // 1_000_000 == ts_init).all()
    )
    # No future bar visible at each sampled close.
    vis_ok = True
    for k in sorted({0, n // 2, n - 1}):
        vis = visible_frame(frame, int(ts_init[k]))
        if len(vis) != k + 1 or int(vis["ts_init_ms"].iloc[-1]) != int(ts_init[k]):
            vis_ok = False
    # As-of one ms before the last close, the last bar must not be visible.
    asof = wrangle_frame(symbol, tf, start=start, end=end,
                         lake_dir=lake_dir, aux_dir=aux_dir,
                         now=int(ts_init[-1]) - 1)
    no_lookahead = bool(len(asof) == n - 1 and int(asof["ts_init_ms"].max()) <= int(ts_init[-1]) - 1)

    holdout_ok = bool(
        int(ts_event.max()) < HOLDOUT_START_MS
        and int(ts_init.max()) <= HOLDOUT_START_MS
    )
    return {
        "wrangle_rows": int(n),
        "first_close_utc": str(idx[0]),
        "last_close_utc": str(idx[-1]),
        "step_ms": int(step),
        "ts_event_is_bar_open": bool((ts_event % step == 0).all()),
        "ts_init_is_bar_close": bool((ts_init - ts_event == step).all()),
        "timing_passed": timing_ok,
        "visibility_passed": bool(vis_ok and no_lookahead),
        "holdout_passed": holdout_ok,
        "last_bar_opens_utc": str(pd.to_datetime(int(ts_event[-1]), unit="ms", utc=True)),
        "last_bar_closes_utc": str(pd.to_datetime(int(ts_init[-1]), unit="ms", utc=True)),
        "future_bar_dropped_by_now": bool(len(asof) == n - 1),
    }


def _run_slice(symbol: str, tf: str, start: str, end: str,
               lake_dir: str, aux_dir: str, lookback: int) -> dict:
    timing = _timing_and_boundary_checks(symbol, tf, start, end, lake_dir, aux_dir)
    result = run_slice(
        symbol,
        tf,
        start=start,
        end=end,
        fold_name="wave5_parity",
        lake_dir=lake_dir,
        aux_dir=aux_dir,
        path="rule",
        lookback=lookback,
        sizing="full",
        max_leverage=1.0,
        cost_model=CostModel(),
        include_cost_ladder=False,
        include_nautilus=True,
        include_returns=True,
    )
    naut = result["nautilus"]
    naut_metrics = naut["metrics"]
    fills = naut["fills"]
    flights = pd.DataFrame(fills)

    returns = naut.get("returns_net") or []
    expected_last_ms = int(pd.Timestamp(timing["last_bar_closes_utc"]).value // 1_000_000)
    boundary_ok = bool(
        len(returns) == result["n_bars"]
        and int(naut["bar_timing"]["last_ts_init_ms"]) == expected_last_ms
        and int(naut_metrics["bars_seen"]) == result["n_bars"]
        and result["n_bars"] == timing["wrangle_rows"]
        and len(returns) > 0
    )
    returns_dir = OUT_DIR / "returns"
    returns_dir.mkdir(parents=True, exist_ok=True)
    ret_path = returns_dir / f"{symbol}_{tf}_returns.csv"
    first = pd.Timestamp(timing["first_close_utc"])
    step_td = pd.Timedelta(milliseconds=int(timing["step_ms"]))
    idx = pd.DatetimeIndex([first + i * step_td for i in range(len(returns))])
    pd.DataFrame({"close_time": idx, "net_return": returns}).to_csv(ret_path, index=False)

    fill_summary = {
        "n_fills": int(len(fills)),
        "buy_fills": int((flights["side"] == "BUY").sum()) if len(flights) else 0,
        "sell_fills": int((flights["side"] == "SELL").sum()) if len(flights) else 0,
        "notional_total_usdt": float(flights["notional"].sum()) if len(flights) else 0.0,
        "commission_total_usdt": float(flights["commission_usdt"].sum()) if len(flights) else 0.0,
        "first_fill": fills[0] if fills else None,
        "last_fill": fills[-1] if fills else None,
    }
    kept = ("total_return", "sharpe", "max_drawdown", "profit_factor",
            "n_trades", "pnl_usdt", "net_expectancy_usdt",
            "funding_cost_usdt", "fee_cost_usdt", "slippage_cost_usdt",
            "bars_seen", "funding_updates_seen")
    return {
        "symbol": symbol,
        "timeframe": tf,
        "window_start_utc": result["window_start_utc"],
        "window_end_utc": result["window_end_utc"],
        "n_bars": int(result["n_bars"]),
        "timing_and_boundary": timing,
        "boundary_mtm_passed": boundary_ok,
        "fills": fill_summary,
        "fills_detail": fills,
        "nautilus": {k: naut_metrics.get(k) for k in kept},
        "reference_ledger": {k: result["reference_ledger"].get(k) for k in kept},
        "reconciliation": result["reconciliation"],
        "returns_csv": str(ret_path.relative_to(REPO)),
        "passed": bool(
            timing["timing_passed"]
            and timing["visibility_passed"]
            and timing["holdout_passed"]
            and boundary_ok
            and result["reconciliation"]["passed"]
            and result["nautilus"]["available"]
        ),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--symbols", nargs="+", default=["BTCUSDT", "XRPUSDT"])
    ap.add_argument("--timeframes", nargs="+", default=["4h", "1h"])
    ap.add_argument("--start", default="2025-09-01T00:00:00Z")
    ap.add_argument("--end", default="2025-10-01T00:00:00Z")
    ap.add_argument("--lookback", type=int, default=24)
    ap.add_argument("--lake-dir", default=DEFAULT_LAKE)
    ap.add_argument("--aux-dir", default=DEFAULT_AUX)
    ap.add_argument("--out", default=str(OUT_DIR / "parity.json"))
    args = ap.parse_args(argv)

    slices = []
    for symbol in args.symbols:
        for tf in args.timeframes:
            rec = _run_slice(symbol, tf, args.start, args.end,
                             args.lake_dir, args.aux_dir, args.lookback)
            slices.append(rec)
            print(
                f"{symbol} {tf}: bars={rec['n_bars']} fills={rec['fills']['n_fills']} "
                f"net_return={rec['nautilus']['total_return']:.6f} "
                f"sharpe={rec['nautilus']['sharpe']:.3f} "
                f"funding={rec['nautilus']['funding_cost_usdt']:.2f} "
                f"recon={rec['reconciliation']['passed']} boundary={rec['boundary_mtm_passed']}"
            )

    report = {
        "schema": "yuka.wave5.nautilus-parity/1",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "holdout_start_utc": "2025-12-20T00:00:00Z",
        "lake_dir": args.lake_dir,
        "aux_dir": args.aux_dir,
        "window": {"start": args.start, "end": args.end},
        "lookback": args.lookback,
        "cost_model": {"fee_bps_one_way": 5.5, "slippage_bps_one_way": 2.0},
        "slices": slices,
        "all_passed": all(s["passed"] for s in slices),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out} all_passed={report['all_passed']}")
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
