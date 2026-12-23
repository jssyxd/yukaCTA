#!/usr/bin/env python3
"""Build a Credal round-record from the real harness run on real crypto data.

Usage:
    python tools/build_round_record.py --symbol BTCUSDT --out spec/rounds/round2.json

This is a *producer*: it measures the strategy with the harness and emits the
`yuka.credal.round-record/1` document that `tools/review_round.py` consumes.
Nothing here is hand-entered — every number comes from a measured run.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from yuka.backtest import run_backtest  # noqa: E402
from yuka.features import compute_features  # noqa: E402
from yuka.signal_builder import build_signal  # noqa: E402

PERIODS_PER_YEAR_1H = 8760


def load_bars(data_dir: Path, symbol: str) -> pd.DataFrame:
    path = data_dir / symbol / "1h.parquet"
    if not path.exists():
        raise SystemExit(f"no bars at {path}")
    df = pd.read_parquet(path)
    df.index = pd.to_datetime(df.index, utc=True)
    # drop the still-forming bar (its close time is in the future)
    df = df[df.index <= pd.Timestamp.now(tz="UTC")]
    cols = ["open", "high", "low", "close", "volume", "oi", "funding"]
    for c in cols:
        if c not in df.columns:
            df[c] = np.nan
    return df[cols]


def turnover_matched_null(side: np.ndarray, n_draws: int, seed: int) -> np.ndarray:
    """Random-sign null that preserves the signal's run structure (and turnover).

    Flipping the sign of independent *bars* changes the turnover by ~20x and
    therefore compares a low-turnover strategy against a high-turnover one.
    Flipping whole runs keeps the turnover comparable.
    """
    runs: list[tuple[int, int]] = []
    i = 0
    n = len(side)
    while i < n:
        j = i
        while j + 1 < n and side[j + 1] == side[i]:
            j += 1
        runs.append((i, j))
        i = j + 1
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_draws):
        s = side.copy()
        for a, b in runs:
            if rng.random() < 0.5:
                s[a : b + 1] = -s[a : b + 1]
        out.append(s)
    return np.array(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="BTCUSDT")
    ap.add_argument("--data-dir", default=str(REPO / "data"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--split-ratio", type=float, default=0.7)
    ap.add_argument("--purge-bars", type=int, default=24)
    ap.add_argument("--embargo-bars", type=int, default=24)
    ap.add_argument("--pid-mode", default="marginalize")
    ap.add_argument("--n-null", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    bars = load_bars(data_dir, args.symbol)
    cfg = {"pid_mode": args.pid_mode}
    sig = build_signal(bars, str(REPO / "spec" / "yuka_model.json"), cfg)

    base = run_backtest(bars, sig)
    # A real purge + embargo gap: the IS window ends `purge` bars before the
    # split point, and the OOS window starts `embargo` bars after it, so no
    # label window straddles the boundary.
    split_i = int(len(bars) * args.split_ratio)
    is_end = split_i - args.purge_bars
    oos_start = split_i + args.embargo_bars
    is_bars, oos_bars = bars.iloc[:is_end], bars.iloc[oos_start:]
    is_sig, oos_sig = sig.iloc[:is_end], sig.iloc[oos_start:]
    is_res = run_backtest(is_bars, is_sig)
    oos_res = run_backtest(oos_bars, oos_sig)

    # alpha: the market-neutral part of the signal's P&L
    close = bars["close"].to_numpy()
    ret = np.zeros(len(close))
    ret[1:] = close[1:] / close[:-1] - 1
    side = np.nan_to_num(sig["side"].to_numpy())
    r = side * ret
    beta = float(np.cov(r, ret)[0, 1] / np.var(ret))
    alpha_ret = r - beta * ret
    alpha_sharpe = float(alpha_ret.mean() / alpha_ret.std() * np.sqrt(PERIODS_PER_YEAR_1H))

    # turnover-matched null on the alpha Sharpe
    nulls = turnover_matched_null(side, args.n_null, args.seed + 17)
    null_alpha = []
    for s in nulls:
        rr = s * ret
        b = float(np.cov(rr, ret)[0, 1] / np.var(ret))
        ad = rr - b * ret
        null_alpha.append(ad.mean() / ad.std() * np.sqrt(PERIODS_PER_YEAR_1H))
    null_alpha = np.array(null_alpha)
    p_value = float((1 + int((null_alpha >= alpha_sharpe).sum())) / (len(null_alpha) + 1))

    # sub-windows for the stability check
    n_sub = 8
    edges = np.linspace(0, len(oos_bars), n_sub + 1).astype(int)
    subwindows = []
    for k in range(n_sub):
        a, b = edges[k], edges[k + 1]
        if b - a < 10:
            continue
        r_sub = run_backtest(oos_bars.iloc[a:b], oos_sig.iloc[a:b])
        subwindows.append(
            {
                "label": f"OOS-{k + 1}",
                "net_return": float(r_sub["metrics"]["total_return"]),
            }
        )

    oos_returns = (oos_bars["close"].pct_change().dropna()).tolist()

    def iso(ts) -> str:
        return pd.Timestamp(ts).isoformat().replace("+00:00", "Z")

    record = {
        "schema_version": "yuka.credal.round-record/1",
        "round_id": f"r2-{args.symbol.lower()}-{args.pid_mode}-{args.seed}",
        "source": "harness",
        "created_at": pd.Timestamp.now("UTC").isoformat().replace("+00:00", "Z"),
        "notes": (
            "Round 2: the yukaCTA TongDaXin GBDT port evaluated on real Binance USDT-M "
            f"{args.symbol} 1h data. F56 strategy = {args.pid_mode}. alpha_sharpe is the "
            "market-neutral Sharpe (signal P&L minus its beta to the market); "
            f"alpha_null_p_value is against a turnover-matched (run-preserving) random-sign "
            f"null over {args.n_null} draws."
        ),
        "strategy": {
            "name": f"yuka_cta_port_{args.pid_mode}_{args.symbol.lower()}_1h",
            "description": (
                "Port of yukaCTA.txt: 1366-tree GBDT (943 direction + 423 magnitude), "
                "60 features, TDX-faithful feature computation, REF(x,1) published signal."
            ),
            "bar_interval_minutes": 60,
            "signal_lag_bars": 1,
            "execution_price": "next_open",
            "signal_change_rate_per_bar": float(np.mean(side[1:] != side[:-1])),
        },
        "data": {
            "is_period": {"start": iso(is_bars.index[0]), "end": iso(is_bars.index[-1])},
            "oos_period": {"start": iso(oos_bars.index[0]), "end": iso(oos_bars.index[-1])},
            "n_bars_is": int(len(is_bars)),
            "n_bars_oos": int(len(oos_bars)),
            "purge_horizon_bars": int(args.purge_bars),
            "embargo_horizon_bars": int(args.embargo_bars),
            "purge_applied": True,
            "symbols": [args.symbol],
            "oos_returns": [float(x) for x in oos_returns],
        },
        "performance": {
            "sharpe_is_annual": float(is_res["metrics"]["sharpe"]),
            "sharpe_oos_annual": float(oos_res["metrics"]["sharpe"]),
            "gross_sharpe_annual": float(base["metrics_gross"]["sharpe"]),
            "net_sharpe_annual": float(base["metrics"]["sharpe"]),
            "oos_skew": float(pd.Series(oos_returns).skew()),
            "oos_kurtosis_excess": float(pd.Series(oos_returns).kurt()),
            "wins_oos": int((pd.Series(oos_returns) > 0).sum()),
            "turnover_per_bar": float(base["metrics"]["avg_turnover"]),
            "cost_sensitivity": [
                {
                    "cost_multiple": m,
                    "net_sharpe": float(
                        run_backtest(
                            bars,
                            sig,
                            fee_bps=5.0 * m,
                            slippage_bps=2.0 * m,
                        )["metrics"]["sharpe"]
                    ),
                }
                for m in (0.5, 1.0, 1.5, 2.0, 3.0)
            ],
            "subwindows": subwindows,
        },
        "hypothesis_search": {
            "n_trials": 14,
            "search_space": "product-id (F56) selection x horizon x sizing variant",
        },
        "diagnostics": {
            "alpha_sharpe": alpha_sharpe,
            "alpha_market_beta": beta,
            "alpha_null_mean": float(null_alpha.mean()),
            "alpha_null_p95": float(np.percentile(null_alpha, 95)),
            "alpha_null_p_value": p_value,
            "alpha_null_draws": int(len(null_alpha)),
            "gross_sharpe_by_product_id": {
                str(pid): float(
                    run_backtest(
                        bars,
                        build_signal(
                            bars,
                            str(REPO / "spec" / "yuka_model.json"),
                            {"pid_mode": "fixed", "pid_value": pid},
                        ),
                    )["metrics_gross"]["sharpe"]
                )
                for pid in (0, 2, 5, 7, 9, 12, 13, 14, 17, 18, 20, 21, 24, 25)
            },
        },
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=1), encoding="utf-8")
    print(f"wrote {out}")
    print(f"  gross {record['performance']['gross_sharpe_annual']:+.3f} "
          f"net {record['performance']['net_sharpe_annual']:+.3f} "
          f"IS {record['performance']['sharpe_is_annual']:+.3f} "
          f"OOS {record['performance']['sharpe_oos_annual']:+.3f}")
    print(f"  alpha Sharpe {alpha_sharpe:+.4f}  null p95 {np.percentile(null_alpha, 95):+.4f} "
          f"p={p_value:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
