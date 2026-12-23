#!/usr/bin/env python
"""Build the wave-2 Credal round record for the **frozen** crypto-native incumbent.

This is a producer for the ``yuka.credal.round-record/1`` schema.  Every number
comes from a measured run of the real harness on the real bars; nothing is typed
by hand except the pre-registered declarations from ``spec/selection_rule.md``.

Why a separate producer and not ``tools/build_round_record.py``: that tool's
signal source is hard-wired to the ported ensemble (``spec/yuka_model.json``),
which is exactly the thing wave 2 is *not* using.  The record shape here is the
same one the captain verified.

The sealed OOS window is read here, **once**, after the incumbent is frozen by
``tools/wave2_search.py``.

Usage
-----
::

    python tools/wave2_build_record.py --round-id w2-btc --out spec/rounds/wave2_btc.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "tools"))

from yuka.backtest import run_backtest  # noqa: E402
from yuka.data import load_bars  # noqa: E402
from yuka.features import compute_features  # noqa: E402

import trial_ledger as tl  # noqa: E402
from lookahead_guard import _default_data_dir  # noqa: E402
from wave2_search import build_signal_frame, load_rule, native_side, split_indices  # noqa: E402

PERIODS_PER_YEAR_1H = 8760


def turnover_matched_null(side: np.ndarray, n_draws: int, seed: int) -> np.ndarray:
    """Run-preserving random-sign null (same construction as round 2)."""
    runs: List[tuple[int, int]] = []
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


def regime_stats(bars: pd.DataFrame, window: int = 168) -> List[Dict[str, Any]]:
    """Split a window into low/high realised-vol regimes and describe each.

    Shape matches what ``yuka.credal.check_regime_transfer`` expects:
    ``{name, vol_per_bar, mean_return_per_bar, n_bars}``.
    """
    ret = bars["close"].pct_change()
    vol = ret.rolling(window, min_periods=window).std()
    med = float(vol.median(skipna=True))
    if not np.isfinite(med):
        return []
    out: List[Dict[str, Any]] = []
    for name, mask in (
        ("low_vol", vol <= med),
        ("high_vol", vol > med),
    ):
        r = ret[mask].dropna()
        if len(r) < 10:
            continue
        out.append(
            {
                "name": name,
                "vol_per_bar": float(r.std(ddof=1)),
                "mean_return_per_bar": float(r.mean()),
                "n_bars": int(len(r)),
            }
        )
    return out


def alpha_block(bars: pd.DataFrame, side: np.ndarray, n_null: int, seed: int) -> Dict[str, Any]:
    close = bars["close"].to_numpy()
    ret = np.zeros(len(close))
    ret[1:] = close[1:] / close[:-1] - 1
    s = np.nan_to_num(side)
    r = s * ret
    var = float(np.var(ret))
    beta = float(np.cov(r, ret)[0, 1] / var) if var > 0 else 0.0
    alpha_ret = r - beta * ret
    alpha_sharpe = float(alpha_ret.mean() / alpha_ret.std() * np.sqrt(PERIODS_PER_YEAR_1H))

    nulls = turnover_matched_null(s, n_null, seed + 17)
    null_alpha = []
    for sn in nulls:
        rr = sn * ret
        b = float(np.cov(rr, ret)[0, 1] / var) if var > 0 else 0.0
        ad = rr - b * ret
        null_alpha.append(ad.mean() / ad.std() * np.sqrt(PERIODS_PER_YEAR_1H))
    null_alpha = np.array(null_alpha)
    p_value = float((1 + int((null_alpha >= alpha_sharpe).sum())) / (len(null_alpha) + 1))
    return {
        "alpha_sharpe": alpha_sharpe,
        "alpha_market_beta": beta,
        "alpha_null_mean": float(null_alpha.mean()),
        "alpha_null_p95": float(np.percentile(null_alpha, 95)),
        "alpha_null_p_value": p_value,
        "alpha_null_draws": int(len(null_alpha)),
    }


def iso(ts) -> str:
    return pd.Timestamp(ts).isoformat().replace("+00:00", "Z")


def main() -> int:
    ap = argparse.ArgumentParser(description="Build the wave-2 round record.")
    ap.add_argument("--round-id", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--n-null", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--transfer-symbol",
        default=None,
        help="run the FROZEN incumbent on this other symbol as a post-freeze "
        "transfer check (does not change the incumbent; adds 1 to n_trials)",
    )
    args = ap.parse_args()

    rule = load_rule()
    round_id = args.round_id or rule["round_id"]
    symbol = rule["symbol"]
    data_dir = args.data_dir or _default_data_dir()

    result_path = REPO / "spec" / "trials" / f"{round_id}_result.json"
    if not result_path.exists():
        raise SystemExit(f"no search result at {result_path}; run tools/wave2_search.py first")
    search = json.loads(result_path.read_text(encoding="utf-8"))

    if search["selection"] == "incumbent":
        chosen = search["incumbent"]
        incumbent_note = "incumbent: frozen by the pre-registered rule"
    else:
        chosen = search["fallback"]
        incumbent_note = (
            "incumbent: NONE — no candidate passed the pre-registered filters. "
            "This record describes the fallback candidate (highest train net "
            "Sharpe among those failing only the objective floor). It is NOT "
            "promoted and must not be traded."
        )
    if chosen is None:
        raise SystemExit("search produced neither an incumbent nor a fallback")

    k = int(chosen["feature"])
    theta = float(chosen["theta"])
    hold = int(chosen["hold"])
    z_window = int(rule["z_window"])

    bars = load_bars(symbol, data_dir=data_dir)
    n = len(bars)
    is_end, oos_start, split = split_indices(n, rule)
    is_bars, oos_bars = bars.iloc[:is_end], bars.iloc[oos_start:]

    feats = compute_features(bars, {"pid_mode": "marginalize"})
    side_full = native_side(feats, k, theta, hold, z_window)
    sig = build_signal_frame(side_full, bars.index)

    # ---- the single OOS read -----------------------------------------
    base = run_backtest(
        bars, sig,
        fee_bps=float(rule["fee_bps"]), slippage_bps=float(rule["slippage_bps"]),
        cost_model="taker", target_vol=float(rule["target_vol"]),
        vol_window=int(rule["vol_window"]), max_leverage=float(rule["max_leverage"]),
    )
    is_res = run_backtest(
        is_bars, sig.iloc[:is_end],
        fee_bps=float(rule["fee_bps"]), slippage_bps=float(rule["slippage_bps"]),
        cost_model="taker", target_vol=float(rule["target_vol"]),
        vol_window=int(rule["vol_window"]), max_leverage=float(rule["max_leverage"]),
    )
    oos_res = run_backtest(
        oos_bars, sig.iloc[oos_start:],
        fee_bps=float(rule["fee_bps"]), slippage_bps=float(rule["slippage_bps"]),
        cost_model="taker", target_vol=float(rule["target_vol"]),
        vol_window=int(rule["vol_window"]), max_leverage=float(rule["max_leverage"]),
    )

    n_sub = 8
    edges = np.linspace(0, len(oos_bars), n_sub + 1).astype(int)
    subwindows = []
    for j in range(n_sub):
        a, b = int(edges[j]), int(edges[j + 1])
        if b - a < 10:
            continue
        r_sub = run_backtest(
            oos_bars.iloc[a:b], sig.iloc[oos_start + a : oos_start + b],
            fee_bps=float(rule["fee_bps"]), slippage_bps=float(rule["slippage_bps"]),
            cost_model="taker", target_vol=float(rule["target_vol"]),
            vol_window=int(rule["vol_window"]), max_leverage=float(rule["max_leverage"]),
        )
        subwindows.append(
            {
                "label": f"OOS-{j + 1}",
                "net_return": float(r_sub["metrics"]["total_return"]),
                "sharpe": float(r_sub["metrics"]["sharpe"]),
            }
        )

    oos_returns = (oos_bars["close"].pct_change().dropna()).tolist()
    oos_series = pd.Series(oos_returns)

    cost_sensitivity = []
    for m in (0.5, 1.0, 1.5, 2.0, 3.0):
        rr = run_backtest(
            bars, sig,
            fee_bps=float(rule["fee_bps"]) * m,
            slippage_bps=float(rule["slippage_bps"]) * m,
            cost_model="taker", target_vol=float(rule["target_vol"]),
            vol_window=int(rule["vol_window"]), max_leverage=float(rule["max_leverage"]),
        )
        cost_sensitivity.append(
            {"cost_multiple": m, "net_sharpe": float(rr["metrics"]["sharpe"])}
        )

    diagnostics = alpha_block(bars, side_full, args.n_null, args.seed)
    diagnostics["native_signal_causality"] = search.get("native_signal_causality", [])

    # ---- post-freeze transfer check (optional) ------------------------
    transfer = None
    extra_trials = 0
    if args.transfer_symbol:
        t_bars = load_bars(args.transfer_symbol, data_dir=data_dir)
        t_feats = compute_features(t_bars, {"pid_mode": "marginalize"})
        t_side = native_side(t_feats, k, theta, hold, z_window)
        t_sig = build_signal_frame(t_side, t_bars.index)
        t_res = run_backtest(
            t_bars, t_sig,
            fee_bps=float(rule["fee_bps"]), slippage_bps=float(rule["slippage_bps"]),
            cost_model="taker", target_vol=float(rule["target_vol"]),
            vol_window=int(rule["vol_window"]), max_leverage=float(rule["max_leverage"]),
        )
        transfer = {
            "symbol": args.transfer_symbol,
            "n_bars": int(len(t_bars)),
            "gross_sharpe_annual": float(t_res["metrics_gross"]["sharpe"]),
            "net_sharpe_annual": float(t_res["metrics"]["sharpe"]),
            "turnover_per_bar": float(t_res["metrics"]["avg_turnover"]),
            "note": "post-freeze transfer check; parameters unchanged; "
            "not used for selection",
        }
        diagnostics["transfer_check"] = transfer
        extra_trials = 1

    # ---- honesty block from the ledger -------------------------------
    ledger = Path(search["ledger"])
    summary = tl.summarize(ledger)
    n_trials = int(summary["n_trials"]) + int(rule["prior_trials_same_bars"]) + extra_trials

    notes = (
        f"Wave 2 crypto-native factor search on Binance USDT-M {symbol} 1h bars. "
        f"Candidate = (feature, theta, hold) on the ported 60-feature frame with "
        f"pid_mode='marginalize'; signal = causal 720-bar rolling z-score thresholded "
        f"at +/-{theta} and sampled-and-held for {hold} bars. {incumbent_note} "
        f"Selected candidate: f{k}, theta={theta}, hold={hold}. "
        f"n_trials = {summary['n_trials']} trials recorded in the ledger "
        f"+ {rule['prior_trials_same_bars']} trials round 2 already ran on these same "
        f"bars"
        + (f" + {extra_trials} post-freeze transfer check on {args.transfer_symbol}" if extra_trials else "")
        + f" = {n_trials}. Round 2's 14 individual trial Sharpes were never recorded "
        f"as a distribution, so trial_sharpes covers this round's "
        f"{summary['n_trials']} trials only; the count is the honest union. "
        f"Costs declared: {rule['fee_bps']} bps fee + {rule['slippage_bps']} bps "
        f"slippage one way (7 bps per unit traded notional). "
        f"OOS window was opened once, after the freeze."
    )

    record: Dict[str, Any] = {
        "schema_version": "yuka.credal.round-record/1",
        "round_id": f"{round_id}-native-f{k}-th{theta}-h{hold}",
        "source": "harness",
        "created_at": pd.Timestamp.now("UTC").isoformat().replace("+00:00", "Z"),
        "notes": notes,
        "strategy": {
            "name": f"wave2_native_f{k}_th{theta}_h{hold}_{symbol.lower()}_1h",
            "description": (
                f"Single-feature threshold rule on ported feature f{k} "
                f"(TDX semantics preserved), causal 720-bar rolling z-score, "
                f"threshold +/-{theta}, sample-and-hold {hold} bars, "
                f"conf=1 (no confidence weighting)."
            ),
            "bar_interval_minutes": 60,
            "signal_lag_bars": 0,
            "execution_price": "next_open",
            "signal_change_rate_per_bar": float(np.mean(side_full[1:] != side_full[:-1])),
        },
        "data": {
            "is_period": {"start": iso(is_bars.index[0]), "end": iso(is_bars.index[-1])},
            "oos_period": {"start": iso(oos_bars.index[0]), "end": iso(oos_bars.index[-1])},
            "n_bars_is": int(len(is_bars)),
            "n_bars_oos": int(len(oos_bars)),
            "purge_horizon_bars": int(rule["purge_bars"]),
            "embargo_horizon_bars": int(rule["embargo_bars"]),
            "purge_applied": True,
            "symbols": [symbol],
            "oos_returns": [float(x) for x in oos_returns],
        },
        "performance": {
            "sharpe_is_annual": float(is_res["metrics"]["sharpe"]),
            "sharpe_oos_annual": float(oos_res["metrics"]["sharpe"]),
            "gross_sharpe_annual": float(base["metrics_gross"]["sharpe"]),
            "net_sharpe_annual": float(base["metrics"]["sharpe"]),
            "oos_skew": float(oos_series.skew()),
            "oos_kurtosis_excess": float(oos_series.kurt()),
            "wins_oos": int((oos_series > 0).sum()),
            "turnover_per_bar": float(base["metrics"]["avg_turnover"]),
            "cost_sensitivity": cost_sensitivity,
            "subwindows": subwindows,
            "is_regime_stats": regime_stats(is_bars),
            "oos_regime_stats": regime_stats(oos_bars),
        },
        "hypothesis_search": {
            "n_trials": n_trials,
            "n_factor_expressions_tried": len(rule["feature_indices"]),
            "n_thresholds_tuned": 1,
            "n_rounds_on_same_data": int(rule["n_rounds_on_same_data"]),
            "n_features_selected": 60,
            "same_bars_reused_across_rounds": True,
            "selection_used_oos": False,
            "preregistered": True,
            "trial_sharpes": summary["trial_sharpes"],
            "search_space": (
                f"{len(rule['feature_indices'])} features x {len(rule['thetas'])} "
                f"thresholds x {len(rule['holds'])} hold horizons on the ported "
                f"60-feature frame (pid_mode=marginalize)"
            ),
        },
        "diagnostics": diagnostics,
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=1), encoding="utf-8")
    print(f"wrote {out}")
    print(f"  round_id   {record['round_id']}")
    print(f"  incumbent  {incumbent_note.splitlines()[0]}")
    print(f"  candidate  f{k} theta={theta} hold={hold}")
    print(
        f"  train net {record['performance']['sharpe_is_annual']:+.3f}  "
        f"OOS net {record['performance']['sharpe_oos_annual']:+.3f}  "
        f"full gross {record['performance']['gross_sharpe_annual']:+.3f}  "
        f"full net {record['performance']['net_sharpe_annual']:+.3f}"
    )
    print(f"  n_trials   {n_trials}")
    print(
        f"  alpha Sharpe {diagnostics['alpha_sharpe']:+.4f}  "
        f"null p95 {diagnostics['alpha_null_p95']:+.4f}  "
        f"p={diagnostics['alpha_null_p_value']:.4f}"
    )
    if transfer:
        print(
            f"  transfer {transfer['symbol']}: gross "
            f"{transfer['gross_sharpe_annual']:+.3f} net "
            f"{transfer['net_sharpe_annual']:+.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
