#!/usr/bin/env python
"""Wave 2 — the crypto-native factor search.

Implements ``spec/selection_rule.md`` exactly.  Every constant comes from the
machine-readable block at the bottom of that document (imported via
:func:`load_rule`), so the search cannot drift from the pre-registration.

What it does
------------
1. Loads BTCUSDT 1h bars and computes the ported 60-feature frame once
   (``pid_mode="marginalize"``).
2. Sweeps the declared grid: 58 features x 2 thresholds x 3 hold horizons
   = 348 candidates.
3. Scores each candidate by **net Sharpe on the train window** with the
   declared costs, and measures the eligibility filters.
4. Appends **every** candidate to the trial ledger, passing or failing.
5. Applies the pre-registered rule to pick the incumbent (or declares that
   nothing survived) and appends the promotion row.

The sealed OOS window is **never touched** by this script.  The OOS read happens
once, in ``tools/wave2_build_record.py``, after the incumbent is frozen.

Usage
-----
::

    python tools/wave2_search.py --round-id w2-btc
    python tools/wave2_search.py --round-id w2-btc --dry-run
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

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

RULE_PATH = REPO / "spec" / "selection_rule.md"
TIE_TOL = 1e-9


def load_rule() -> Dict[str, Any]:
    """Parse the JSON block embedded in ``spec/selection_rule.md``."""
    text = RULE_PATH.read_text(encoding="utf-8")
    start = text.rindex("```json") + len("```json")
    end = text.rindex("```", start)
    return json.loads(text[start:end])


@dataclass
class Candidate:
    feature: int
    theta: float
    hold: int
    train_sharpe: float
    train_net_sharpe: float
    turnover_per_bar: float
    coverage: float
    valid_frac: float
    nonflat_bars: int
    failures: List[str] = field(default_factory=list)
    trial_id: Optional[str] = None

    @property
    def params(self) -> Dict[str, Any]:
        return {
            "feature": self.feature,
            "theta": self.theta,
            "hold": self.hold,
            "z_window": self.z_window,
        }

    z_window: int = 720

    @property
    def pass_filters(self) -> bool:
        return not self.failures


def rolling_z(values: np.ndarray, window: int) -> np.ndarray:
    """Backward-looking rolling z-score; NaN where the window is incomplete."""
    s = pd.Series(values, dtype="float64")
    mu = s.rolling(window, min_periods=window).mean()
    sd = s.rolling(window, min_periods=window).std(ddof=1)
    z = (s - mu) / sd.where(sd > 0.0)
    return z.to_numpy(dtype="float64")


def side_from_z(z: np.ndarray, theta: float) -> np.ndarray:
    out = np.zeros(len(z), dtype="float64")
    with np.errstate(invalid="ignore"):
        out[z > theta] = 1.0
        out[z < -theta] = -1.0
    return out


def sample_and_hold(side: np.ndarray, hold: int) -> np.ndarray:
    """``held[t] = side[t - (t mod hold)]`` — only already-observed values."""
    if hold <= 1:
        return side.copy()
    n = len(side)
    idx = np.arange(n)
    return side[idx - (idx % hold)]


def native_side(feats: pd.DataFrame, k: int, theta: float, hold: int,
                z_window: int) -> np.ndarray:
    """The full native signal pipeline for one candidate, as a float array."""
    z = rolling_z(feats[f"f{k}"].to_numpy(dtype="float64"), z_window)
    return sample_and_hold(side_from_z(z, theta), hold)


def verify_native_signal_causal(
    bars: pd.DataFrame,
    rule: Dict[str, Any],
    checks: List[tuple],
    cut: int,
) -> List[Dict[str, Any]]:
    """Prove the *native* signal (z-score + threshold + sample-and-hold) is causal.

    The ported feature frame is already proven causal by
    ``tools/lookahead_guard.py``.  This adds the same truncated-vs-full test for
    the wave-2 signal construction layered on top of it: recompute everything on
    ``bars.iloc[:cut]`` and require ``np.array_equal`` on the overlapping rows.
    """
    cfg = {"pid_mode": "marginalize"}
    full_feats = compute_features(bars, cfg)
    trunc_feats = compute_features(bars.iloc[:cut], cfg)
    out: List[Dict[str, Any]] = []
    for k, theta, hold in checks:
        a = native_side(full_feats, k, theta, hold, int(rule["z_window"]))[:cut]
        b = native_side(trunc_feats, k, theta, hold, int(rule["z_window"]))
        equal = bool(np.array_equal(a, b, equal_nan=True))
        out.append(
            {
                "feature": int(k),
                "theta": float(theta),
                "hold": int(hold),
                "cut": int(cut),
                "causal": equal,
                "n_diff": 0 if equal else int((a != b).sum()),
            }
        )
    return out


def build_signal_frame(side: np.ndarray, index: pd.Index) -> pd.DataFrame:
    return pd.DataFrame(
        {"side": side.astype("int8"), "conf": np.ones(len(side), dtype="float64")},
        index=index,
    )


def split_indices(n: int, rule: Dict[str, Any]) -> tuple[int, int, int]:
    """Return ``(is_end, oos_start, split)`` as positional indices."""
    split = int(n * float(rule["split_ratio"]))
    is_end = split - int(rule["purge_bars"])
    oos_start = split + int(rule["embargo_bars"])
    return is_end, oos_start, split


def main() -> int:
    ap = argparse.ArgumentParser(description="Wave-2 crypto-native factor search.")
    ap.add_argument("--round-id", default=None)
    ap.add_argument("--symbol", default=None)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--ledger", default=None)
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="run the sweep and print the result without writing the ledger",
    )
    ap.add_argument("--out", default=None, help="write the search result JSON here")
    args = ap.parse_args()

    rule = load_rule()
    round_id = args.round_id or rule["round_id"]
    symbol = args.symbol or rule["symbol"]
    data_dir = args.data_dir or _default_data_dir()
    ledger = Path(args.ledger) if args.ledger else tl.ledger_path(round_id)

    bars = load_bars(symbol, data_dir=data_dir)
    n = len(bars)
    is_end, oos_start, split = split_indices(n, rule)
    train_bars = bars.iloc[:is_end]
    print(
        f"{symbol}: {n} bars  train[0:{is_end}] ({train_bars.index[0]} -> "
        f"{train_bars.index[-1]})  OOS[{oos_start}:{n}] SEALED"
    )

    feats = compute_features(bars, {"pid_mode": "marginalize"})
    z_window = int(rule["z_window"])
    filters = rule["filters"]

    candidates: List[Candidate] = []
    for k in rule["feature_indices"]:
        col = f"f{k}"
        if col not in feats.columns:
            print(f"  skip {col}: not in the feature frame")
            continue
        z = rolling_z(feats[col].to_numpy(dtype="float64"), z_window)
        valid_frac = float(np.isfinite(z[:is_end]).mean())
        for theta in rule["thetas"]:
            raw = side_from_z(z, float(theta))
            for hold in rule["holds"]:
                held = sample_and_hold(raw, int(hold))
                train_side = held[:is_end]
                sig = build_signal_frame(train_side, train_bars.index)
                res = run_backtest(
                    train_bars,
                    sig,
                    fee_bps=float(rule["fee_bps"]),
                    slippage_bps=float(rule["slippage_bps"]),
                    cost_model="taker",
                    target_vol=float(rule["target_vol"]),
                    vol_window=int(rule["vol_window"]),
                    max_leverage=float(rule["max_leverage"]),
                )
                net = float(res["metrics"]["sharpe"])
                gross = float(res["metrics_gross"]["sharpe"])
                turn = float(res["metrics"]["avg_turnover"])
                coverage = float((train_side != 0).mean())
                nonflat = int((train_side != 0).sum())

                failures: List[str] = []
                if len(train_bars) < int(filters["min_train_bars"]):
                    failures.append("F1_train_length")
                if valid_frac < float(filters["min_valid_frac"]):
                    failures.append("F2_valid_frac")
                if coverage < float(filters["min_coverage"]):
                    failures.append("F3_coverage")
                if nonflat < int(filters["min_nonflat_bars"]):
                    failures.append("F4_nonflat_bars")
                if not (turn <= float(filters["max_turnover_per_bar"])):
                    failures.append("F5_turnover")
                if not (net > float(filters["min_train_net_sharpe_exclusive"])):
                    failures.append("F6_objective_floor")

                candidates.append(
                    Candidate(
                        feature=int(k),
                        theta=float(theta),
                        hold=int(hold),
                        train_sharpe=gross,
                        train_net_sharpe=net,
                        turnover_per_bar=turn,
                        coverage=coverage,
                        valid_frac=valid_frac,
                        nonflat_bars=nonflat,
                        failures=failures,
                        z_window=z_window,
                    )
                )

    n_trials = len(candidates)
    print(f"evaluated {n_trials} candidates (declared budget {rule['n_trials_this_round']})")
    if n_trials != int(rule["n_trials_this_round"]):
        print(
            f"WARNING: declared budget {rule['n_trials_this_round']} != "
            f"evaluated {n_trials}"
        )


    # ---- pre-registered selection -------------------------------------
    eligible = [c for c in candidates if c.pass_filters]
    incumbent: Optional[Candidate] = None
    fallback: Optional[Candidate] = None
    selection = "incumbent"

    if eligible:
        top = max(c.train_net_sharpe for c in eligible)
        near = [c for c in eligible if c.train_net_sharpe >= top - TIE_TOL]
        incumbent = min(near, key=lambda c: (c.turnover_per_bar, c.hold, c.feature))
    else:
        selection = "no_incumbent"
        # fallback 1: passes F1..F5 (fails only the objective floor)
        f15 = [c for c in candidates if not (set(c.failures) - {"F6_objective_floor"})]
        # fallback 2: passes F1..F2
        f12 = [
            c
            for c in candidates
            if not (set(c.failures) - {"F6_objective_floor", "F3_coverage",
                                       "F4_nonflat_bars", "F5_turnover"})
        ]
        pool = f15 or f12 or [c for c in candidates if np.isfinite(c.train_net_sharpe)]
        if pool:
            top = max(c.train_net_sharpe for c in pool)
            near = [c for c in pool if c.train_net_sharpe >= top - TIE_TOL]
            fallback = min(near, key=lambda c: (c.turnover_per_bar, c.hold, c.feature))

    chosen = incumbent or fallback

    # ---- ledger -------------------------------------------------------
    if not args.dry_run:
        if ledger.exists():
            ledger.unlink()
        for c in candidates:
            rec = tl.append_trial(
                ledger,
                round_id=round_id,
                symbol=symbol,
                params=c.params,
                train_sharpe=c.train_sharpe,
                train_net_sharpe=c.train_net_sharpe,
                turnover_per_bar=c.turnover_per_bar,
                coverage=c.coverage,
                pass_filters=c.pass_filters,
                promoted=False,
                extra={
                    "valid_frac": c.valid_frac,
                    "nonflat_bars": c.nonflat_bars,
                    "filter_failures": c.failures,
                },
            )
            c.trial_id = rec["trial_id"]
        if incumbent is not None and incumbent.trial_id is not None:
            tl.append_promotion(
                ledger,
                round_id=round_id,
                trial_id=incumbent.trial_id,
                reason="pre-registered rule in spec/selection_rule.md",
            )
        print(f"ledger written: {ledger}")

    # ---- causality self-check on the native signal -------------------
    checks: List[tuple] = []
    if chosen is not None:
        checks.append((chosen.feature, chosen.theta, chosen.hold))
    for c in sorted(candidates, key=lambda c: -c.train_net_sharpe)[:3]:
        t = (c.feature, c.theta, c.hold)
        if t not in checks:
            checks.append(t)
    cut = is_end // 2
    causal_report = verify_native_signal_causal(bars, rule, checks, cut)
    print(
        f"\nnative-signal causality check (truncated at bar {cut}): "
        + ", ".join(
            f"f{r['feature']}/th{r['theta']}/H{r['hold']}="
            f"{'causal' if r['causal'] else 'LEAK'}"
            for r in causal_report
        )
    )
    if any(not r["causal"] for r in causal_report):
        print("ABORT: the native signal construction reads the future. Round void.")
        return 3

    # ---- report -------------------------------------------------------
    print()
    print(f"eligible candidates (pass F1..F6): {len(eligible)}")
    if incumbent is not None:
        print(
            f"INCUMBENT  f{incumbent.feature} theta={incumbent.theta} "
            f"hold={incumbent.hold}  train net Sharpe {incumbent.train_net_sharpe:+.4f}  "
            f"gross {incumbent.train_sharpe:+.4f}  turnover {incumbent.turnover_per_bar:.4f}  "
            f"coverage {incumbent.coverage:.3f}"
        )
    else:
        print("NO INCUMBENT — no candidate passed the pre-registered filters.")
        if fallback is not None:
            print(
                f"fallback (NOT promoted)  f{fallback.feature} theta={fallback.theta} "
                f"hold={fallback.hold}  train net Sharpe {fallback.train_net_sharpe:+.4f}  "
                f"failures={fallback.failures}"
            )

    ranked = sorted(candidates, key=lambda c: -c.train_net_sharpe)[:10]
    print("\ntop 10 by train net Sharpe:")
    for c in ranked:
        print(
            f"  f{c.feature:<3d} th={c.theta:<4} H={c.hold:<3d} "
            f"net {c.train_net_sharpe:+.4f}  gross {c.train_sharpe:+.4f}  "
            f"turn {c.turnover_per_bar:.4f}  cov {c.coverage:.3f}  "
            f"{'PASS' if c.pass_filters else ','.join(c.failures)}"
        )

    result = {
        "round_id": round_id,
        "symbol": symbol,
        "ledger": str(ledger),
        "n_bars": n,
        "is_end": is_end,
        "oos_start": oos_start,
        "n_trials": n_trials,
        "n_eligible": len(eligible),
        "selection": selection,
        "native_signal_causality": causal_report,
        "incumbent": (
            {**incumbent.params, "train_net_sharpe": incumbent.train_net_sharpe,
             "train_sharpe": incumbent.train_sharpe,
             "turnover_per_bar": incumbent.turnover_per_bar,
             "coverage": incumbent.coverage,
             "trial_id": incumbent.trial_id}
            if incumbent
            else None
        ),
        "fallback": (
            {**fallback.params, "train_net_sharpe": fallback.train_net_sharpe,
             "train_sharpe": fallback.train_sharpe,
             "turnover_per_bar": fallback.turnover_per_bar,
             "coverage": fallback.coverage,
             "failures": fallback.failures,
             "trial_id": fallback.trial_id}
            if fallback
            else None
        ),
    }
    out = Path(args.out) if args.out else REPO / "spec" / "trials" / f"{round_id}_result.json"
    if not args.dry_run:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=1), encoding="utf-8")
        print(f"\nresult written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
