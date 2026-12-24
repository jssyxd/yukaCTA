"""Independent share-accounting ledger for Nautilus reconciliation.

The legacy ``yuka.backtest`` engine holds a continuous position *fraction* and
implicitly rebalances that fraction for free at every bar.  NautilusTrader
holds a base-asset quantity and only trades when the target changes, so price
drift changes the effective fraction between trades.  Comparing the two
directly mixes two different execution models.

This module implements the execution model Nautilus actually uses, in pure
numpy/pandas, from the same causal target series, cost model and funding
events.  It is the independent reference for the full-strategy reconciliation
layer: the Nautilus adapter must reproduce it, while the difference to the
legacy fraction engine stays visible as a documented model delta.
"""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_EVEN
from typing import Any

import numpy as np
import pandas as pd

from ..metrics import PERIODS_PER_YEAR, compute_metrics
from .costs import CostModel, funding_cost_series, timeframe_ms

__all__ = ["run_share_ledger", "share_ledger_metrics"]


def _round_qty(value: float, size_precision: int) -> float:
    quantum = Decimal(1).scaleb(-int(size_precision))
    return float(Decimal(str(abs(float(value)))).quantize(quantum, rounding=ROUND_HALF_EVEN))


def _round_price(value: float, price_precision: int) -> float:
    return float(f"{float(value):.{int(price_precision)}f}")


def run_share_ledger(
    frame: pd.DataFrame,
    target: pd.Series,
    *,
    funding_events: pd.DataFrame,
    cost_model: CostModel | None = None,
    starting_balance: float = 100000.0,
    max_leverage: float = 1.0,
    price_precision: int = 8,
    size_precision: int = 8,
    periods_per_year: int = PERIODS_PER_YEAR,
) -> dict[str, Any]:
    """Replay a target-fraction series with fixed base-asset quantity.

    Mirrors :class:`yuka.nautilus.strategy.SignalStrategy`: the target known at
    bar ``t``'s close is executed at the same close (which equals the next
    bar's open on a continuous grid), sizing the *change* to target fraction
    from pre-trade equity.  Funding is charged from raw settlement events on
    the position held during each bar, using the same event-driven ledger as
    the Nautilus adapter.
    """
    cost_model = cost_model or CostModel()
    close = pd.to_numeric(frame["close"], errors="coerce").to_numpy(dtype="float64")
    close = np.array([_round_price(x, price_precision) for x in close], dtype="float64")
    close_ms = pd.to_numeric(frame["ts_init_ms"], errors="raise").to_numpy(dtype="int64")
    open_ms = pd.to_numeric(frame["ts_event_ms"], errors="raise").to_numpy(dtype="int64")
    idx = pd.DatetimeIndex(frame.index)
    tgt = pd.Series(target).reindex(idx).fillna(0.0).to_numpy(dtype="float64")
    tgt = np.clip(tgt, -abs(float(max_leverage)), abs(float(max_leverage)))
    tgt[~np.isfinite(tgt)] = 0.0

    n = len(frame)
    balance = float(starting_balance)
    qty = 0.0
    entry = 0.0
    prev_target = 0.0
    last_close_ms = int(close_ms[-1]) if n else None

    records: list[dict[str, Any]] = []
    fills: list[dict[str, Any]] = []

    for i in range(n):
        c = float(close[i])
        eq = balance + (qty * (c - entry) if qty != 0.0 else 0.0)
        pos_fraction = (qty * c / eq) if eq > 0.0 else 0.0
        records.append(
            {
                "ts_event_ms": int(open_ms[i]),
                "ts_init_ms": int(close_ms[i]),
                "close": c,
                "target_fraction": float(tgt[i]),
                "position_qty": float(qty),
                "position_fraction": float(pos_fraction),
                "equity_usdt": float(eq),
                "balance_usdt": float(balance),
                "unrealized_pnl_usdt": float(eq - balance),
            }
        )

        target_i = float(tgt[i])
        if last_close_ms is not None and int(close_ms[i]) >= last_close_ms:
            prev_target = target_i
            continue
        delta_fraction = target_i - prev_target
        if abs(delta_fraction) > 1e-12 and eq > 0.0 and c > 0.0:
            desired_qty = target_i * eq / c
            delta_qty = desired_qty - qty
            qty_abs = _round_qty(delta_qty, size_precision)
            if qty_abs > 0.0:
                signed_delta = qty_abs if delta_qty > 0 else -qty_abs
                commission = qty_abs * c * cost_model.combined_rate
                balance -= commission
                if qty == 0.0 or (qty > 0.0 and signed_delta > 0.0) or (qty < 0.0 and signed_delta < 0.0):
                    new_qty = qty + signed_delta
                    entry = (qty * entry + signed_delta * c) / new_qty if new_qty != 0.0 else 0.0
                else:
                    close_qty = min(abs(signed_delta), abs(qty))
                    sign = 1.0 if qty > 0.0 else -1.0
                    balance += sign * close_qty * (c - entry)
                    new_qty = qty + signed_delta
                    if abs(new_qty) < 1e-12:
                        new_qty = 0.0
                        entry = 0.0
                    elif qty * new_qty < 0.0:
                        entry = c
                fills.append(
                    {
                        "ts_event_ms": int(close_ms[i]),
                        "ts_init_ms": int(close_ms[i]),
                        "side": "BUY" if signed_delta > 0 else "SELL",
                        "qty": float(qty_abs),
                        "price": float(c),
                        "notional": float(qty_abs * c),
                        "commission_usdt": float(commission),
                    }
                )
                qty = new_qty
        prev_target = target_i

    rec = pd.DataFrame(records)
    fills_frame = pd.DataFrame(fills)
    equity_usdt = pd.Series(rec["equity_usdt"].to_numpy(dtype="float64"), index=idx)
    pos_fraction = pd.Series(rec["position_fraction"].to_numpy(dtype="float64"), index=idx)
    step_ms = timeframe_ms_from_frame(close_ms)
    funding_cost_return = funding_cost_series(pos_fraction, funding_events, step_ms)
    funding_cost_usdt = funding_cost_return * equity_usdt
    net_equity_usdt = equity_usdt - funding_cost_usdt.cumsum()
    net_equity_norm = net_equity_usdt / float(starting_balance)
    net_returns = net_equity_norm.pct_change().fillna(0.0)
    net_returns.iloc[0] = 0.0

    turnover = pd.Series(0.0, index=idx)
    close_to_pos = {int(ms): i for i, ms in enumerate(close_ms)}
    for row in fills:
        t = close_to_pos.get(int(row["ts_event_ms"]))
        if t is None:
            continue
        eq = float(rec["equity_usdt"].iloc[t])
        frac = float(row["notional"]) / eq if eq > 0.0 else 0.0
        if t + 1 < n:
            turnover.iloc[t + 1] += frac
        else:
            turnover.iloc[t] += frac

    metrics = compute_metrics(
        net_returns,
        equity=net_equity_norm,
        periods_per_year=int(periods_per_year),
        turnover=turnover,
        positions=pos_fraction,
    )
    commission = float(fills_frame["commission_usdt"].sum()) if len(fills_frame) else 0.0
    fee_share = (cost_model.fee_bps / cost_model.one_way_bps) if cost_model.one_way_bps > 0 else 0.0
    fee_usdt = commission * fee_share
    slip_usdt = commission - fee_usdt
    return {
        "metrics": metrics,
        "records": rec,
        "fills": fills_frame,
        "equity_usdt": equity_usdt,
        "net_equity_usdt": net_equity_usdt,
        "net_equity_norm": net_equity_norm,
        "net_returns": net_returns,
        "positions": pos_fraction,
        "turnover": turnover,
        "funding_cost_return": funding_cost_return,
        "funding_cost_usdt": funding_cost_usdt,
        "commission_total_usdt": commission,
        "fee_usdt": float(fee_usdt),
        "slippage_usdt": float(slip_usdt),
        "n_trades": int(len(fills_frame)),
        "step_ms": int(step_ms),
    }


def timeframe_ms_from_frame(close_ms: np.ndarray) -> int:
    """Infer the bar interval from sorted close timestamps."""
    if len(close_ms) < 2:
        raise ValueError("need at least two bars to infer timeframe")
    diffs = np.diff(close_ms.astype("int64"))
    positive = diffs[diffs > 0]
    if len(positive) == 0:
        raise ValueError("bar close timestamps are not increasing")
    return int(np.min(positive))


def share_ledger_metrics(
    ledger: dict[str, Any],
    *,
    starting_balance: float = 100000.0,
) -> dict[str, Any]:
    """Return the same augmented metric shape as the Nautilus adapter."""
    base = dict(ledger["metrics"])
    pnl = float(ledger["net_equity_usdt"].iloc[-1]) - float(starting_balance)
    base.update(
        {
            "pnl_usdt": pnl,
            "n_trades": int(ledger["n_trades"]),
            "net_expectancy_usdt": pnl / max(int(ledger["n_trades"]), 1),
            "net_expectancy_return": float(base.get("total_return", float("nan"))) / max(int(ledger["n_trades"]), 1),
            "funding_cost_usdt": float(ledger["funding_cost_usdt"].sum()),
            "funding_cost_return": float(ledger["funding_cost_return"].sum()),
            "fee_cost_usdt": float(ledger["fee_usdt"]),
            "slippage_cost_usdt": float(ledger["slippage_usdt"]),
            "trade_cost_usdt": float(ledger["commission_total_usdt"]),
            "engine": "share_ledger_reference",
        }
    )
    return base
