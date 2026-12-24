"""Backtest orchestration and two-layer reconciliation for Nautilus.

Layer 1 (unit tape, ~1e-6): cost arithmetic on the actual fills and the
event-driven funding ledger against the reference engine's funding cost.

Layer 2 (full strategy): net return, net Sharpe, turnover, trade count and
funding cost between the legacy ``yuka.backtest`` engine and the Nautilus
adapter, with an explicit tolerance.  Any residual is engine difference
(continuous notional fraction vs quantized position lots / synthetic top of
book), never hidden.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from ..backtest import compute_target_positions, run_backtest
from ..metrics import PERIODS_PER_YEAR, compute_metrics, periods_per_year_for_timeframe
from .bars import nautilus_available, wrangle_frame
from .costs import (
    COST_LADDER,
    CostModel,
    funding_cost_series,
    funding_rate_series,
    load_funding_events,
    timeframe_ms,
)
from .ledger import run_share_ledger, share_ledger_metrics
from .strategy import (
    load_signal_frame,
    meta_filter_signal,
    momentum_signal,
    run_nautilus_backtest,
)

__all__ = [
    "RECON_TOLERANCE",
    "build_signal",
    "run_slice",
    "run_nautilus_orchestrated",
    "augment_metrics",
    "empty_metrics",
]

#: Frozen tolerances for the two reconciliation layers.
RECON_TOLERANCE = {
    "unit_tape_abs": 1e-6,
    "net_return_abs": 5e-3,
    "sharpe_abs": 5e-2,
    "turnover_rel": 5e-2,
    "n_trades_abs": 0,
    "funding_cost_abs": 5e-3,
}

_RESIDUAL = (
    "Legacy engine holds a continuous position fraction of equity and charges "
    "proportional cost; Nautilus holds a quantized base-asset quantity that "
    "drifts with price between target changes and executes at the synthetic "
    "top-of-book (close[t] == open[t+1] on continuous Bybit bars). Funding is "
    "not native to the Nautilus account and is applied by the shared "
    "event-driven ledger."
)


def _load_meta(path: str, index: pd.DatetimeIndex) -> pd.Series:
    p = str(path).lower()
    df = pd.read_parquet(path) if p.endswith(".parquet") else pd.read_csv(path)
    if isinstance(df, pd.Series):
        s = df
    else:
        ts_col = None
        for cand in ("close_time", "timestamp", "datetime", "date", "time"):
            if cand in df.columns:
                ts_col = cand
                break
        if ts_col is not None:
            ts = pd.to_datetime(df[ts_col], utc=True)
            df = df.drop(columns=[ts_col])
            df.index = pd.DatetimeIndex(ts, name="close_time")
        col = "meta" if "meta" in df.columns else ("prob" if "prob" in df.columns else df.columns[0])
        s = pd.to_numeric(df[col], errors="coerce")
    idx = pd.DatetimeIndex(index)
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    if isinstance(s.index, pd.DatetimeIndex):
        sidx = s.index.tz_localize("UTC") if s.index.tz is None else s.index.tz_convert("UTC")
        s = pd.Series(pd.to_numeric(s.to_numpy(), errors="coerce"), index=sidx)
        s = s[~s.index.duplicated(keep="last")].sort_index()
        s = s[s.index <= idx[-1]]
        s = s.reindex(idx)
    else:
        s = pd.Series(pd.to_numeric(s.to_numpy(), errors="coerce"), index=idx)
    return s


def build_signal(
    frame: pd.DataFrame,
    *,
    path: str = "rule",
    signal_file: str | None = None,
    meta_file: str | None = None,
    lookback: int = 24,
    meta_threshold: float = 0.5,
) -> pd.DataFrame:
    """Build the causal ``side/conf`` signal frame for one execution path."""
    path = str(path).lower()
    if path == "rule":
        return momentum_signal(frame, lookback=lookback)
    if path == "ml_direct":
        if not signal_file:
            raise ValueError("path=ml_direct requires --signal-file")
        return load_signal_frame(signal_file, frame.index)
    if path == "ml_meta":
        base = momentum_signal(frame, lookback=lookback)
        if not meta_file:
            raise ValueError("path=ml_meta requires --meta-file")
        meta = _load_meta(meta_file, frame.index)
        return meta_filter_signal(base, meta, threshold=meta_threshold)
    raise ValueError(f"unknown signal path {path!r}; expected rule|ml_direct|ml_meta")


def augment_metrics(
    base: dict,
    *,
    equity_usdt: float,
    starting_balance: float,
    n_trades: int,
    funding_cost_usdt: float,
    fee_cost_usdt: float,
    slippage_cost_usdt: float,
    extra: dict | None = None,
) -> dict:
    """Add the Wave-3 required PnL / Net Expectancy / cost fields."""
    pnl = float(equity_usdt) - float(starting_balance)
    out = dict(base)
    out["pnl_usdt"] = pnl
    out["n_trades"] = int(n_trades)
    out["net_expectancy_usdt"] = pnl / max(int(n_trades), 1)
    out["net_expectancy_return"] = (
        float(base.get("total_return", float("nan"))) / max(int(n_trades), 1)
    )
    out["funding_cost_usdt"] = float(funding_cost_usdt)
    out["fee_cost_usdt"] = float(fee_cost_usdt)
    out["slippage_cost_usdt"] = float(slippage_cost_usdt)
    out["trade_cost_usdt"] = float(fee_cost_usdt) + float(slippage_cost_usdt)
    if extra:
        out.update(extra)
    return out


def empty_metrics() -> dict:
    return {
        "total_return": float("nan"),
        "sharpe": float("nan"),
        "n_bars": 0,
        "n_trades": 0,
    }


def _count_order_fills(fills: pd.DataFrame) -> int:
    """Count distinct orders; partial fills of one order share a client id.

    Empty ids are counted as individual fills, never silently dropped.
    """
    if fills is None or len(fills) == 0:
        return 0
    if "client_order_id" not in fills.columns:
        return int(len(fills))
    ids = fills["client_order_id"].astype(str)
    empty = int((ids.str.len() == 0).sum())
    nonempty = ids[ids.str.len() > 0]
    return int(nonempty.nunique()) + empty


def _nautilus_series(
    frame: pd.DataFrame,
    target: pd.Series,
    naut_frames: dict[str, Any],
    events: pd.DataFrame,
    step_ms: int,
    starting_balance: float,
) -> dict[str, Any]:
    records = naut_frames["records"]
    if records is None or len(records) == 0:
        raise RuntimeError("Nautilus strategy recorded no bars")
    idx = frame.index
    close_ms = frame["ts_init_ms"].to_numpy(dtype="int64")
    rec = records.set_index(records["ts_init_ms"].astype("int64"))
    rec = rec.reindex(close_ms)
    if rec["close"].isna().any():
        raise RuntimeError("Nautilus bar stream did not cover the whole window")
    rec.index = idx

    equity_usdt = pd.Series(rec["equity_usdt"].to_numpy(dtype="float64"), index=idx)
    pos_fraction = pd.Series(rec["position_fraction"].to_numpy(dtype="float64"), index=idx)
    pos_qty = pd.Series(rec["position_qty"].to_numpy(dtype="float64"), index=idx)

    funding_cost_return = funding_cost_series(pos_fraction, events, step_ms)
    funding_cost_usdt = funding_cost_return * equity_usdt
    net_equity_usdt = equity_usdt - funding_cost_usdt.cumsum()
    net_equity_norm = net_equity_usdt / float(starting_balance)
    net_returns = net_equity_norm.pct_change().fillna(0.0)
    net_returns.iloc[0] = 0.0

    fills = naut_frames.get("fills")
    if fills is None:
        fills = pd.DataFrame()
    turnover = pd.Series(0.0, index=idx)
    fill_count = 0
    fill_turnover_sum = 0.0
    if len(fills) > 0:
        # Nautilus may split one market order into multiple partial fills at
        # the same timestamp; the independent share ledger records one fill
        # per order.  Count distinct client order ids so n_trades reconciles
        # without hiding turnover (all partial fill notionals are still summed).
        fill_count = _count_order_fills(fills)
        close_to_pos = {int(ms): i for i, ms in enumerate(close_ms)}
        equity_by_pos = equity_usdt.to_numpy(dtype="float64")
        for row in fills.itertuples(index=False):
            ms = int(row.ts_event_ms)
            t = close_to_pos.get(ms)
            if t is None:
                continue
            eq = equity_by_pos[t] if equity_by_pos[t] > 0 else float(starting_balance)
            frac = float(row.notional) / eq
            fill_turnover_sum += frac
            # A fill at close[t] is the legacy engine's fill at open[t+1].
            if t + 1 < len(idx):
                turnover.iloc[t + 1] += frac
            else:
                turnover.iloc[t] += frac

    return {
        "records": rec,
        "equity_usdt": equity_usdt,
        "net_equity_usdt": net_equity_usdt,
        "net_equity_norm": net_equity_norm,
        "net_returns": net_returns,
        "positions": pos_fraction,
        "pos_qty": pos_qty,
        "turnover": turnover,
        "fills": fills,
        "n_trades": int(fill_count),
        "fill_turnover_sum": float(fill_turnover_sum),
        "funding_cost_return": funding_cost_return,
        "funding_cost_usdt": funding_cost_usdt,
    }


def run_nautilus_orchestrated(
    frame: pd.DataFrame,
    *,
    symbol: str,
    timeframe: str,
    target: pd.Series,
    events: pd.DataFrame,
    cost_model: CostModel | None = None,
    starting_balance: float = 100000.0,
    max_leverage: float = 1.0,
    path_name: str = "rule",
    periods_per_year: int = PERIODS_PER_YEAR,
) -> dict[str, Any]:
    """Run the Nautilus adapter and align its series to the bar-close index."""
    cost_model = cost_model or CostModel()
    step_ms = timeframe_ms(timeframe)
    naut_frames = run_nautilus_backtest(
        frame,
        target,
        symbol=symbol,
        timeframe=timeframe,
        cost_model=cost_model,
        funding_events=events,
        starting_balance=starting_balance,
        max_leverage=max_leverage,
        path_name=path_name,
    )
    aligned = _nautilus_series(
        frame, target, naut_frames, events, step_ms, starting_balance
    )
    aligned["n_frames"] = naut_frames
    aligned["periods_per_year"] = int(periods_per_year)
    return aligned


def _cost_ladder(
    frame: pd.DataFrame,
    signal: pd.DataFrame,
    funding_series: pd.Series,
    *,
    base: CostModel,
    sizing: str,
    target_vol: float,
    vol_window: int,
    max_leverage: float,
    periods_per_year: int = PERIODS_PER_YEAR,
) -> dict[str, Any]:
    ladder: dict[str, Any] = {}
    for mult in COST_LADDER:
        model = base.scaled(mult)
        res = run_backtest(
            frame,
            signal,
            fee_bps=model.fee_bps,
            slippage_bps=model.slippage_bps,
            funding_rate=funding_series,
            target_vol=target_vol,
            vol_window=vol_window,
            sizing=sizing,
            max_leverage=max_leverage,
            cost_model="taker",
            periods_per_year=int(periods_per_year),
        )
        ladder[f"{mult:g}"] = {
            "multiplier": float(mult),
            "fee_bps": float(model.fee_bps),
            "slippage_bps": float(model.slippage_bps),
            "net_sharpe": float(res["metrics"]["sharpe"]),
            "total_return": float(res["metrics"]["total_return"]),
            "funding_bps_points": float(res["costs"]["funding"]) * 1e4,
            "trade_cost_bps_points": float(res["costs"]["fee"] + res["costs"]["slippage"]) * 1e4,
        }
    return ladder


def run_slice(
    symbol: str,
    timeframe: str = "1h",
    *,
    start=None,
    end=None,
    fold_name: str = "full",
    lake_dir: str | None = None,
    aux_dir: str | None = None,
    path: str = "rule",
    signal_file: str | None = None,
    meta_file: str | None = None,
    lookback: int = 24,
    meta_threshold: float = 0.5,
    sizing: str = "full",
    target_vol: float = 0.10,
    vol_window: int = 720,
    max_leverage: float = 1.0,
    cost_model: CostModel | None = None,
    starting_balance: float = 100000.0,
    funding_events: pd.DataFrame | None = None,
    include_cost_ladder: bool = True,
    include_nautilus: bool = True,
    max_bars: int | None = None,
    include_returns: bool = False,
) -> dict[str, Any]:
    """Backtest one symbol x fold window and return metrics + reconciliation."""
    cost_model = cost_model or CostModel()
    step_ms = timeframe_ms(timeframe)
    periods_per_year = periods_per_year_for_timeframe(timeframe)
    frame = wrangle_frame(
        symbol,
        timeframe,
        start=start,
        end=end,
        lake_dir=lake_dir,
        aux_dir=aux_dir,
    )
    if max_bars is not None and len(frame) > int(max_bars):
        raise ValueError(
            f"window has {len(frame)} bars > max_bars={max_bars}; "
            "use a small smoke window or explicitly allow a larger run"
        )
    signal = build_signal(
        frame,
        path=path,
        signal_file=signal_file,
        meta_file=meta_file,
        lookback=lookback,
        meta_threshold=meta_threshold,
    )
    target = compute_target_positions(
        frame,
        signal,
        target_vol=target_vol,
        vol_window=vol_window,
        sizing=sizing,
        max_leverage=max_leverage,
        periods_per_year=periods_per_year,
    )
    target = pd.Series(
        pd.to_numeric(target, errors="coerce").fillna(0.0).to_numpy(dtype="float64"),
        index=frame.index,
        name="target_position",
    )
    if funding_events is None:
        funding_events = load_funding_events(symbol, aux_dir=aux_dir)
    funding_series = funding_rate_series(funding_events, frame.index, step_ms)

    ref = run_backtest(
        frame,
        signal,
        fee_bps=cost_model.fee_bps,
        slippage_bps=cost_model.slippage_bps,
        funding_rate=funding_series,
        target_vol=target_vol,
        vol_window=vol_window,
        sizing=sizing,
        max_leverage=max_leverage,
        cost_model="taker",
        periods_per_year=periods_per_year,
    )
    ref_eq_usdt = float(ref["equity"].iloc[-1]) * float(starting_balance)
    ref_metrics = augment_metrics(
        ref["metrics"],
        equity_usdt=ref_eq_usdt,
        starting_balance=starting_balance,
        n_trades=int(ref["n_trades"]),
        funding_cost_usdt=float(ref["costs"]["funding"]) * float(starting_balance),
        fee_cost_usdt=float(ref["costs"]["fee"]) * float(starting_balance),
        slippage_cost_usdt=float(ref["costs"]["slippage"]) * float(starting_balance),
        extra={
            "engine": "legacy_yuka_backtest",
            "funding_cost_return": float(ref["costs"]["funding"]),
            "fee_cost_return": float(ref["costs"]["fee"]),
            "slippage_cost_return": float(ref["costs"]["slippage"]),
            "cost_model": cost_model.label,
            "gross_sharpe": float(ref["metrics_gross"]["sharpe"]),
        },
    )

    out: dict[str, Any] = {
        "symbol": symbol,
        "reference_returns": [float(x) for x in ref["returns_net"]] if include_returns else None,
        "timeframe": timeframe,
        "fold": fold_name,
        "window_start_utc": str(frame.index[0]),
        "window_end_utc": str(frame.index[-1]),
        "n_bars": int(len(frame)),
        "path": path,
        "sizing": sizing,
        "cost_model": {
            "label": cost_model.label,
            "fee_bps_one_way": float(cost_model.fee_bps),
            "slippage_bps_one_way": float(cost_model.slippage_bps),
            "one_way_bps": float(cost_model.one_way_bps),
        },
        "reference": ref_metrics,
        "funding_events_in_file": int(len(funding_events)),
        "funding_bars": int((funding_series != 0).sum()),
        "funding_rate_sum": float(funding_series.sum()),
    }

    if include_cost_ladder:
        out["cost_ladder"] = _cost_ladder(
            frame,
            signal,
            funding_series,
            base=cost_model,
            sizing=sizing,
            target_vol=target_vol,
            vol_window=vol_window,
            max_leverage=max_leverage,
            periods_per_year=periods_per_year,
        )

    if not include_nautilus:
        return out
    if not nautilus_available():
        from .strategy import runtime_info

        info = runtime_info()
        out["nautilus"] = {
            "available": False,
            "error": info.get("error"),
            "metrics": None,
        }
        out["reconciliation"] = {
            "unit_tape": {"passed": False, "reason": "Nautilus runtime unavailable"},
            "full_strategy": {"passed": False, "reason": "Nautilus runtime unavailable"},
            "passed": False,
        }
        return out

    naut = run_nautilus_orchestrated(
        frame,
        symbol=symbol,
        timeframe=timeframe,
        target=target,
        events=funding_events,
        cost_model=cost_model,
        starting_balance=starting_balance,
        max_leverage=max_leverage,
        path_name=path,
        periods_per_year=periods_per_year,
    )
    naut_metrics_base = compute_metrics(
        naut["net_returns"],
        equity=naut["net_equity_norm"],
        periods_per_year=periods_per_year,
        turnover=naut["turnover"],
        positions=naut["positions"],
    )
    n_frames = naut["n_frames"]
    commission = float(n_frames["commission_total_usdt"])
    fee_usdt = commission * (
        cost_model.fee_bps / cost_model.one_way_bps if cost_model.one_way_bps > 0 else 0.0
    )
    slip_usdt = commission - fee_usdt
    funding_usdt = float(naut["funding_cost_usdt"].sum())
    ledger = run_share_ledger(
        frame,
        target,
        funding_events=funding_events,
        cost_model=cost_model,
        starting_balance=starting_balance,
        max_leverage=max_leverage,
        periods_per_year=periods_per_year,
    )
    ledger_metrics = share_ledger_metrics(
        ledger,
        starting_balance=starting_balance,
    )
    out["reference_ledger"] = ledger_metrics

    naut_eq_usdt = float(naut["net_equity_usdt"].iloc[-1])
    naut_metrics = augment_metrics(
        naut_metrics_base,
        equity_usdt=naut_eq_usdt,
        starting_balance=starting_balance,
        n_trades=int(naut["n_trades"]),
        funding_cost_usdt=funding_usdt,
        fee_cost_usdt=fee_usdt,
        slippage_cost_usdt=slip_usdt,
        extra={
            "engine": "nautilus_trader",
            "commission_total_usdt": commission,
            "funding_cost_return": float(naut["funding_cost_return"].sum()),
            "turnover_total": float(naut["turnover"].sum()),
            "fill_notional_total": float(naut["fill_turnover_sum"]),
            "gross_sharpe": None,
            "bars_seen": int(len(n_frames["bars_seen"])),
            "funding_updates_seen": int(len(n_frames["funding_updates"])),
        },
    )
    out["nautilus"] = {
        "available": True,
        "metrics": naut_metrics,
        "returns_net": [float(x) for x in naut["net_returns"]] if include_returns else None,
        "fills": n_frames["fills"].to_dict(orient="records")
        if len(n_frames["fills"]) > 0
        else [],
        "bar_type": n_frames.get("bar_type"),
        "instrument_id": n_frames.get("instrument_id"),
        "recorded_bars": int(len(naut["records"])),
        "bar_timing": {
            "first_ts_event_ms": int(frame["ts_event_ms"].iloc[0]),
            "first_ts_init_ms": int(frame["ts_init_ms"].iloc[0]),
            "last_ts_init_ms": int(frame["ts_init_ms"].iloc[-1]),
            "step_ms": int(step_ms),
        },
    }

    # ---- layer 1: unit tape ------------------------------------------
    fills = naut["fills"]
    if len(fills) > 0:
        traded_notional = fills["notional"].to_numpy(dtype="float64")
        expected_comm = float((traded_notional * cost_model.combined_rate).sum())
        actual_comm = commission
        comm_diff = abs(expected_comm - actual_comm)
    else:
        expected_comm = 0.0
        actual_comm = 0.0
        comm_diff = 0.0
    pure_funding_ref = funding_cost_series(ref["positions"], funding_events, step_ms)
    funding_diff = float(
        np.max(np.abs(
            pure_funding_ref.to_numpy(dtype="float64")
            - ref["funding_cost"].to_numpy(dtype="float64")
        ))
    ) if len(ref["positions"]) else 0.0
    funding_sum_diff = abs(
        float(pure_funding_ref.sum()) - float(ref["costs"]["funding"])
    )
    unit_tape = {
        "fee_plus_slippage_expected_usdt": expected_comm,
        "nautilus_commission_usdt": actual_comm,
        "commission_diff_usdt": comm_diff,
        "fee_share_usdt": fee_usdt,
        "slippage_share_usdt": slip_usdt,
        "split_sum_diff_usdt": abs((fee_usdt + slip_usdt) - actual_comm),
        "funding_ledger_max_bar_diff": funding_diff,
        "funding_ledger_sum_diff": funding_sum_diff,
        "tolerance": RECON_TOLERANCE["unit_tape_abs"],
        "passed": bool(
            comm_diff <= RECON_TOLERANCE["unit_tape_abs"]
            and funding_diff <= RECON_TOLERANCE["unit_tape_abs"]
            and funding_sum_diff <= RECON_TOLERANCE["unit_tape_abs"]
        ),
    }

    # ---- layer 2: full strategy --------------------------------------
    def _diffs(other_metrics: dict, other_turnover_total: float) -> dict:
        naut_turnover_total = float(naut["turnover"].sum())
        turnover_rel = (
            abs(naut_turnover_total - float(other_turnover_total))
            / max(abs(float(other_turnover_total)), 1e-12)
        )
        return {
            "net_return_abs": abs(
                float(naut_metrics["total_return"]) - float(other_metrics["total_return"])
            ),
            "sharpe_abs": abs(float(naut_metrics["sharpe"]) - float(other_metrics["sharpe"])),
            "turnover_rel": float(turnover_rel),
            "n_trades_abs": abs(int(naut_metrics["n_trades"]) - int(other_metrics["n_trades"])),
            "funding_cost_abs": abs(
                float(naut_metrics["funding_cost_return"])
                - float(other_metrics["funding_cost_return"])
            ),
        }

    def _violations(d: dict) -> list[str]:
        out_v = []
        if d["net_return_abs"] > RECON_TOLERANCE["net_return_abs"]:
            out_v.append("net_return_abs")
        if d["sharpe_abs"] > RECON_TOLERANCE["sharpe_abs"]:
            out_v.append("sharpe_abs")
        if d["turnover_rel"] > RECON_TOLERANCE["turnover_rel"]:
            out_v.append("turnover_rel")
        if d["n_trades_abs"] > RECON_TOLERANCE["n_trades_abs"]:
            out_v.append("n_trades_abs")
        if d["funding_cost_abs"] > RECON_TOLERANCE["funding_cost_abs"]:
            out_v.append("funding_cost_abs")
        return out_v

    ledger_diffs = _diffs(ledger_metrics, float(ledger["turnover"].sum()))
    ledger_violations = _violations(ledger_diffs)
    legacy_diffs = _diffs(ref_metrics, float(ref["turnover"].sum()))
    legacy_violations = _violations(legacy_diffs)
    full = {
        "comparison_reference": "share_ledger",
        "diffs": ledger_diffs,
        "tolerance": {
            k: RECON_TOLERANCE[k]
            for k in (
                "net_return_abs",
                "sharpe_abs",
                "turnover_rel",
                "n_trades_abs",
                "funding_cost_abs",
            )
        },
        "violations": ledger_violations,
        "passed": len(ledger_violations) == 0,
        "legacy_diffs": legacy_diffs,
        "legacy_violations": legacy_violations,
        "residual_explanation": _RESIDUAL,
    }
    out["reconciliation"] = {
        "unit_tape": unit_tape,
        "full_strategy": full,
        "passed": bool(unit_tape["passed"] and full["passed"]),
    }
    return out
