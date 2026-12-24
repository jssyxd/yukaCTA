"""NautilusTrader strategy adapter for bar-close signals.

Timing contract
---------------
* A bar is delivered to ``on_bar`` only at its **close** (``ts_init``).  The
  strategy records every bar received and asserts monotonic close times and
  that ``ts_init == ts_event + timeframe``.
* A signal/target is looked up for the *current* bar's close timestamp only
  (exact timestamp match, no forward fill): row ``t`` cannot see row ``t+1``.
* The target position computed at bar ``t``'s close is submitted as a market
  order during ``on_bar(t)``.  Nautilus executes it at the current synthetic
  top-of-book, whose last price is ``close[t]``; on Bybit's continuous 1h/4h
  grid ``close[t] == open[t+1]``, so this is the same fill as the legacy
  engine's next-open fill.  The transformation ratio (fee + slippage) is
  charged by the instrument's ``taker_fee`` and reconciled to ~1e-6 against
  the pure cost model.
* Funding is not native to the Nautilus backtest account: raw settlement
  events are fed as ``FundingRateUpdate`` data and charged by the pure
  event-driven ledger in :mod:`yuka.nautilus.costs` on the recorded position
  series.

The strategy supports rule, ML-direct and ML-meta signal paths by accepting
any pre-computed, causal ``target`` fraction series (the runner builds those
from the same pure signal functions for every path).  NautilusTrader imports
are centralized in :mod:`yuka.nautilus.bars` and guarded so the pure helpers
stay importable if the runtime is missing.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Any

import numpy as np
import pandas as pd

from . import bars as _bars
from .bars import (
    NAUTILUS_IMPORT_ERROR,
    _require_nautilus,
    bar_type_for,
    funding_updates,
    instrument_id_for,
    make_instrument,
    nautilus_available,
    to_nautilus_bars,
)
from .costs import CostModel, timeframe_ms

__all__ = [
    "NAUTILUS_IMPORT_ERROR",
    "nautilus_available",
    "SignalStrategyConfig",
    "SignalStrategy",
    "momentum_signal",
    "meta_filter_signal",
    "load_signal_frame",
    "target_lookup_map",
    "run_nautilus_backtest",
    "runtime_info",
]

if NAUTILUS_IMPORT_ERROR is None:
    from nautilus_trader.backtest.config import BacktestEngineConfig
    from nautilus_trader.backtest.engine import BacktestEngine
    from nautilus_trader.config import LoggingConfig, StrategyConfig
    from nautilus_trader.model.enums import AccountType, OmsType, OrderSide, TimeInForce
    from nautilus_trader.model.identifiers import TraderId
    from nautilus_trader.model.objects import Money
    from nautilus_trader.trading.strategy import Strategy

    class SignalStrategyConfig(StrategyConfig, frozen=True):
        """Minimal Nautilus strategy config."""

        instrument_id: Any
        bar_type: Any

    class SignalStrategy(Strategy):
        """Execute a causal target-fraction series at bar close -> next open."""

        def __init__(
            self,
            config: SignalStrategyConfig,
            target: pd.Series,
            *,
            last_bar_close_ms: int | None = None,
            expected_step_ns: int | None = None,
            max_leverage: float = 1.0,
            venue: str = "BYBIT",
            quote_currency: str = "USDT",
            starting_equity: float = 100000.0,
            path_name: str = "rule",
        ) -> None:
            super().__init__(config)
            self._target_by_close_ms = target_lookup_map(target)
            self._last_bar_close_ms = last_bar_close_ms
            self._expected_step_ns = expected_step_ns
            self._max_leverage = float(abs(max_leverage))
            self._venue_name = venue
            self._quote_currency = str(quote_currency)
            self._starting_equity = float(starting_equity)
            self._path_name = path_name
            self._prev_target = 0.0
            self._last_seen_close_ns: int | None = None
            self.instrument = None
            self._records: list[dict[str, Any]] = []
            self._fills: list[dict[str, Any]] = []
            self._funding_updates: list[dict[str, Any]] = []
            self._bars_seen: list[dict[str, Any]] = []

        # -- lifecycle -------------------------------------------------
        def on_start(self) -> None:
            self.instrument = self.cache.instrument(self.config.instrument_id)
            if self.instrument is None:
                self.log.error(
                    f"Could not find instrument for {self.config.instrument_id}"
                )
                self.stop()
                return
            self.subscribe_bars(self.config.bar_type)
            try:
                self.subscribe_funding_rates(self.config.instrument_id)
            except Exception:
                # Funding updates are optional for venues/data without them.
                pass

        def on_bar(self, bar) -> None:
            close_ns = int(bar.ts_init)
            event_ns = int(bar.ts_event)
            if self._expected_step_ns is not None:
                if close_ns - event_ns != int(self._expected_step_ns):
                    raise RuntimeError(
                        "bar timing violation: ts_init - ts_event != timeframe "
                        f"({close_ns - event_ns} != {self._expected_step_ns})"
                    )
            if self._last_seen_close_ns is not None and close_ns <= self._last_seen_close_ns:
                raise RuntimeError("bar timing violation: non-increasing bar close")
            clock_ns = int(self.clock.timestamp_ns())
            if close_ns > clock_ns:
                raise RuntimeError(
                    "bar visibility violation: bar close is in the future "
                    f"({close_ns} > {clock_ns})"
                )
            self._last_seen_close_ns = close_ns
            close_ms = close_ns // 1_000_000
            event_ms = event_ns // 1_000_000

            self._bars_seen.append(
                {
                    "ts_event_ms": event_ms,
                    "ts_init_ms": close_ms,
                    "open": float(bar.open),
                    "high": float(bar.high),
                    "low": float(bar.low),
                    "close": float(bar.close),
                    "volume": float(bar.volume),
                    "bars_seen_so_far": len(self._bars_seen) + 1,
                }
            )

            # Pre-trade state at this bar's close: this is the position held
            # through the bar that just closed, marked to its close.
            acct = self.portfolio.account(self.config.instrument_id.venue)
            bal_money = acct.balance_total(self.instrument.quote_currency)
            balance = float(bal_money.as_double()) if bal_money is not None else 0.0
            upnl_money = self.portfolio.unrealized_pnl(self.config.instrument_id)
            unrealized = float(upnl_money.as_double()) if upnl_money is not None else 0.0
            equity = balance + unrealized
            net_pos = self.portfolio.net_position(self.config.instrument_id)
            pos_qty = float(net_pos) if net_pos is not None else 0.0
            close_price = float(bar.close)
            pos_fraction = (
                pos_qty * close_price / equity if equity > 0 else 0.0
            )

            target = float(self._target_by_close_ms.get(close_ms, 0.0))
            if not np.isfinite(target):
                target = 0.0
            target = float(np.clip(target, -self._max_leverage, self._max_leverage))

            self._records.append(
                {
                    "ts_event_ms": event_ms,
                    "ts_init_ms": close_ms,
                    "open": float(bar.open),
                    "high": float(bar.high),
                    "low": float(bar.low),
                    "close": close_price,
                    "volume": float(bar.volume),
                    "target_fraction": target,
                    "prev_target_fraction": self._prev_target,
                    "position_qty": pos_qty,
                    "position_fraction": pos_fraction,
                    "equity_usdt": equity,
                    "balance_usdt": balance,
                    "unrealized_pnl_usdt": unrealized,
                    "clock_ns": clock_ns,
                    "bars_seen_so_far": len(self._bars_seen),
                }
            )

            # Last bar has no next open in the window; the legacy engine also
            # never executes the last row's target.
            if self._last_bar_close_ms is not None and close_ms >= int(self._last_bar_close_ms):
                self._prev_target = target
                return

            delta_fraction = target - self._prev_target
            if abs(delta_fraction) > 1e-12 and equity > 0 and close_price > 0:
                # Size the trade to hit the target fraction exactly at the
                # fill (resets any price-drift between target changes).
                desired_qty = target * equity / close_price
                delta_qty = desired_qty - pos_qty
                qty_abs = abs(delta_qty)
                if qty_abs > 0:
                    qty = self.instrument.make_qty(Decimal(str(qty_abs)))
                    if qty.as_double() > 0:
                        side = OrderSide.BUY if delta_qty > 0 else OrderSide.SELL
                        order = self.order_factory.market(
                            instrument_id=self.config.instrument_id,
                            order_side=side,
                            quantity=qty,
                            time_in_force=TimeInForce.GTC,
                        )
                        self.submit_order(order)
            self._prev_target = target

        def on_order_filled(self, event) -> None:
            commission = (
                float(event.commission.as_double())
                if getattr(event, "commission", None) is not None
                else 0.0
            )
            qty = float(event.last_qty)
            price = float(event.last_px)
            self._fills.append(
                {
                    "ts_event_ms": int(event.ts_event) // 1_000_000,
                    "ts_init_ms": int(event.ts_init) // 1_000_000,
                    "side": "BUY" if bool(event.is_buy) else "SELL",
                    "qty": qty,
                    "price": price,
                    "notional": qty * price,
                    "commission_usdt": commission,
                    "order_type": str(event.order_type),
                    "client_order_id": str(getattr(event, "client_order_id", "")),
                }
            )

        def on_funding_rate(self, funding_rate) -> None:
            self._funding_updates.append(
                {
                    "ts_event_ms": int(funding_rate.ts_event) // 1_000_000,
                    "ts_init_ms": int(funding_rate.ts_init) // 1_000_000,
                    "rate": float(funding_rate.rate),
                    "instrument_id": str(funding_rate.instrument_id),
                }
            )

        # -- extraction ------------------------------------------------
        def result_frames(self) -> dict[str, pd.DataFrame]:
            def _df(rows: list[dict[str, Any]]) -> pd.DataFrame:
                return pd.DataFrame(rows)

            return {
                "bars_seen": _df(self._bars_seen),
                "records": _df(self._records),
                "fills": _df(self._fills),
                "funding_updates": _df(self._funding_updates),
            }

else:  # pragma: no cover - only when the runtime is missing

    class SignalStrategyConfig:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            raise RuntimeError(
                "nautilus_trader runtime unavailable: "
                f"{type(NAUTILUS_IMPORT_ERROR).__name__}: {NAUTILUS_IMPORT_ERROR}"
            )

    class SignalStrategy:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            raise RuntimeError(
                "nautilus_trader runtime unavailable: "
                f"{type(NAUTILUS_IMPORT_ERROR).__name__}: {NAUTILUS_IMPORT_ERROR}"
            )


def runtime_info() -> dict[str, Any]:
    """Report whether the Nautilus runtime is usable and its version."""
    if NAUTILUS_IMPORT_ERROR is not None:
        return {
            "available": False,
            "error": f"{type(NAUTILUS_IMPORT_ERROR).__name__}: {NAUTILUS_IMPORT_ERROR}",
        }
    import nautilus_trader

    return {"available": True, "version": getattr(nautilus_trader, "__version__", "unknown")}


# ---------------------------------------------------------------------------
# pure signal helpers (usable without the Nautilus runtime)
# ---------------------------------------------------------------------------
def _as_utc_index(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    idx = pd.DatetimeIndex(index)
    if idx.tz is None:
        return idx.tz_localize("UTC")
    return idx.tz_convert("UTC")


def momentum_signal(
    bars: pd.DataFrame,
    *,
    lookback: int = 24,
    threshold: float = 0.0,
) -> pd.DataFrame:
    """Causal rule baseline: trailing log-return momentum sign.

    Uses only bars at or before row ``t`` (via ``shift``), emitting
    ``side in {-1, 0, 1}`` and ``conf in [0, 1]`` indexed by bar close.
    """
    if lookback < 1:
        raise ValueError("lookback must be >= 1")
    close = pd.to_numeric(bars["close"], errors="coerce")
    ret = np.log(close / close.shift(int(lookback)))
    side = np.where(ret > threshold, 1.0, np.where(ret < -threshold, -1.0, 0.0))
    side = pd.Series(side, index=bars.index, dtype="float64").fillna(0.0)
    conf = pd.Series(np.where(side != 0.0, 1.0, 0.0), index=bars.index, dtype="float64")
    out = pd.DataFrame({"side": side, "conf": conf})
    out.index = _as_utc_index(out.index)
    out.index.name = "close_time"
    return out


def load_signal_frame(path: str, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Load an ML/rule signal frame aligned by UTC bar-close timestamp.

    Accepts parquet or CSV with ``side``/``conf`` or a single ``prediction``
    column (positive -> long, negative -> short).  Alignment is by timestamp,
    never by positional row number; look-ahead rows after ``index`` are
    dropped rather than used.
    """
    p = str(path).lower()
    if p.endswith(".parquet"):
        df = pd.read_parquet(path)
    else:
        df = pd.read_csv(path)
    ts_col = None
    for cand in ("close_time", "timestamp", "datetime", "date", "time"):
        if cand in df.columns:
            ts_col = cand
            break
    if ts_col is not None:
        ts = pd.to_datetime(df[ts_col], utc=True)
        df = df.drop(columns=[ts_col])
        df.index = pd.DatetimeIndex(ts, name="close_time")
    elif not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("signal file needs a timestamp column or DatetimeIndex")
    idx = _as_utc_index(index)
    df.index = _as_utc_index(df.index)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    # Never expose rows later than the evaluation window's last bar.
    df = df[df.index <= idx[-1]]
    df = df.reindex(idx)
    if "side" not in df.columns and "conf" not in df.columns:
        if "prediction" in df.columns:
            pred = pd.to_numeric(df["prediction"], errors="coerce").fillna(0.0)
            df["side"] = np.sign(pred)
            df["conf"] = 1.0
        else:
            raise ValueError("signal file needs side/conf or prediction columns")
    side = pd.to_numeric(df.get("side", 0.0), errors="coerce").fillna(0.0)
    side = np.sign(side)
    conf = pd.to_numeric(df.get("conf", 1.0), errors="coerce").fillna(0.0)
    conf = conf.clip(0.0, 1.0)
    conf = conf.where(side != 0.0, 0.0)
    out = pd.DataFrame({"side": side.astype("float64"), "conf": conf.astype("float64")}, index=idx)
    out.index.name = "close_time"
    return out


def meta_filter_signal(
    signal: pd.DataFrame,
    meta: pd.Series,
    *,
    threshold: float = 0.5,
) -> pd.DataFrame:
    """ML meta-label path: keep/take a rule signal only when meta >= threshold.

    ``meta`` is a probability-like score indexed by bar close.  The filter
    only scales confidence (never flips direction) and is applied pointwise.
    """
    idx = _as_utc_index(signal.index)
    side = pd.to_numeric(signal["side"].reindex(idx), errors="coerce").fillna(0.0)
    conf = pd.to_numeric(signal["conf"].reindex(idx), errors="coerce").fillna(0.0)
    if isinstance(meta, pd.DataFrame):
        col = "meta" if "meta" in meta.columns else meta.columns[0]
        m = meta[col]
    else:
        m = meta
    m = pd.to_numeric(m, errors="coerce").reindex(idx).fillna(0.0)
    keep = (m >= float(threshold)).astype("float64")
    out = pd.DataFrame(
        {"side": np.sign(side) * keep, "conf": (conf.clip(0.0, 1.0) * keep)},
        index=idx,
    )
    out.index.name = "close_time"
    return out


def target_lookup_map(target: pd.Series) -> dict[int, float]:
    """Map bar-close epoch ms -> target fraction (exact timestamps only)."""
    if target is None:
        return {}
    s = pd.Series(target)
    if not isinstance(s.index, pd.DatetimeIndex):
        raise TypeError("target must be indexed by bar-close timestamps")
    idx = _as_utc_index(s.index)
    ms = (idx.asi8 // 1_000_000).astype("int64")
    vals = pd.to_numeric(s.to_numpy(dtype="float64"), errors="coerce")
    out: dict[int, float] = {}
    for m, v in zip(ms, vals):
        if np.isfinite(v):
            out[int(m)] = float(v)
    return out


def run_nautilus_backtest(
    frame: pd.DataFrame,
    target: pd.Series,
    *,
    symbol: str,
    timeframe: str = "1h",
    cost_model: CostModel | None = None,
    funding_events: pd.DataFrame | None = None,
    starting_balance: float = 100000.0,
    venue: str = "BYBIT",
    quote_currency: str = "USDT",
    price_precision: int = 8,
    size_precision: int = 8,
    max_leverage: float = 1.0,
    path_name: str = "rule",
) -> dict[str, Any]:
    """Run one small Nautilus backtest over the wrangled governed window."""
    _require_nautilus()
    cost_model = cost_model or CostModel()
    step_ms = timeframe_ms(timeframe)
    close_ms = frame["ts_init_ms"].to_numpy(dtype="int64")
    open_ms = frame["ts_event_ms"].to_numpy(dtype="int64")
    if len(frame) < 2:
        raise ValueError("need at least 2 bars for a backtest")

    bar_type = bar_type_for(symbol, timeframe, venue)
    instrument = make_instrument(
        symbol,
        venue=venue,
        quote_currency=quote_currency,
        taker_fee_rate=cost_model.combined_rate,
        price_precision=price_precision,
        size_precision=size_precision,
    )
    bars = to_nautilus_bars(
        frame, bar_type, price_precision=price_precision, size_precision=size_precision
    )

    engine = BacktestEngine(
        config=BacktestEngineConfig(
            trader_id=TraderId("YUKA-NT-001"),
            logging=LoggingConfig(log_level="ERROR"),
        )
    )
    strategy = None
    try:
        engine.add_venue(
            venue=instrument.id.venue,
            oms_type=OmsType.NETTING,
            account_type=AccountType.MARGIN,
            starting_balances=[Money(float(starting_balance), instrument.quote_currency)],
            base_currency=instrument.quote_currency,
            default_leverage=Decimal("1"),
            bar_execution=True,
            trade_execution=False,
            reject_stop_orders=True,
            support_gtd_orders=True,
            support_contingent_orders=False,
            use_position_ids=True,
            use_random_ids=False,
            use_reduce_only=True,
        )
        engine.add_instrument(instrument)
        engine.add_data(bars)
        if funding_events is not None and len(funding_events) > 0:
            updates = funding_updates(
                funding_events,
                instrument.id,
                start_ms=int(open_ms[0]) + 1,
                end_ms=int(close_ms[-1]),
            )
            if updates:
                engine.add_data(updates)

        strategy = SignalStrategy(
            SignalStrategyConfig(instrument_id=instrument.id, bar_type=bar_type),
            target,
            last_bar_close_ms=int(close_ms[-1]),
            expected_step_ns=int(step_ms) * 1_000_000,
            max_leverage=max_leverage,
            venue=venue,
            quote_currency=quote_currency,
            starting_equity=starting_balance,
            path_name=path_name,
        )
        engine.add_strategy(strategy)
        engine.run()
        frames = strategy.result_frames()
        frames["instrument_id"] = str(instrument.id)
        frames["bar_type"] = str(bar_type)
        frames["starting_balance"] = float(starting_balance)
        frames["path_name"] = path_name
        if len(frames["fills"]) > 0:
            frames["commission_total_usdt"] = float(
                frames["fills"]["commission_usdt"].sum()
            )
        else:
            frames["commission_total_usdt"] = 0.0
        return frames
    finally:
        try:
            engine.dispose()
        except Exception:
            pass
