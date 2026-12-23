"""Governed Bybit bar wrangler for NautilusTrader.

Timestamp contract (``spec/wave3/data_contract.md`` §3 and plan §7.1):

* the governed lake stores ``timestamp`` as the bar **open** in UTC ms;
* a Nautilus ``Bar`` carries
  ``ts_event = open_ms`` and ``ts_init = open_ms + timeframe`` (bar close);
* only bars whose close ``<= now`` are emitted;
* the strategy receives bar ``t`` at its close, so a signal formed on row
  ``t`` cannot see row ``t + 1``.

NautilusTrader imports are kept inside the functions that need them so the
pure timestamp wrangling and visibility helpers remain usable without the
runtime installed.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Any

import numpy as np
import pandas as pd

from ..data import load_governed_bars, resolve_aux_dir
from .costs import timeframe_ms

__all__ = [
    "NAUTILUS_IMPORT_ERROR",
    "nautilus_available",
    "wrangle_frame",
    "visible_frame",
    "bar_type_for",
    "make_instrument",
    "to_nautilus_bars",
    "funding_updates",
    "instrument_id_for",
]

try:  # pragma: no cover - exercised by the runtime availability test
    import nautilus_trader  # noqa: F401
    from nautilus_trader.backtest.config import BacktestEngineConfig, BacktestVenueConfig
    from nautilus_trader.backtest.engine import BacktestEngine
    from nautilus_trader.config import LoggingConfig, StrategyConfig
    from nautilus_trader.model.currencies import Currency
    from nautilus_trader.model.data import (
        Bar,
        BarSpecification,
        BarType,
        FundingRateUpdate,
    )
    from nautilus_trader.model.enums import (
        AccountType,
        AggregationSource,
        BarAggregation,
        OmsType,
        OrderSide,
        PriceType,
        TimeInForce,
    )
    from nautilus_trader.model.identifiers import InstrumentId, Symbol, TraderId, Venue
    from nautilus_trader.model.instruments import CryptoPerpetual
    from nautilus_trader.model.objects import Money, Price, Quantity
    from nautilus_trader.trading.strategy import Strategy

    NAUTILUS_IMPORT_ERROR: Exception | None = None
except Exception as exc:  # pragma: no cover - only when runtime absent
    NAUTILUS_IMPORT_ERROR = exc


def nautilus_available() -> bool:
    """True when the NautilusTrader runtime imported successfully."""
    return NAUTILUS_IMPORT_ERROR is None


def _require_nautilus() -> None:
    if NAUTILUS_IMPORT_ERROR is not None:
        raise RuntimeError(
            "nautilus_trader runtime is unavailable: "
            f"{type(NAUTILUS_IMPORT_ERROR).__name__}: {NAUTILUS_IMPORT_ERROR}"
        )


def _to_ms(value: Any) -> int:
    if isinstance(value, (int, np.integer)):
        return int(value)
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    else:
        ts = ts.tz_convert("UTC")
    return int(ts.value // 1_000_000)


def instrument_id_for(symbol: str, venue: str = "BYBIT"):
    """``BTCUSDT`` -> ``BTCUSDT-PERP.BYBIT``."""
    _require_nautilus()
    raw = symbol if symbol.endswith("-PERP") else f"{symbol}-PERP"
    return InstrumentId(Symbol(raw), Venue(venue))


def wrangle_frame(
    symbol: str,
    timeframe: str = "1h",
    *,
    start=None,
    end=None,
    lake_dir: str | None = None,
    aux_dir: str | None = None,
    now=None,
) -> pd.DataFrame:
    """Load governed bars and attach explicit open/close epoch-ms timestamps.

    Window bounds are half-open ``[start, end)`` on the **bar-close** time
    (the governed loader itself treats ``start``/``end`` inclusively, so the
    half-open rule is enforced here).  Returned frame is indexed by UTC
    bar-close time and carries ``ts_event_ms`` (bar open) and ``ts_init_ms``
    (bar close), which are exactly the Nautilus ``ts_event``/``ts_init``
    values divided by ``1e6``.
    """
    step_ms = timeframe_ms(timeframe)
    df = load_governed_bars(
        symbol,
        timeframe,
        lake_dir=lake_dir,
        aux_dir=aux_dir,
    ).copy()
    if len(df) == 0:
        raise ValueError(f"no governed bars for {symbol}/{timeframe}")

    idx = pd.DatetimeIndex(df.index)
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    else:
        idx = idx.tz_convert("UTC")
    df.index = idx

    close_ms = (idx.asi8 // 1_000_000).astype("int64")
    open_ms = close_ms - step_ms
    if np.any(close_ms - open_ms != step_ms):
        raise ValueError("timestamp wrangling produced inconsistent intervals")

    # Only closed bars may be visible.
    as_of_ms = _to_ms(now) if now is not None else int(pd.Timestamp.now(tz="UTC").value // 1_000_000)
    keep = close_ms <= as_of_ms
    if not np.all(keep):
        df = df.iloc[np.asarray(keep)]
        idx = pd.DatetimeIndex(df.index)
        close_ms = (idx.asi8 // 1_000_000).astype("int64")
        open_ms = close_ms - step_ms

    if start is not None:
        lo = _to_ms(start)
        mask = close_ms >= lo
        df = df.iloc[np.asarray(mask)]
        idx = pd.DatetimeIndex(df.index)
        close_ms = (idx.asi8 // 1_000_000).astype("int64")
        open_ms = close_ms - step_ms
    if end is not None:
        hi = _to_ms(end)
        mask = close_ms < hi  # half-open [start, end)
        df = df.iloc[np.asarray(mask)]
        idx = pd.DatetimeIndex(df.index)
        close_ms = (idx.asi8 // 1_000_000).astype("int64")
        open_ms = close_ms - step_ms

    if len(df) == 0:
        raise ValueError(
            f"no governed bars for {symbol}/{timeframe} in window"
        )

    out = df.reset_index().rename(columns={"index": "close_time"})
    out.insert(0, "ts_event_ms", open_ms)
    out.insert(1, "ts_init_ms", close_ms)
    out.insert(2, "ts_event_ns", (open_ms * 1_000_000).astype("int64"))
    out.insert(3, "ts_init_ns", (close_ms * 1_000_000).astype("int64"))
    out.index = idx
    out.index.name = "close_time"
    if np.any((out["ts_init_ns"] - out["ts_event_ns"]).to_numpy() != step_ms * 1_000_000):
        raise ValueError("ts_init - ts_event does not equal the timeframe")
    return out


def visible_frame(frame: pd.DataFrame, as_of_ms: int) -> pd.DataFrame:
    """Return only bars whose close (``ts_init_ms``) is <= ``as_of_ms``.

    A bar closing at ``C`` is observable at ``C``; the next bar (opening at
    ``C``) is not visible until it closes.
    """
    if "ts_init_ms" not in frame.columns:
        raise ValueError("frame is missing ts_init_ms; call wrangle_frame first")
    return frame.loc[frame["ts_init_ms"].to_numpy(dtype="int64") <= int(as_of_ms)]


def bar_type_for(symbol: str, timeframe: str = "1h", venue: str = "BYBIT"):
    """Build an external LAST-price Nautilus ``BarType`` for the venue."""
    _require_nautilus()
    step_ms = timeframe_ms(timeframe)
    if step_ms % 3_600_000 == 0:
        step, agg = step_ms // 3_600_000, BarAggregation.HOUR
    elif step_ms % 60_000 == 0:
        step, agg = step_ms // 60_000, BarAggregation.MINUTE
    else:
        raise ValueError(f"unsupported Nautilus bar aggregation for {timeframe!r}")
    spec = BarSpecification(int(step), agg, PriceType.LAST)
    return BarType(instrument_id_for(symbol, venue), spec, AggregationSource.EXTERNAL)


def make_instrument(
    symbol: str,
    *,
    venue: str = "BYBIT",
    quote_currency: str = "USDT",
    taker_fee_rate: float = 0.00075,
    price_precision: int = 8,
    size_precision: int = 8,
    margin_init: str = "0.05",
    margin_maint: str = "0.025",
    min_notional: float | None = None,
):
    """Build a CryptoPerpetual fixture for Bybit linear perpetuals.

    ``taker_fee_rate`` is the combined proportional cost (fee + slippage) so
    the Nautilus account commission matches the pure cost model.
    """
    _require_nautilus()
    if symbol.endswith("-PERP"):
        raw = symbol[: -len("-PERP")]
    else:
        raw = symbol
    if raw.endswith(quote_currency):
        base_code = raw[: -len(quote_currency)]
    else:
        base_code = raw[:3]
    base = Currency.from_str(base_code)
    quote = Currency.from_str(quote_currency)
    increment = Price.from_str(f"{10.0 ** (-price_precision):.{price_precision}f}")
    size_inc = Quantity.from_str(f"{10.0 ** (-size_precision):.{size_precision}f}")
    return CryptoPerpetual(
        instrument_id=instrument_id_for(raw, venue),
        raw_symbol=Symbol(raw),
        base_currency=base,
        quote_currency=quote,
        settlement_currency=quote,
        is_inverse=False,
        price_precision=int(price_precision),
        size_precision=int(size_precision),
        price_increment=increment,
        size_increment=size_inc,
        max_quantity=Quantity.from_str(f"{1e9:.{size_precision}f}"),
        min_quantity=size_inc,
        max_notional=None,
        min_notional=(
            Money(float(min_notional), quote) if min_notional is not None else None
        ),
        max_price=None,
        min_price=None,
        margin_init=Decimal(str(margin_init)),
        margin_maint=Decimal(str(margin_maint)),
        maker_fee=Decimal("0"),
        taker_fee=Decimal(str(taker_fee_rate)),
        ts_event=0,
        ts_init=0,
    )


def to_nautilus_bars(
    frame: pd.DataFrame,
    bar_type,
    *,
    price_precision: int = 8,
    size_precision: int = 8,
) -> list:
    """Convert a wrangled frame into Nautilus ``Bar`` objects.

    ``ts_event`` is the bar-open epoch in nanoseconds; ``ts_init`` is the
    bar-close epoch in nanoseconds (``open + timeframe``).
    """
    _require_nautilus()
    required = {"ts_event_ns", "ts_init_ns", "open", "high", "low", "close", "volume"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"frame missing columns {sorted(missing)}")
    bars = []
    for row in frame.itertuples(index=False):
        ts_event = int(row.ts_event_ns)
        ts_init = int(row.ts_init_ns)
        if ts_init <= ts_event:
            raise ValueError("bar ts_init must be after ts_event")
        bars.append(
            Bar(
                bar_type,
                Price.from_str(f"{float(row.open):.{price_precision}f}"),
                Price.from_str(f"{float(row.high):.{price_precision}f}"),
                Price.from_str(f"{float(row.low):.{price_precision}f}"),
                Price.from_str(f"{float(row.close):.{price_precision}f}"),
                Quantity.from_str(f"{max(float(row.volume), 0.0):.{size_precision}f}"),
                ts_event,
                ts_init,
            )
        )
    return bars


def funding_updates(
    events: pd.DataFrame,
    instrument_id,
    *,
    start_ms: int | None = None,
    end_ms: int | None = None,
):
    """Build ``FundingRateUpdate`` events carrying the raw settlement timestamps.

    Each event keeps its actual ``funding_ms``; no exchange schedule is
    synthesised.
    """
    _require_nautilus()
    if events is None or len(events) == 0:
        return []
    ts = pd.to_numeric(events["funding_ms"], errors="raise").to_numpy(dtype="int64")
    rates = pd.to_numeric(events["funding"], errors="coerce").to_numpy(dtype="float64")
    out = []
    for ms, rate in zip(ts, rates):
        if not np.isfinite(rate):
            continue
        if start_ms is not None and ms < int(start_ms):
            continue
        if end_ms is not None and ms > int(end_ms):
            continue
        ns = int(ms) * 1_000_000
        out.append(
            FundingRateUpdate(
                instrument_id=instrument_id,
                rate=Decimal(str(float(rate))),
                ts_event=ns,
                ts_init=ns,
                next_funding_ns=None,
            )
        )
    return out
