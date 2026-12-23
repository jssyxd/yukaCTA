"""Bybit cost model and event-driven funding for the Nautilus adapter.

Pure Python + pandas/numpy only: no NautilusTrader import is required, so the
cost arithmetic can be unit-tested even when the Nautilus runtime is missing.

Cost conventions (``spec/wave3/selection_rule.md`` §5):

* baseline Bybit linear perpetual taker fee 5.5 bps + slippage 2.0 bps,
  charged one-way on traded notional at every fill;
* legacy 5.0 + 2.0 bps retained as a diagnostic label only;
* cost ladder 0.5x / 1x / 1.5x / 2x / 3x scales fee and slippage together;
  funding is exchange data, not an assumption, and stays unscaled;
* funding is charged from the **actual settlement timestamps** in
  ``bybit_<SYM>_funding.parquet``: never hardcoded 00/08/16.  Multiple
  settlements inside one bar are summed (e.g. SOL's 2h funding inside a 4h
  bar).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..data import resolve_aux_dir

__all__ = [
    "BYBIT_TAKER_BPS",
    "SLIPPAGE_BPS",
    "LEGACY_FEE_BPS",
    "LEGACY_SLIPPAGE_BPS",
    "COST_LADDER",
    "CostModel",
    "timeframe_ms",
    "load_funding_events",
    "bucket_funding_events",
    "funding_rate_series",
    "funding_count_series",
    "funding_cost_series",
    "trade_cost_ledger",
]

#: Bybit linear baseline: taker fee and one-way slippage in basis points.
BYBIT_TAKER_BPS = 5.5
SLIPPAGE_BPS = 2.0
#: Legacy Wave 1/2 diagnostic cost assumptions.
LEGACY_FEE_BPS = 5.0
LEGACY_SLIPPAGE_BPS = 2.0
#: Cost ladder multipliers required by the selection rule.
COST_LADDER = (0.5, 1.0, 1.5, 2.0, 3.0)

_BPS = 1e-4


@dataclass(frozen=True)
class CostModel:
    """One-way proportional transaction-cost model."""

    fee_bps: float = BYBIT_TAKER_BPS
    slippage_bps: float = SLIPPAGE_BPS
    label: str = "bybit_baseline"

    @property
    def fee_rate(self) -> float:
        return float(self.fee_bps) * _BPS

    @property
    def slippage_rate(self) -> float:
        return float(self.slippage_bps) * _BPS

    @property
    def combined_rate(self) -> float:
        return self.fee_rate + self.slippage_rate

    @property
    def one_way_bps(self) -> float:
        return float(self.fee_bps) + float(self.slippage_bps)

    @classmethod
    def legacy(cls) -> "CostModel":
        """Historical 5 + 2 bps diagnostic model (not the Wave 3 baseline)."""
        return cls(LEGACY_FEE_BPS, LEGACY_SLIPPAGE_BPS, label="legacy_5_2")

    def scaled(self, multiplier: float) -> "CostModel":
        """Scale fee and slippage together by ``multiplier``."""
        multiplier = float(multiplier)
        if not np.isfinite(multiplier) or multiplier <= 0:
            raise ValueError(f"cost multiplier must be positive, got {multiplier!r}")
        return CostModel(
            fee_bps=float(self.fee_bps) * multiplier,
            slippage_bps=float(self.slippage_bps) * multiplier,
            label=f"{self.label}_x{multiplier:g}",
        )

    def trade_cost(self, traded_notional):
        """Return ``(fee, slippage, total)`` on an absolute traded notional.

        ``traded_notional`` may be a scalar or array of *signed* notional
        changes; the absolute value is charged.  Units are whatever the input
        is in (quote currency or account-return fraction).
        """
        notional = np.abs(np.asarray(traded_notional, dtype="float64"))
        fee = notional * self.fee_rate
        slip = notional * self.slippage_rate
        if int(notional.ndim) == 0:
            return float(fee), float(slip), float(fee + slip)
        return fee, slip, fee + slip

    def split_combined(self, combined_cost: float):
        """Split a combined fee+slippage cost into ``(fee, slippage)``."""
        total = float(combined_cost)
        if self.one_way_bps <= 0:
            return 0.0, total
        fee = total * (float(self.fee_bps) / self.one_way_bps)
        return fee, total - fee


def timeframe_ms(timeframe: str) -> int:
    """Convert ``"1h"``/``"4h"`` to an integer millisecond interval."""
    try:
        td = pd.Timedelta(timeframe)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"unsupported timeframe: {timeframe!r}") from exc
    ms = int(td.value // 1_000_000)
    if ms <= 0:
        raise ValueError(f"unsupported timeframe: {timeframe!r}")
    return ms


# ---------------------------------------------------------------------------
# event-driven funding
# ---------------------------------------------------------------------------
def load_funding_events(symbol: str, aux_dir: str | Path | None = None) -> pd.DataFrame:
    """Load raw funding settlements sorted by event timestamp.

    Returns a DataFrame with ``funding_ms`` (int64 UTC epoch ms of the actual
    settlement) and ``funding`` (float64 rate).  No schedule is assumed; SOL's
    2h settlements sit alongside the 8h settlements for other symbols.
    """
    base = resolve_aux_dir(aux_dir)
    path = Path(base) / f"bybit_{symbol}_funding.parquet"
    if not path.exists():
        raise FileNotFoundError(f"funding side file not found: {path}")
    raw = pd.read_parquet(path)
    missing = {"funding_ms", "funding"}.difference(raw.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    if len(raw) == 0:
        raise ValueError(f"{path}: empty funding file")
    out = pd.DataFrame(
        {
            "funding_ms": pd.to_numeric(raw["funding_ms"], errors="raise").astype("int64"),
            "funding": pd.to_numeric(raw["funding"], errors="coerce").astype("float64"),
        }
    )
    out = out.dropna(subset=["funding"]).drop_duplicates(subset=["funding_ms"], keep="last")
    return out.sort_values("funding_ms").reset_index(drop=True)


def bucket_funding_events(events: pd.DataFrame, step_ms: int) -> pd.DataFrame:
    """Aggregate settlement events to the first bar-close boundary at/after each event.

    This mirrors the governed loader's contract: ``bucket = ceil(ts / step) * step``.
    No event is dropped; multiple events in one bucket are summed and counted.
    """
    if step_ms <= 0:
        raise ValueError("step_ms must be positive")
    if events is None or len(events) == 0:
        return pd.DataFrame(columns=["bucket_ms", "rate", "count"])
    ts = pd.to_numeric(events["funding_ms"], errors="raise").to_numpy(dtype="int64")
    rates = pd.to_numeric(events["funding"], errors="coerce").to_numpy(dtype="float64")
    bucket = ((ts + step_ms - 1) // step_ms) * step_ms
    frame = pd.DataFrame({"bucket_ms": bucket, "rate": rates}).dropna(subset=["rate"])
    if len(frame) == 0:
        return pd.DataFrame(columns=["bucket_ms", "rate", "count"])
    grouped = (
        frame.groupby("bucket_ms", sort=True)["rate"]
        .agg(rate="sum", count="count")
        .reset_index()
    )
    grouped["count"] = grouped["count"].astype("int64")
    return grouped


def _index_ms(index: pd.DatetimeIndex) -> np.ndarray:
    idx = pd.DatetimeIndex(index)
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    else:
        idx = idx.tz_convert("UTC")
    # ``asi8`` is nanoseconds since epoch.
    return (idx.asi8 // 1_000_000).astype("int64")


def _map_buckets_to_index(buckets: pd.DataFrame, index_ms: np.ndarray) -> tuple[pd.Series, pd.Series]:
    rate = np.zeros(len(index_ms), dtype="float64")
    count = np.zeros(len(index_ms), dtype="int64")
    if len(buckets) == 0 or len(index_ms) == 0:
        return (
            pd.Series(rate, dtype="float64"),
            pd.Series(count, dtype="int64"),
        )
    b = buckets["bucket_ms"].to_numpy(dtype="int64")
    r = buckets["rate"].to_numpy(dtype="float64")
    c = buckets["count"].to_numpy(dtype="int64")
    # First bar whose close is at/after the bucket boundary.  Events before the
    # first bar or after the last bar are outside this window and ignored.
    pos = np.searchsorted(index_ms, b, side="left")
    valid = (pos < len(index_ms)) & (b >= index_ms[0])
    for p, ri, ci in zip(pos[valid], r[valid], c[valid]):
        rate[p] += ri
        count[p] += ci
    return pd.Series(rate, dtype="float64"), pd.Series(count, dtype="int64")


def funding_rate_series(
    events: pd.DataFrame,
    index: pd.DatetimeIndex,
    timeframe_ms: int | None = None,
) -> pd.Series:
    """Per-bar summed funding rate, indexed like ``index`` (bar close).

    Events are bucketed to bar close boundaries using the raw settlement
    timestamps.  Multiple settlements in one bar are summed.
    """
    step = int(timeframe_ms) if timeframe_ms is not None else _infer_step_ms(index)
    buckets = bucket_funding_events(events, step)
    rates, _ = _map_buckets_to_index(buckets, _index_ms(index))
    out = pd.Series(rates.to_numpy(), index=index, name="funding_rate")
    return out


def funding_count_series(
    events: pd.DataFrame,
    index: pd.DatetimeIndex,
    timeframe_ms: int | None = None,
) -> pd.Series:
    step = int(timeframe_ms) if timeframe_ms is not None else _infer_step_ms(index)
    buckets = bucket_funding_events(events, step)
    _, counts = _map_buckets_to_index(buckets, _index_ms(index))
    return pd.Series(counts.to_numpy(), index=index, name="funding_count")


def _infer_step_ms(index: pd.DatetimeIndex) -> int:
    idx = pd.DatetimeIndex(index)
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    if len(idx) < 2:
        raise ValueError("cannot infer timeframe from fewer than 2 bars")
    diffs = np.diff(idx.asi8 // 1_000_000)
    step = int(np.median(diffs))
    if step <= 0:
        raise ValueError("non-increasing bar index")
    return step


def funding_cost_series(
    positions: pd.Series,
    events: pd.DataFrame,
    timeframe_ms: int | None = None,
) -> pd.Series:
    """Event-driven funding cost per bar in position/return units.

    ``positions`` is the signed position fraction indexed by bar-close time.
    Cost is ``position * summed_rate_for_bar`` using the same sign convention
    as ``yuka.backtest`` (positive rate costs a long position).
    """
    pos = pd.Series(positions).astype("float64")
    if not isinstance(pos.index, pd.DatetimeIndex):
        raise TypeError("positions must be indexed by bar-close timestamps")
    step = int(timeframe_ms) if timeframe_ms is not None else _infer_step_ms(pos.index)
    rates = funding_rate_series(events, pos.index, step)
    cost = pos.fillna(0.0) * rates.fillna(0.0)
    cost.name = "funding_cost"
    return cost


def trade_cost_ledger(turnover: pd.Series, model: CostModel | None = None) -> pd.DataFrame:
    """Per-bar fee and slippage from traded-notional turnover (return units)."""
    model = model or CostModel()
    turn = pd.to_numeric(pd.Series(turnover), errors="coerce").fillna(0.0).abs()
    fee, slip, total = model.trade_cost(turn.to_numpy(dtype="float64"))
    return pd.DataFrame(
        {
            "turnover": turn.to_numpy(dtype="float64"),
            "fee": np.asarray(fee, dtype="float64"),
            "slippage": np.asarray(slip, dtype="float64"),
            "total": np.asarray(total, dtype="float64"),
        },
        index=turn.index,
    )
