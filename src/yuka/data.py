"""Loader for the cached crypto 1-hour dataset produced by ``tools/fetch_crypto.py``.

Public API (other workers depend on this exactly)::

    load_bars(symbol, timeframe="1h", start=None, end=None, data_dir=None) -> pd.DataFrame
    available_symbols(data_dir=None) -> list[str]
    load_panel(symbols, timeframe="1h", start=None, end=None, data_dir=None) -> dict[str, pd.DataFrame]

Conventions
-----------
* The index is a tz-aware UTC ``DatetimeIndex`` holding the **bar CLOSE time**
  (bar open time + 1h).  It is sorted ascending and free of duplicates.
* One row per **closed** bar only; the still-forming bar is never written.
* Missing bars are **not** filled - the index is exactly what the source provided.
* ``oi`` (open interest, base units) and ``funding`` (rate) are ``float64`` and
  are ``NaN`` where the source has no coverage.  See ``data/MANIFEST.json`` for
  the per-symbol coverage windows.

Usage::

    import sys; sys.path.insert(0, "src")
    from yuka.data import load_bars, load_panel, available_symbols
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd

__all__ = [
    "DEFAULT_DATA_DIR",
    "DEFAULT_LAKE_DIR",
    "DEFAULT_AUX_DIR",
    "BAR_COLUMNS",
    "NUMERIC_COLUMNS",
    "resolve_data_dir",
    "resolve_lake_dir",
    "resolve_aux_dir",
    "load_bars",
    "load_governed_bars",
    "available_symbols",
    "load_panel",
    "load_manifest",
]

#: Shared, git-ignored dataset location (the captain's repo).
DEFAULT_DATA_DIR = "/home/da/桌面/iflow/yukaCTA/data"

#: Wave 3 canonical governed lake (Bybit linear perpetuals, 1h).
DEFAULT_LAKE_DIR = (
    "/home/da/桌面/iflow/database/03_governed_lake/v2_parquet_lake/"
    "crypto/bybit_perpetuals"
)

#: Bybit funding / OI side files used to enrich the governed lake bars.
DEFAULT_AUX_DIR = "/home/da/桌面/iflow/yukaCTA/data/_raw"

#: Column order of governed-lake frames.
GOVERNED_COLUMNS = ["open", "high", "low", "close", "volume", "quote_volume",
                    "oi", "funding", "funding_count", "symbol"]

#: Column order of every frame returned by :func:`load_bars`.
BAR_COLUMNS = ["open", "high", "low", "close", "volume", "oi", "funding", "symbol"]

#: Columns that are always float64 (NaN allowed).
NUMERIC_COLUMNS = ["open", "high", "low", "close", "volume", "oi", "funding"]

MANIFEST_NAME = "MANIFEST.json"

#: Directories inside the dataset root that hold data but are not instruments.
RESERVED_DIRS = {"crosscheck"}


def resolve_data_dir(data_dir: str | Path | None = None) -> Path:
    """Explicit argument > ``YUKA_DATA_DIR`` env var > :data:`DEFAULT_DATA_DIR`."""
    if data_dir:
        return Path(data_dir).expanduser()
    env = os.environ.get("YUKA_DATA_DIR")
    if env:
        return Path(env).expanduser()
    return Path(DEFAULT_DATA_DIR)


def _as_utc(ts) -> pd.Timestamp | None:
    """Normalise a user-supplied bound to a tz-aware UTC timestamp."""
    if ts is None:
        return None
    t = pd.Timestamp(ts)
    if t.tz is None:
        return t.tz_localize("UTC")
    return t.tz_convert("UTC")


def load_bars(symbol: str, timeframe: str = "1h", start=None, end=None,
              data_dir: str | None = None) -> pd.DataFrame:
    """Load one symbol's bars.

    Parameters
    ----------
    symbol:
        Instrument key as stored on disk, e.g. ``"BTCUSDT"``.
    timeframe:
        Bar size; ``"1h"`` is the only one currently cached.
    start, end:
        Optional inclusive bounds applied to the bar **close** time.
    data_dir:
        Dataset root; defaults to ``$YUKA_DATA_DIR`` then :data:`DEFAULT_DATA_DIR`.

    Returns
    -------
    pandas.DataFrame
        Indexed by tz-aware UTC bar close time with columns
        ``open, high, low, close, volume, oi, funding, symbol``.
    """
    path = resolve_data_dir(data_dir) / symbol / f"{timeframe}.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"no cached bars for {symbol}/{timeframe} at {path} "
            f"(run: python tools/fetch_crypto.py --symbols {symbol})")

    df = pd.read_parquet(path)

    idx = pd.DatetimeIndex(df.index)
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    else:
        idx = idx.tz_convert("UTC")
    df.index = idx
    df = df[~df.index.duplicated(keep="last")].sort_index()

    # The index holds the bar CLOSE time, so a bar whose close time is in the
    # future has not closed yet and must not be handed to a consumer.  This is
    # enforced here as well as in the fetcher, because the loader is the
    # boundary every other component reads through.
    now = pd.Timestamp.now(tz="UTC")
    df = df[df.index <= now]

    for col in NUMERIC_COLUMNS:
        if col not in df.columns:
            df[col] = float("nan")
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
    df["symbol"] = symbol if "symbol" not in df.columns else df["symbol"].astype(str)
    df = df[BAR_COLUMNS]

    lo = _as_utc(start)
    hi = _as_utc(end)
    if lo is not None:
        df = df[df.index >= lo]
    if hi is not None:
        df = df[df.index <= hi]
    return df


def available_symbols(data_dir: str | None = None) -> list[str]:
    """Symbols that have at least one cached timeframe on disk (sorted)."""
    root = resolve_data_dir(data_dir)
    if not root.is_dir():
        return []
    out: list[str] = []
    for child in sorted(root.iterdir()):
        if (not child.is_dir() or child.name.startswith(("_", "."))
                or child.name in RESERVED_DIRS):
            continue
        if any(child.glob("*.parquet")):
            out.append(child.name)
    return out


def load_panel(symbols: list[str], timeframe: str = "1h", start=None, end=None,
               data_dir: str | None = None) -> dict[str, pd.DataFrame]:
    """Load several symbols; symbols without cached data are skipped."""
    panel: dict[str, pd.DataFrame] = {}
    for sym in symbols:
        try:
            panel[sym] = load_bars(sym, timeframe=timeframe, start=start, end=end,
                                    data_dir=data_dir)
        except FileNotFoundError:
            continue
    return panel


def load_manifest(data_dir: str | None = None) -> dict | None:
    """Provenance manifest (``MANIFEST.json``) or ``None`` when absent."""
    path = resolve_data_dir(data_dir) / MANIFEST_NAME
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def resolve_lake_dir(lake_dir: str | Path | None = None) -> Path:
    """Explicit argument > ``YUKA_LAKE_DIR`` > :data:`DEFAULT_LAKE_DIR`."""
    if lake_dir:
        return Path(lake_dir).expanduser()
    env = os.environ.get("YUKA_LAKE_DIR")
    if env:
        return Path(env).expanduser()
    return Path(DEFAULT_LAKE_DIR)


def resolve_aux_dir(aux_dir: str | Path | None = None) -> Path:
    """Explicit argument > ``YUKA_AUX_DIR`` > :data:`DEFAULT_AUX_DIR`."""
    if aux_dir:
        return Path(aux_dir).expanduser()
    env = os.environ.get("YUKA_AUX_DIR")
    if env:
        return Path(env).expanduser()
    return Path(DEFAULT_AUX_DIR)


def load_governed_bars(
    symbol: str,
    timeframe: str = "1h",
    start=None,
    end=None,
    lake_dir: str | None = None,
    aux_dir: str | None = None,
) -> pd.DataFrame:
    """Load Bybit governed-lake bars, indexed by bar CLOSE time.

    The lake stores ``timestamp`` as int64 UTC milliseconds of the bar OPEN
    time and carries ``open, high, low, close, volume, quote_volume``.  This
    loader converts the index to the bar CLOSE boundary (open + timeframe)
    so every existing feature/signal function keeps its closed-bar contract.

    ``oi`` is attached from ``data/_raw/bybit_<SYM>_oi_1h.parquet`` by mapping
    its bar-open timestamp to the bar close boundary, using the last
    point-in-time snapshot within the bar (non-positive OI is rejected to NaN).
    ``funding`` is the sum of all settlement events whose event time falls in
    the bar (``funding_count`` records how many); this preserves multiple
    settlements in one 4h bar, e.g. SOL's 2h funding.  Both are NaN outside
    coverage.
    """
    base = resolve_lake_dir(lake_dir)
    path = base / symbol / timeframe / f"{symbol}_{timeframe}.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"no governed-lake bars for {symbol}/{timeframe} at {path}"
        )

    raw = pd.read_parquet(path)
    required = {"timestamp", "open", "high", "low", "close", "volume"}
    missing = required.difference(raw.columns)
    if missing:
        raise ValueError(f"{path}: missing governed-lake columns {sorted(missing)}")
    if len(raw) == 0:
        raise ValueError(f"{path}: empty governed-lake frame")

    try:
        step_ms = int(pd.Timedelta(timeframe).total_seconds() * 1000)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"unsupported timeframe: {timeframe}") from exc
    if step_ms <= 0:
        raise ValueError(f"unsupported timeframe: {timeframe}")
    open_ms = pd.to_numeric(raw["timestamp"], errors="raise").astype("int64")
    close_idx = pd.to_datetime(open_ms + step_ms, unit="ms", utc=True)
    df = raw.drop(columns=["timestamp"], errors="ignore").copy()
    df.index = pd.DatetimeIndex(close_idx, name="close_time")
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df.index = df.index.tz_convert("UTC")

    # Only completed bars are visible.
    now = pd.Timestamp.now(tz="UTC")
    df = df[df.index <= now]

    # Side files: point-in-time alignment on the close index.
    aux = resolve_aux_dir(aux_dir)
    oi_path = aux / f"bybit_{symbol}_oi_1h.parquet"
    if oi_path.exists():
        oi = pd.read_parquet(oi_path)
        # OI side file is 1h bars indexed by open time; move to their close.
        oi_ms = pd.to_numeric(oi["ts_ms"], errors="coerce").astype("int64")
        oi_idx = pd.DatetimeIndex(pd.to_datetime(oi_ms + 3600_000, unit="ms", utc=True))
        oi_s = pd.Series(pd.to_numeric(oi["oi"], errors="coerce").to_numpy(),
                         index=oi_idx).sort_index()
        oi_s = oi_s[~oi_s.index.duplicated(keep="last")]
        oi_s = oi_s.where(oi_s > 0)
        # Last known snapshot within the bar, never beyond it.
        df["oi"] = oi_s.reindex(
            df.index, method="ffill",
            tolerance=pd.Timedelta(milliseconds=max(1, step_ms - 1)),
        )
    else:
        df["oi"] = float("nan")

    fund_path = aux / f"bybit_{symbol}_funding.parquet"
    if fund_path.exists():
        fund = pd.read_parquet(fund_path)
        fund = fund.drop_duplicates(subset=["funding_ms"], keep="last")
        fund_ms = pd.to_numeric(fund["funding_ms"], errors="coerce").astype("int64")
        # Settlement events fall inside the bar that closes at the next step
        # boundary (for example a 02:00 event belongs to the 04:00 4h bar).
        bucket_ms = ((fund_ms + step_ms - 1) // step_ms) * step_ms
        f_idx = pd.DatetimeIndex(pd.to_datetime(bucket_ms, unit="ms", utc=True))
        f_s = pd.Series(pd.to_numeric(fund["funding"], errors="coerce").to_numpy(),
                        index=f_idx).sort_index()
        # A 4h bar may contain multiple settlement events (SOL 2h funding).
        # Sum them and expose the count; do not silently drop events.
        f_sum = f_s.groupby(level=0).sum(min_count=1)
        f_count = f_s.groupby(level=0).count()
        df["funding"] = f_sum.reindex(df.index)
        df["funding_count"] = f_count.reindex(df.index).fillna(0).astype("int64")
    else:
        df["funding"] = float("nan")
        df["funding_count"] = pd.Series(0, index=df.index, dtype="int64")

    for col in ("open", "high", "low", "close", "volume", "quote_volume", "oi", "funding"):
        if col not in df.columns:
            df[col] = float("nan")
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
    df["funding_count"] = pd.to_numeric(
        df.get("funding_count", 0), errors="coerce").fillna(0).astype("int64")
    df["symbol"] = symbol
    df = df[GOVERNED_COLUMNS]

    lo = _as_utc(start)
    hi = _as_utc(end)
    if lo is not None:
        df = df[df.index >= lo]
    if hi is not None:
        df = df[df.index <= hi]
    return df
