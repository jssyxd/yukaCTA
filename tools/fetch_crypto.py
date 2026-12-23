#!/usr/bin/env python3
"""Crypto market-data downloader / verifier for the yukaCTA 60-minute-bar model.

Per-instrument 1h data for USDT-M perpetuals:

  OHLCV (primary) : Binance USDT-M futures   /fapi/v1/klines
  OHLCV (check #1) : Binance spot              /api/v3/klines
  OHLCV (check #2) : Bybit linear perps       /v5/market/kline
  funding          : Binance fapi              /fapi/v1/fundingRate   (8h settlement)
  open interest    : cryptohftdata.com hourly parquet (Binance-futures OI, 5m snapshots,
                     history from 2025-06-28)  +  Binance /futures/data/openInterestHist
                     (5m, exchange keeps only the last ~30 days)
  OI (check)       : Bybit linear              /v5/market/open-interest (1h, from 2021)

Storage (documented in docs/03_data.md):

  data/<SYMBOL>/1h.parquet                final dataset consumed by src/yuka/data.py
  data/crosscheck/<src>_<SYMBOL>_1h.parquet  independent comparison series
  data/_raw/...                           resumable download cache (never re-fetched)
  data/MANIFEST.json                      provenance + coverage + integrity summary

Usage:
  python tools/fetch_crypto.py --stage primary     # OHLCV + funding + Binance OI
  python tools/fetch_crypto.py --stage cross       # spot + bybit comparison series
  python tools/fetch_crypto.py --stage chd         # cryptohftdata OI backfill (+ re-assemble)
  python tools/fetch_crypto.py --stage all         # everything (default)
  python tools/fetch_crypto.py --verify            # integrity checks only
  python tools/fetch_crypto.py --refresh           # ignore the raw cache, re-download
  python tools/fetch_crypto.py --symbols BTCUSDT,ETHUSDT
  python tools/fetch_crypto.py --skip chd,bybit     # skip sources

Idempotent & resumable: cached raw pieces are never re-downloaded (except with --refresh);
cryptohftdata OI is cached as one parquet per UTC day.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests

# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #

DEFAULT_DATA_DIR = "/home/da/桌面/iflow/yukaCTA/data"
CREDENTIALS_FILE = "/home/da/桌面/iflow/yukaCTA/可能用到的资源和可能用到的工作流.md"

SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT", "DOGEUSDT", "ADAUSDT"]
TIMEFRAME = "1h"
HOUR_MS = 3_600_000
MINUTE_MS = 60_000

BINANCE_FAPI = "https://fapi.binance.com"
BINANCE_SPOT = "https://api.binance.com"
BINANCE_OI = "https://fapi.binance.com/futures/data/openInterestHist"
BYBIT = "https://api.bybit.com"
CHD_API = "https://api.cryptohftdata.com"
# First UTC day with cryptohftdata binance_futures open_interest files (probed 2026-12-12).
CHD_OI_START_DEFAULT = "2025-06-28"

MANIFEST_NAME = "MANIFEST.json"

_thread_local = threading.local()
_print_lock = threading.Lock()


def log(msg: str) -> None:
    with _print_lock:
        print(msg, flush=True)


# --------------------------------------------------------------------------- #
# Credentials (env first, then the resources file — keys are never committed)
# --------------------------------------------------------------------------- #


def _read_credentials_file() -> str:
    try:
        return Path(CREDENTIALS_FILE).read_text(encoding="utf-8")
    except OSError:
        return ""


def get_chd_api_key() -> str | None:
    key = os.environ.get("YUKA_CHD_API_KEY")
    if key:
        return key.strip()
    m = re.search(r"cryptohftdata API key:\s*([0-9a-f]{32,})", _read_credentials_file())
    return m.group(1).strip() if m else None


# --------------------------------------------------------------------------- #
# HTTP with retry / backoff (honours Retry-After on 429/418)
# --------------------------------------------------------------------------- #


def _session() -> requests.Session:
    s = getattr(_thread_local, "s", None)
    if s is None:
        s = requests.Session()
        s.headers.update({"User-Agent": "yukaCTA-data/1.0"})
        _thread_local.s = s
    return s


def http_get(url: str, *, params=None, headers=None, timeout=30, retries=6,
             allow_status: tuple = ()):
    """GET with exponential backoff.

    `allow_status` lists HTTP codes that should be returned to the caller
    instead of raising (used for "this hour file does not exist" -> 404).
    """
    delay = 1.0
    last_exc: Exception | None = None
    for _attempt in range(retries):
        try:
            r = _session().get(url, params=params, headers=headers, timeout=timeout)
            if r.status_code in (429, 418):
                ra = r.headers.get("Retry-After")
                wait = float(ra) if ra and ra.isdigit() else delay
                log(f"    rate-limited ({r.status_code}), sleeping {wait:.0f}s")
                time.sleep(wait)
                delay = min(delay * 2, 60)
                continue
            if r.status_code in allow_status:
                return r
            if r.status_code >= 500:
                time.sleep(delay)
                delay = min(delay * 2, 60)
                last_exc = RuntimeError(f"{r.status_code} from {url}")
                continue
            r.raise_for_status()
            return r
        except requests.RequestException as e:
            last_exc = e
            time.sleep(delay)
            delay = min(delay * 2, 60)
    raise RuntimeError(f"GET {url} failed after {retries} attempts: {last_exc}")


def http_get_json(url: str, **kw):
    return http_get(url, **kw).json()


def http_get_json_safe(url: str, **kw):
    """Like :func:`http_get_json` but returns None instead of raising."""
    try:
        return http_get_json(url, **kw)
    except Exception as e:  # noqa: BLE001 - a flaky host must not kill the pipeline
        log(f"    WARN request failed, skipping: {e}")
        return None


# --------------------------------------------------------------------------- #
# Raw cache helpers
# --------------------------------------------------------------------------- #


def raw_dir(data_dir: Path) -> Path:
    d = data_dir / "_raw"
    d.mkdir(parents=True, exist_ok=True)
    return d


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _ts_index(ts_ms) -> pd.DatetimeIndex:
    idx = pd.to_datetime(pd.Series(ts_ms).astype("int64"), unit="ms", utc=True)
    return pd.DatetimeIndex(idx, name="ts")


# --------------------------------------------------------------------------- #
# Binance OHLCV (fapi + spot)
# --------------------------------------------------------------------------- #


def _klines_to_df(rows: list) -> pd.DataFrame:
    cols = ["open_ms", "open", "high", "low", "close", "volume",
            "close_ms", "quote_volume", "trades", "taker_base", "taker_quote", "ignore"]
    if not rows:
        return pd.DataFrame(columns=cols)
    df = pd.DataFrame(rows, columns=cols)
    for c in ("open", "high", "low", "close", "volume", "quote_volume"):
        df[c] = df[c].astype("float64")
    df["open_ms"] = df["open_ms"].astype("int64")
    df["close_ms"] = df["close_ms"].astype("int64")
    return df


def _binance_klines(base: str, symbol: str, start_ms: int, end_ms: int | None) -> pd.DataFrame:
    path = f"{base}/fapi/v1/klines" if base == BINANCE_FAPI else f"{base}/api/v3/klines"
    limit = 1500 if base == BINANCE_FAPI else 1000  # spot caps the page size at 1000
    rows: list = []
    cur = start_ms
    while True:
        params = {"symbol": symbol, "interval": TIMEFRAME, "startTime": cur, "limit": 1500}
        params["limit"] = limit
        if end_ms is not None:
            params["endTime"] = end_ms
        batch = http_get_json(path, params=params)
        if not batch:
            break
        rows.extend(batch)
        nxt = batch[-1][0] + HOUR_MS
        if nxt <= cur:
            break
        cur = nxt
        if len(batch) < limit:
            break
        time.sleep(0.05)
    return _klines_to_df(rows)


def load_or_fetch_klines(data_dir: Path, symbol: str, base: str, refresh: bool) -> pd.DataFrame:
    """Binance 1h klines, cached in _raw with incremental tail extension."""
    tag = "binance_fapi" if base == BINANCE_FAPI else "binance_spot"
    path = raw_dir(data_dir) / f"{tag}_{symbol}_{TIMEFRAME}.parquet"
    now_ms = int(time.time() * 1000)
    df = pd.read_parquet(path) if (path.exists() and not refresh) else pd.DataFrame()
    if len(df):
        last_open = int(df["open_ms"].max())
        if last_open + 2 * HOUR_MS >= now_ms:
            return df
        log(f"    {tag} {symbol}: extending cache from "
            f"{pd.to_datetime(last_open, unit='ms', utc=True)}")
        fresh = _binance_klines(base, symbol, last_open + HOUR_MS, now_ms)
        df = (pd.concat([df, fresh], ignore_index=True)
                .drop_duplicates("open_ms").sort_values("open_ms"))
        df.to_parquet(path, index=False)
        return df
    log(f"    {tag} {symbol}: downloading full history ...")
    df = _binance_klines(base, symbol, 0, None)
    df.to_parquet(path, index=False)
    return df


# --------------------------------------------------------------------------- #
# Binance funding rate
# --------------------------------------------------------------------------- #


def _funding_range(symbol: str, start_ms: int, end_ms: int) -> dict:
    """Binance limits the startTime..endTime window to ~30 days -> walk backwards."""
    WIN = 29 * 24 * HOUR_MS
    out: dict[int, dict] = {}
    end = end_ms
    wins = 0
    while end >= start_ms:
        s = max(start_ms, end - WIN)
        batch = http_get_json_safe(f"{BINANCE_FAPI}/fapi/v1/fundingRate",
                                   params={"symbol": symbol, "startTime": s,
                                           "endTime": end, "limit": 1000})
        if batch is None:
            time.sleep(2.0)
            end = s - 1
            continue
        if not batch:
            break
        wins += 1
        if wins % 25 == 0:
            log(f"      funding windows: {wins} "
                f"(back to {pd.to_datetime(end, unit='ms', utc=True)})")
        for r in batch:
            out[int(r["fundingTime"])] = r
        oldest = min(int(r["fundingTime"]) for r in batch)
        end = oldest - 1  # strictly decreasing -> guaranteed progress
        time.sleep(0.05)
    return out


def load_or_fetch_funding(data_dir: Path, symbol: str, refresh: bool) -> pd.DataFrame:
    path = raw_dir(data_dir) / f"binance_fapi_{symbol}_funding.parquet"
    now_ms = int(time.time() * 1000)
    EARLIEST = 1546300800000  # 2019-01-01
    if path.exists() and not refresh:
        df = pd.read_parquet(path)
        if len(df) and int(df["funding_ms"].max()) + 8 * HOUR_MS >= now_ms:
            return df
    else:
        df = pd.DataFrame(columns=["funding_ms", "funding", "markPrice"])
    log(f"    funding {symbol}: downloading history in 29-day windows ...")
    seen: dict[int, dict] = {}
    if len(df):
        cmin, cmax = int(df["funding_ms"].min()), int(df["funding_ms"].max())
        seen.update(_funding_range(symbol, cmax + 1, now_ms))     # extend the tail
        seen.update(_funding_range(symbol, EARLIEST, cmin - 1))    # backfill the head
    else:
        seen.update(_funding_range(symbol, EARLIEST, now_ms))
    rows = list(seen.values())
    fresh = pd.DataFrame(rows) if rows else pd.DataFrame(columns=["fundingTime", "fundingRate", "markPrice"])
    if len(fresh):
        fresh = fresh.rename(columns={"fundingTime": "funding_ms", "fundingRate": "funding"})
        fresh["funding_ms"] = fresh["funding_ms"].astype("int64")
        fresh["funding"] = fresh["funding"].astype("float64")
        fresh = fresh[["funding_ms", "funding", "markPrice"]]
    out = pd.concat([df, fresh], ignore_index=True).drop_duplicates("funding_ms").sort_values("funding_ms")
    if len(out):
        out.to_parquet(path, index=False)
    return out


# --------------------------------------------------------------------------- #
# Binance open interest (5m, last ~30 days only)
# --------------------------------------------------------------------------- #


def load_or_fetch_binance_oi(data_dir: Path, symbol: str, refresh: bool) -> pd.DataFrame:
    path = raw_dir(data_dir) / f"binance_fapi_{symbol}_oi_5m.parquet"
    now_ms = int(time.time() * 1000)
    if path.exists() and not refresh:
        df = pd.read_parquet(path)
        if len(df) and int(df["ts_ms"].max()) + 30 * MINUTE_MS >= now_ms:
            return df
    rows: list = []
    end = now_ms
    while True:
        batch = http_get_json(BINANCE_OI,
                               params={"symbol": symbol, "period": "5m", "endTime": end, "limit": 500})
        if not batch:
            break
        rows.extend(batch)
        first_ts = batch[0]["timestamp"]
        if len(batch) < 500 or first_ts >= end:
            break
        end = first_ts - 1
        time.sleep(0.05)
    if not rows:
        return pd.DataFrame(columns=["ts_ms", "oi", "oi_value"])
    df = pd.DataFrame(rows)
    out = pd.DataFrame({
        "ts_ms": df["timestamp"].astype("int64"),
        "oi": df["sumOpenInterest"].astype("float64"),
        "oi_value": df["sumOpenInterestValue"].astype("float64"),
    }).drop_duplicates("ts_ms").sort_values("ts_ms")
    out.to_parquet(path, index=False)
    return out


# --------------------------------------------------------------------------- #
# cryptohftdata open interest (5m, Binance-futures, from 2025-06-28)
# --------------------------------------------------------------------------- #


def _chd_download_hour(sym: str, date_s: str, hour_s: str, api_key: str) -> pd.DataFrame | None:
    import zstandard  # optional dependency, only needed for this source

    url = (f"{CHD_API}/v1/download?file=binance_futures/{date_s}/{hour_s}/"
           f"{sym}_open_interest.parquet")
    r = http_get(url, headers={"X-API-Key": api_key}, timeout=30, allow_status=(404,))
    if r.status_code == 404:
        return None
    body = r.content
    # The archive mixes two encodings: older objects are zstd-compressed
    # (".parquet.zst" in the redirect URL), newer ones are plain parquet.
    if body[:4] == b"PAR1":
        df = pd.read_parquet(io.BytesIO(body))
    else:
        raw = zstandard.ZstdDecompressor().stream_reader(io.BytesIO(body)).read()
        df = pd.read_parquet(io.BytesIO(raw))
    out = pd.DataFrame({
        "ts_ms": df["timestamp"].astype("int64"),
        "oi": df["sum_open_interest"].astype("float64"),
        "oi_value": df["sum_open_interest_value"].astype("float64"),
    })
    return out


def load_or_fetch_chd_oi(data_dir: Path, symbol: str, start_date: str, refresh: bool,
                         workers: int = 64, download: bool = True) -> pd.DataFrame:
    """5m Binance-futures OI snapshots from cryptohftdata; day-chunks cached under _raw/chd_oi."""
    cache = raw_dir(data_dir) / "chd_oi" / symbol
    cache.mkdir(parents=True, exist_ok=True)
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    start = datetime.strptime(start_date, "%Y-%m-%d")
    end = datetime.now(timezone.utc).replace(tzinfo=None)
    days: list[str] = []
    d = start
    while d <= end:
        days.append(d.strftime("%Y-%m-%d"))
        d = d + timedelta(days=1)

    api_key = get_chd_api_key()
    if not api_key:
        log("    cryptohftdata: no API key found - skipping (set YUKA_CHD_API_KEY)")
        return pd.DataFrame(columns=["ts_ms", "oi", "oi_value"])

    frames: list[pd.DataFrame] = []
    todo: list[tuple[str, str, str]] = []
    for day in days:
        cpath = cache / f"{day}.parquet"
        if cpath.exists() and not refresh and day != today:
            frames.append(pd.read_parquet(cpath))
        elif download:
            for h in range(24):
                todo.append((symbol, day, f"{h:02d}"))
        # cache-only mode: never download, never invent data

    if todo:
        log(f"    cryptohftdata OI {symbol}: {len(todo)} hourly files "
            f"({workers} workers) ...")
        per_day: dict[str, list[pd.DataFrame]] = {}
        done = 0
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_chd_download_hour, *t, api_key): t for t in todo}
            for fut in as_completed(futs):
                sym, day, hour = futs[fut]
                try:
                    df = fut.result()
                except Exception as e:  # noqa: BLE001 - record and continue
                    log(f"    WARN {sym} {day} {hour}: {e}")
                    df = None
                if df is not None and len(df):
                    per_day.setdefault(day, []).append(df)
                done += 1
                if done % 2000 == 0:
                    rate = done / max(time.time() - t0, 0.01)
                    eta = (len(todo) - done) / max(rate, 0.01) / 60
                    log(f"      ... {done}/{len(todo)} files ({rate:.1f}/s, ETA {eta:.0f} min)")
        for day, dfs in per_day.items():
            day_df = (pd.concat(dfs, ignore_index=True)
                        .drop_duplicates("ts_ms").sort_values("ts_ms"))
            frames.append(day_df)
            if day != today:  # never cache the still-forming day
                day_df.to_parquet(cache / f"{day}.parquet", index=False)

    if not frames:
        return pd.DataFrame(columns=["ts_ms", "oi", "oi_value"])
    out = (pd.concat(frames, ignore_index=True)
             .drop_duplicates("ts_ms").sort_values("ts_ms"))
    return out.reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Bybit linear perps (independent venue): klines + OI + funding
# --------------------------------------------------------------------------- #


def load_or_fetch_bybit_klines(data_dir: Path, symbol: str, refresh: bool) -> pd.DataFrame:
    path = raw_dir(data_dir) / f"bybit_{symbol}_{TIMEFRAME}.parquet"
    now_ms = int(time.time() * 1000)
    df = pd.read_parquet(path) if (path.exists() and not refresh) else pd.DataFrame()
    if len(df):
        if int(df["open_ms"].max()) + 2 * HOUR_MS >= now_ms:
            return df
        start = int(df["open_ms"].max()) + HOUR_MS
    else:
        df = pd.DataFrame(columns=["open_ms", "open", "high", "low", "close", "volume"])
        start = 0
    log(f"    bybit {symbol}: downloading 1h klines from "
        f"{pd.to_datetime(start, unit='ms', utc=True) if start else 'epoch'} ...")
    rows: list = []
    # Bybit returns the NEWEST `limit` bars inside [start,end] -> walk backwards.
    end = now_ms
    empty = 0
    while end > start:
        win_start = max(start, end - 1000 * HOUR_MS + 1)
        js = http_get_json_safe(f"{BYBIT}/v5/market/kline", params={
            "category": "linear", "symbol": symbol, "interval": 60,
            "start": win_start, "end": end, "limit": 1000}, timeout=45)
        if js is None:
            time.sleep(2.0)
            end = win_start - 1
            continue
        lst = js.get("result", {}).get("list", [])
        if not lst:
            empty += 1
            if empty >= 3:
                log(f"    bybit {symbol}: no data after "
                    f"{pd.to_datetime(win_start, unit='ms', utc=True)} (venue listing date)")
                break
            end = win_start - 1
            time.sleep(0.05)
            continue
        empty = 0
        for r in lst:
            rows.append([int(r[0]), float(r[1]), float(r[2]), float(r[3]), float(r[4]),
                         float(r[5]), int(r[0]) + HOUR_MS - 1, 0.0, 0, 0.0, 0.0, 0])
        oldest = min(int(r[0]) for r in lst)
        end = oldest - 1
        time.sleep(0.05)
    fresh = _klines_to_df(rows)
    out = (pd.concat([df, fresh], ignore_index=True)
             .drop_duplicates("open_ms").sort_values("open_ms"))
    out = out[out["open_ms"] < now_ms]
    out.to_parquet(path, index=False)
    return out


def load_or_fetch_bybit_oi(data_dir: Path, symbol: str, refresh: bool) -> pd.DataFrame:
    """Bybit open interest, 1h, history from 2021 (different venue than Binance)."""
    path = raw_dir(data_dir) / f"bybit_{symbol}_oi_1h.parquet"
    now_ms = int(time.time() * 1000)
    if path.exists() and not refresh:
        df = pd.read_parquet(path)
        if len(df) and int(df["ts_ms"].max()) + 2 * HOUR_MS >= now_ms:
            return df
    rows: list = []
    end = now_ms
    # walk backwards in 200-hour windows (endpoint limit = 200 rows)
    wins = 0
    while True:
        start = end - 200 * HOUR_MS
        js = http_get_json_safe(f"{BYBIT}/v5/market/open-interest", params={
            "category": "linear", "symbol": symbol, "intervalTime": "1h",
            "startTime": start, "endTime": end, "limit": 200}, timeout=45)
        if js is None:
            time.sleep(2.0)
            end = start - 1
            continue
        lst = js.get("result", {}).get("list", [])
        if not lst:
            break
        wins += 1
        if wins % 50 == 0:
            log(f"    bybit OI {symbol}: {wins * 200} hours back "
                f"({pd.to_datetime(start, unit='ms', utc=True)})")
        for r in lst:
            rows.append([int(r["timestamp"]), float(r["openInterest"])])
        new_end = min(int(r["timestamp"]) for r in lst) - 1
        if new_end >= end - 1:
            break
        end = new_end
        if end < 1577836800000:  # 2020-01-01
            break
        time.sleep(0.05)
    if not rows:
        return pd.DataFrame(columns=["ts_ms", "oi"])
    out = pd.DataFrame(rows, columns=["ts_ms", "oi"]).drop_duplicates("ts_ms").sort_values("ts_ms")
    out.to_parquet(path, index=False)
    return out


def load_or_fetch_bybit_funding(data_dir: Path, symbol: str, refresh: bool) -> pd.DataFrame:
    path = raw_dir(data_dir) / f"bybit_{symbol}_funding.parquet"
    now_ms = int(time.time() * 1000)
    if path.exists() and not refresh:
        df = pd.read_parquet(path)
        if len(df) and int(df["funding_ms"].max()) + 8 * HOUR_MS >= now_ms:
            return df
    rows: list = []
    end = now_ms
    while True:
        start = end - 200 * 8 * HOUR_MS
        js = http_get_json_safe(f"{BYBIT}/v5/market/funding/history", params={
            "category": "linear", "symbol": symbol,
            "startTime": start, "endTime": end, "limit": 200}, timeout=45)
        if js is None:
            time.sleep(2.0)
            end = start - 1
            continue
        lst = js.get("result", {}).get("list", [])
        if not lst:
            break
        for r in lst:
            rows.append([int(r["fundingRateTimestamp"]), float(r["fundingRate"])])
        new_end = min(int(r["fundingRateTimestamp"]) for r in lst) - 1
        if new_end >= end - 1:
            break
        end = new_end
        if end < 1577836800000:
            break
        time.sleep(0.05)
    if not rows:
        return pd.DataFrame(columns=["funding_ms", "funding"])
    out = (pd.DataFrame(rows, columns=["funding_ms", "funding"])
             .drop_duplicates("funding_ms").sort_values("funding_ms"))
    out.to_parquet(path, index=False)
    return out


# --------------------------------------------------------------------------- #
# Assembly
# --------------------------------------------------------------------------- #


def oi_to_bar(oi_df: pd.DataFrame) -> pd.Series:
    """Map 5m OI samples to 1h bars: last sample of the (C-1h, C] window."""
    if oi_df is None or not len(oi_df):
        return pd.Series(dtype="float64")
    bucket = ((oi_df["ts_ms"].astype("int64") + HOUR_MS - 1) // HOUR_MS) * HOUR_MS
    tmp = pd.DataFrame({"ts_ms": bucket, "oi": oi_df["oi"].to_numpy()})
    tmp = tmp.groupby("ts_ms")["oi"].last()
    tmp.index = _ts_index(pd.Series(tmp.index))
    return tmp


def oi_to_bar_1h(oi_df: pd.DataFrame) -> pd.Series:
    """Map already-hourly OI samples to bar close times (timestamp is the bar open)."""
    if oi_df is None or not len(oi_df):
        return pd.Series(dtype="float64")
    tmp = pd.DataFrame({"ts_ms": oi_df["ts_ms"].astype("int64") + HOUR_MS,
                        "oi": oi_df["oi"].to_numpy()})
    tmp = tmp.groupby("ts_ms")["oi"].last()
    tmp.index = _ts_index(pd.Series(tmp.index))
    return tmp


def funding_to_bar(fund_df: pd.DataFrame) -> pd.Series:
    if fund_df is None or not len(fund_df):
        return pd.Series(dtype="float64")
    bucket = (fund_df["funding_ms"].astype("int64") // HOUR_MS) * HOUR_MS
    tmp = pd.DataFrame({"ts_ms": bucket, "funding": fund_df["funding"].to_numpy()})
    tmp = tmp.groupby("ts_ms")["funding"].last()
    tmp.index = _ts_index(pd.Series(tmp.index))
    return tmp


def _bars_from_klines(df: pd.DataFrame, now_ms: int) -> pd.DataFrame:
    idx = _ts_index(df["open_ms"] + HOUR_MS)  # bar CLOSE boundary
    bars = pd.DataFrame(
        {"open": df["open"].to_numpy(), "high": df["high"].to_numpy(),
         "low": df["low"].to_numpy(), "close": df["close"].to_numpy(),
         "volume": df["volume"].to_numpy()},
        index=idx,
    )
    bars = bars[~bars.index.duplicated(keep="last")].sort_index()
    # Closed bars only.  ``as_unit("ms")`` is used instead of ``asi8 // 1e6``
    # because pandas 3 defaults to microsecond resolution: the raw ``asi8``
    # scaling differs between pandas 2 (ns) and 3 (us), which silently turned
    # this filter into a no-op and let the still-forming bar into the data.
    return bars[bars.index.as_unit("ms").asi8 <= now_ms]


def assemble_symbol(data_dir: Path, symbol: str, *, refresh: bool, skip_chd: bool,
                    chd_start: str, workers: int, with_cross: bool) -> dict:
    now_ms = int(time.time() * 1000)
    log(f"  {symbol}:")
    fapi = load_or_fetch_klines(data_dir, symbol, BINANCE_FAPI, refresh)
    bars = _bars_from_klines(fapi, now_ms)

    funding = load_or_fetch_funding(data_dir, symbol, refresh)
    bars["funding"] = funding_to_bar(funding).reindex(bars.index)

    # --- open interest ------------------------------------------------------
    oi_parts: list[pd.Series] = []
    chd_rows = 0
    # download=False reuses whatever the cryptohftdata cache already holds, so a
    # non-CHD stage never silently drops the long OI history.
    chd = load_or_fetch_chd_oi(data_dir, symbol, chd_start, refresh, workers,
                               download=not skip_chd)
    if len(chd):
        chd_rows = len(chd)
        oi_parts.append(oi_to_bar(chd))
    bin_oi = load_or_fetch_binance_oi(data_dir, symbol, refresh)
    if len(bin_oi):
        oi_parts.append(oi_to_bar(bin_oi))
    if oi_parts:
        oi = pd.concat(oi_parts)
        oi = oi[~oi.index.duplicated(keep="first")].sort_index()  # chd first (longer history)
    else:
        oi = pd.Series(dtype="float64")
    bars["oi"] = oi.reindex(bars.index)

    bars["symbol"] = symbol
    bars = bars[["open", "high", "low", "close", "volume", "oi", "funding", "symbol"]]
    out_path = data_dir / symbol / f"{TIMEFRAME}.parquet"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bars.to_parquet(out_path)

    # --- cross-check series -------------------------------------------------
    cross_files: dict[str, str] = {}
    if with_cross:
        cdir = data_dir / "crosscheck"
        cdir.mkdir(parents=True, exist_ok=True)

        spot = load_or_fetch_klines(data_dir, symbol, BINANCE_SPOT, refresh)
        spot_df = _bars_from_klines(spot, now_ms)
        sp = cdir / f"binance_spot_{symbol}_{TIMEFRAME}.parquet"
        spot_df.to_parquet(sp)
        cross_files["binance_spot"] = sp.name

        byb = load_or_fetch_bybit_klines(data_dir, symbol, refresh)
        byb_df = _bars_from_klines(byb, now_ms)
        bp = cdir / f"bybit_{symbol}_{TIMEFRAME}.parquet"
        byb_df.to_parquet(bp)
        cross_files["bybit"] = bp.name

        boi = load_or_fetch_bybit_oi(data_dir, symbol, refresh)
        if len(boi):
            bop = cdir / f"bybit_{symbol}_oi_1h.parquet"
            boi.set_index(_ts_index(boi["ts_ms"]))[["oi"]].to_parquet(bop)
            cross_files["bybit_oi"] = bop.name

        bfund = load_or_fetch_bybit_funding(data_dir, symbol, refresh)
        if len(bfund):
            bfp = cdir / f"bybit_{symbol}_funding.parquet"
            bfund.set_index(_ts_index(bfund["funding_ms"]))[["funding"]].to_parquet(bfp)
            cross_files["bybit_funding"] = bfp.name

    oi_cov = bars["oi"].dropna()
    fund_cov = bars["funding"].dropna()
    return {
        "symbol": symbol,
        "timeframe": TIMEFRAME,
        "file": f"{symbol}/{TIMEFRAME}.parquet",
        "rows": int(len(bars)),
        "start": bars.index[0].strftime("%Y-%m-%dT%H:%M:%SZ") if len(bars) else None,
        "end": bars.index[-1].strftime("%Y-%m-%dT%H:%M:%SZ") if len(bars) else None,
        "has_oi": bool(len(oi_cov)),
        "has_funding": bool(len(fund_cov)),
        "oi_rows": int(len(oi_cov)),
        "oi_start": oi_cov.index[0].strftime("%Y-%m-%dT%H:%M:%SZ") if len(oi_cov) else None,
        "oi_end": oi_cov.index[-1].strftime("%Y-%m-%dT%H:%M:%SZ") if len(oi_cov) else None,
        "oi_source": ("cryptohftdata+binance" if (not skip_chd and chd_rows) else "binance"),
        "oi_raw_5m_samples": int(chd_rows + len(bin_oi)),
        "funding_rows": int(len(fund_cov)),
        "funding_start": fund_cov.index[0].strftime("%Y-%m-%dT%H:%M:%SZ") if len(fund_cov) else None,
        "funding_end": fund_cov.index[-1].strftime("%Y-%m-%dT%H:%M:%SZ") if len(fund_cov) else None,
        "crosscheck_files": cross_files,
    }


# --------------------------------------------------------------------------- #
# Gap / integrity helpers (shared by manifest + verify)
# --------------------------------------------------------------------------- #


def gap_stats(index: pd.DatetimeIndex) -> dict:
    if len(index) < 2:
        return {"missing_bars": 0, "longest_gap_hours": 0}
    full = pd.date_range(index[0], index[-1], freq="h", tz="UTC")
    missing = len(full) - len(index)
    hours = pd.Series(index.as_unit("ns").asi8 // 3_600_000_000_000)
    gaps = hours.diff().dropna()
    longest = int(gaps.max() - 1) if len(gaps) else 0
    return {"missing_bars": int(missing), "longest_gap_hours": max(longest, 0)}


# --------------------------------------------------------------------------- #
# Manifest
# --------------------------------------------------------------------------- #


def _sources_block(now: str, chd_start: str) -> list[dict]:
    return [
        {"source": "binance-fapi",
         "endpoint": f"{BINANCE_FAPI}/fapi/v1/klines?symbol=<SYM>&interval=1h",
         "retrieved_at": now,
         "note": "USDT-M perpetual 1h klines; PRIMARY OHLCV series"},
        {"source": "binance-fapi",
         "endpoint": f"{BINANCE_FAPI}/fapi/v1/fundingRate?symbol=<SYM>",
         "retrieved_at": now,
         "note": "funding rate (8h settlement); mapped to the 1h bar closing at the funding time"},
        {"source": "binance-fapi",
         "endpoint": f"{BINANCE_OI}?symbol=<SYM>&period=5m",
         "retrieved_at": now,
         "note": "open interest, 5m snapshots; the exchange only retains the last ~30 days"},
        {"source": "cryptohftdata",
         "endpoint": (f"{CHD_API}/v1/download?file=binance_futures/<YYYY-MM-DD>/<HH>/"
                      "<SYM>_open_interest.parquet"),
         "retrieved_at": now,
         "note": (f"Binance-futures open interest, 5m snapshots in hourly zstd-parquet files; "
                  f"history starts {chd_start} (probed); primary long-range OI source")},
        {"source": "binance-spot",
         "endpoint": f"{BINANCE_SPOT}/api/v3/klines?symbol=<SYM>&interval=1h",
         "retrieved_at": now,
         "note": "spot 1h klines; independent cross-check series in data/crosscheck/"},
        {"source": "bybit-linear",
         "endpoint": f"{BYBIT}/v5/market/kline?category=linear&symbol=<SYM>&interval=60",
         "retrieved_at": now,
         "note": "independent venue (Bybit USDT-margined perp) 1h klines; cross-check series"},
        {"source": "bybit-linear",
         "endpoint": f"{BYBIT}/v5/market/open-interest?category=linear&symbol=<SYM>&intervalTime=1h",
         "retrieved_at": now,
         "note": "Bybit open interest, 1h, history from 2021; DIFFERENT venue than the Binance "
                 "oi column - kept as a separate cross-check file, never merged into `oi`"},
        {"source": "bybit-linear",
         "endpoint": f"{BYBIT}/v5/market/funding/history?category=linear&symbol=<SYM>",
         "retrieved_at": now,
         "note": "Bybit funding rate history; cross-check for the funding column"},
    ]


def write_manifest(data_dir: Path, datasets: list[dict], note: str, chd_start: str) -> dict:
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    for d in datasets:
        fp = data_dir / d["file"]
        if fp.exists():
            d["sha256"] = sha256_file(fp)
            bars = pd.read_parquet(fp)
            d["gaps"] = gap_stats(pd.DatetimeIndex(bars.index))
            d["bytes"] = int(fp.stat().st_size)
        else:
            d["sha256"] = None
            d["gaps"] = None
            d["bytes"] = None

    manifest = {
        "generated_at": now,
        "note": note,
        "bar_convention": (
            "index = UTC bar CLOSE boundary (open time + 1h), tz-aware UTC, closed bars only; "
            "missing bars are NOT filled; oi = Binance-futures open interest in base units "
            "(last 5m sample of each hour); funding = Binance 8h funding rate mapped to the "
            "bar closing at the funding time"),
        "sources": _sources_block(now, chd_start),
        "datasets": datasets,
    }
    with open(data_dir / MANIFEST_NAME, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    return manifest


def merge_manifest(data_dir: Path, entries: list[dict], note: str, chd_start: str) -> dict:
    """Merge newly computed dataset entries into an existing manifest."""
    old: dict = {}
    if (data_dir / MANIFEST_NAME).exists():
        try:
            old = {d["symbol"]: d for d in json.loads((data_dir / MANIFEST_NAME)
                                                      .read_text(encoding="utf-8"))["datasets"]}
        except Exception:  # noqa: BLE001
            old = {}
    for e in entries:
        prev = old.get(e["symbol"], {})
        merged = dict(prev)
        merged.update(e)
        if "crosscheck_files" in e and not e["crosscheck_files"] and prev.get("crosscheck_files"):
            merged["crosscheck_files"] = prev["crosscheck_files"]
        old[e["symbol"]] = merged
    datasets = [old[k] for k in sorted(old)]
    return write_manifest(data_dir, datasets, note, chd_start)


# --------------------------------------------------------------------------- #
# Cross-source divergence
# --------------------------------------------------------------------------- #


def _divergence(main: pd.DataFrame, other: pd.DataFrame, other_name: str, symbol: str) -> dict | None:
    j = pd.DataFrame({"a": main["close"], "b": other["close"], "va": main["volume"]}).dropna(
        subset=["a", "b"])
    if not len(j):
        return None
    absd = (j["a"] - j["b"]).abs()
    reld = absd / j["b"].replace(0, pd.NA)
    jv = pd.DataFrame({"a": main["volume"], "b": other["volume"]}).dropna()
    vcorr = float(jv["a"].corr(jv["b"])) if len(jv) > 10 else float("nan")
    # Bars with zero traded volume on the primary venue carry a stale counterpart close;
    # they are reported separately so the headline numbers stay meaningful.
    live = j[j["va"] > 0]
    live_abs = (live["a"] - live["b"]).abs()
    live_rel = live_abs / live["b"].replace(0, pd.NA)
    return {
        "symbol": symbol,
        "other": other_name,
        "bars": int(len(j)),
        "max_abs": float(absd.max()),
        "median_abs": float(absd.median()),
        "max_rel": float(reld.max()),
        "median_rel": float(reld.median()),
        "p99_rel": float(reld.quantile(0.99)),
        "frac_gt_0.1pct": float((reld > 0.001).mean()),
        "volume_corr": vcorr,
        "zero_vol_bars": int((j["va"] <= 0).sum()),
        "live_bars": int(len(live)),
        "live_max_rel": float(live_rel.max()) if len(live) else float("nan"),
        "live_median_rel": float(live_rel.median()) if len(live) else float("nan"),
        "live_max_abs": float(live_abs.max()) if len(live) else float("nan"),
    }


def cross_divergence(data_dir: Path, symbol: str) -> list[dict]:
    main_p = data_dir / symbol / f"{TIMEFRAME}.parquet"
    if not main_p.exists():
        return []
    main = pd.read_parquet(main_p)
    out: list[dict] = []
    for name, fname in (("binance-spot", f"binance_spot_{symbol}_{TIMEFRAME}.parquet"),
                        ("bybit", f"bybit_{symbol}_{TIMEFRAME}.parquet")):
        p = data_dir / "crosscheck" / fname
        if p.exists():
            d = _divergence(main, pd.read_parquet(p), name, symbol)
            if d:
                out.append(d)
    return out


# --------------------------------------------------------------------------- #
# Verify
# --------------------------------------------------------------------------- #


def verify(data_dir: Path, symbols: list[str]) -> int:
    """Integrity checks (requirement 5). Returns process exit code."""
    failures = 0
    print("\n=== INTEGRITY CHECKS ===")
    rows = []
    for sym in symbols:
        p = data_dir / sym / f"{TIMEFRAME}.parquet"
        if not p.exists():
            print(f"  {sym}: MISSING {p}")
            failures += 1
            continue
        df = pd.read_parquet(p)
        idx = pd.DatetimeIndex(df.index)
        problems = []
        if not idx.is_monotonic_increasing:
            problems.append("index not monotonic")
        if idx.has_duplicates:
            problems.append("duplicate index entries")
        if idx.tz is None or str(idx.tz) != "UTC":
            problems.append("index not tz-aware UTC")
        bad_ohlc = int((df["low"] > df[["open", "close"]].min(axis=1)).sum()
                        + (df["high"] < df[["open", "close"]].max(axis=1)).sum()
                        + (df["low"] > df["high"]).sum())
        if bad_ohlc:
            problems.append(f"{bad_ohlc} bars violate low<=min(o,c)<=max(o,c)<=high")
        neg_v = int((df["volume"] < 0).sum())
        if neg_v:
            problems.append(f"{neg_v} bars with negative volume")
        now_ms = int(time.time() * 1000)
        fut = int((idx.as_unit("ms").asi8 > now_ms + 60_000).sum())
        if fut:
            problems.append(f"{fut} bars in the future")
        gs = gap_stats(idx)
        oi_cov = df["oi"].dropna()
        rows.append({
            "symbol": sym,
            "rows": len(df),
            "start": idx[0].strftime("%Y-%m-%d %H:%M") if len(idx) else "-",
            "end": idx[-1].strftime("%Y-%m-%d %H:%M") if len(idx) else "-",
            "missing_bars": gs["missing_bars"],
            "longest_gap_h": gs["longest_gap_hours"],
            "oi_rows": len(oi_cov),
            "oi_start": oi_cov.index[0].strftime("%Y-%m-%d") if len(oi_cov) else "-",
            "funding_rows": int(df["funding"].notna().sum()),
            "status": "OK" if not problems else "FAIL: " + "; ".join(problems),
        })
        failures += len(problems)

    if rows:
        print(pd.DataFrame(rows).to_string(index=False))

    print("\n=== CROSS-SOURCE DIVERGENCE (Binance futures close vs comparison venues) ===")
    divs: list[dict] = []
    for s in symbols:
        divs.extend(cross_divergence(data_dir, s))
    if divs:
        print(pd.DataFrame(divs).to_string(index=False, float_format=lambda x: f"{x:.6g}"))
    else:
        print("  (no cross-check series found)")

    print(f"\nverify: {'CLEAN' if failures == 0 else f'{failures} PROBLEM(S)'}")
    return 0 if failures == 0 else 1


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=os.environ.get("YUKA_DATA_DIR", DEFAULT_DATA_DIR))
    ap.add_argument("--symbols", default=",".join(SYMBOLS),
                    help="comma-separated, default: " + ",".join(SYMBOLS))
    ap.add_argument("--refresh", action="store_true", help="re-download cached raw data")
    ap.add_argument("--verify", action="store_true", help="run integrity checks only")
    ap.add_argument("--stage", default="all",
                    choices=["all", "primary", "cross", "chd"],
                    help="which part of the pipeline to run")
    ap.add_argument("--skip", default="", help="skip sources: chd,spot,bybit (comma-separated)")
    ap.add_argument("--chd-start", default=CHD_OI_START_DEFAULT,
                    help="first UTC day for cryptohftdata OI")
    ap.add_argument("--workers", type=int, default=64,
                    help="parallel downloads for cryptohftdata")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    skip = {s.strip() for s in args.skip.split(",") if s.strip()}

    if args.verify:
        return verify(data_dir, symbols)

    data_dir.mkdir(parents=True, exist_ok=True)
    # 'primary' stage = OHLCV + funding + Binance OI only (no cryptohftdata backfill);
    # 'chd' stage = cryptohftdata OI backfill + re-assembly; 'cross' = comparison series.
    skip_chd = "chd" in skip or args.stage == "primary"
    with_cross = (args.stage != "chd") and "spot" not in skip and "bybit" not in skip

    log(f"fetch_crypto: stage={args.stage} symbols={len(symbols)} -> {data_dir}")
    t0 = time.time()
    entries = []
    for sym in symbols:
        entries.append(assemble_symbol(
            data_dir, sym,
            refresh=args.refresh,
            skip_chd=skip_chd,
            chd_start=args.chd_start,
            workers=args.workers,
            with_cross=with_cross,
        ))

    note = ("crypto market data for the yukaCTA 60m model; primary OHLCV = Binance USDT-M futures; "
            f"oi = Binance OI (cryptohftdata history from {args.chd_start} + Binance 30d window) "
            "when the chd stage ran, otherwise Binance ~30d only; funding = Binance 8h funding; "
            "cross-check series = Binance spot + Bybit linear in data/crosscheck/")
    manifest = merge_manifest(data_dir, entries, note, args.chd_start)

    print("\n=== FETCH SUMMARY ===")
    summ = [{
        "symbol": d["symbol"], "rows": d["rows"], "start": d["start"], "end": d["end"],
        "oi_rows": d.get("oi_rows"), "oi_start": d.get("oi_start"), "oi_src": d.get("oi_source"),
        "funding_rows": d.get("funding_rows"),
        "missing": (d.get("gaps") or {}).get("missing_bars"),
        "sha256": (d.get("sha256") or "")[:12],
    } for d in manifest["datasets"]]
    print(pd.DataFrame(summ).to_string(index=False))
    print(f"\nmanifest: {data_dir / MANIFEST_NAME}   (elapsed {time.time() - t0:.0f}s)")

    return verify(data_dir, symbols)


if __name__ == "__main__":
    sys.exit(main())
