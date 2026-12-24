#!/usr/bin/env python3
"""Fetch and govern the Wave 5 Bybit linear-perpetual research dataset.

Public Bybit V5 linear perpetual klines (1h/4h/1d) from earliest available bar
strictly before the sealed holdout start 2025-12-20T00:00:00Z.  Also builds
funding / open-interest side files under ``data/wave5/aux`` strictly before the
holdout boundary, reusing pre-existing ``data/_raw/bybit_*`` files only through
a pyarrow timestamp filter so post-holdout rows are never loaded.

Outputs:
  data/wave5/raw/bybit/<SYM>/<tf>.parquet
  data/wave5/governed/<SYM>/<tf>/<SYM>_<tf>.parquet
  data/wave5/aux/bybit_<SYM>_funding.parquet
  data/wave5/aux/bybit_<SYM>_oi_1h.parquet
  data/wave5/governed/MANIFEST.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import requests

REPO = Path(__file__).resolve().parent.parent
DATA_DIR = REPO / "data" / "wave5"
RAW_DIR = DATA_DIR / "raw" / "bybit"
GOVERNED_DIR = DATA_DIR / "governed"
AUX_DIR = DATA_DIR / "aux"

BASE_URL = "https://api.bybit.com"
KLINE_URL = f"{BASE_URL}/v5/market/kline"
FUNDING_URL = f"{BASE_URL}/v5/market/funding/history"
OI_URL = f"{BASE_URL}/v5/market/open-interest"

HOLDOUT_START_UTC = "2025-12-20T00:00:00Z"
HOLDOUT_START_MS = 1766188800000

SYMBOLS = [
    "BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT",
    "DOGEUSDT", "ADAUSDT", "LINKUSDT", "AVAXUSDT",
]
TIMEFRAMES = {"1h": ("60", 3_600_000), "4h": ("240", 14_400_000), "1d": ("D", 86_400_000)}
REUSE_SYMBOLS = {"BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT"}

RAW_COLUMNS = [
    "timestamp", "datetime", "open", "high", "low", "close",
    "volume", "quote_volume",
]
GOVERNED_COLUMNS = RAW_COLUMNS


def log(msg: str) -> None:
    print(msg, flush=True)


def _session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": "yukaCTA-wave5-data/1.0"})
    return s


def http_get_json(url: str, params: dict, *, retries: int = 6, timeout: int = 30) -> dict:
    delay = 1.0
    last_exc: Exception | None = None
    for _ in range(retries):
        try:
            r = _session().get(url, params=params, timeout=timeout)
            if r.status_code in (429, 418):
                ra = r.headers.get("Retry-After")
                wait = float(ra) if ra and ra.isdigit() else delay
                log(f"    rate-limited {r.status_code}, sleep {wait:.1f}s")
                time.sleep(wait)
                delay = min(delay * 2, 60)
                continue
            if r.status_code >= 500:
                raise RuntimeError(f"HTTP {r.status_code}")
            r.raise_for_status()
            j = r.json()
            if int(j.get("retCode", -1)) != 0:
                raise RuntimeError(f"bybit retCode={j.get('retCode')} msg={j.get('retMsg')}")
            return j
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            time.sleep(delay)
            delay = min(delay * 2, 60)
    raise RuntimeError(f"GET {url} failed after {retries} attempts: {last_exc}")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _kline_rows_to_frame(rows: list[list[str]]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=RAW_COLUMNS)
    df = pd.DataFrame(rows, columns=[
        "timestamp", "open", "high", "low", "close", "volume", "quote_volume",
    ])
    df["timestamp"] = pd.to_numeric(df["timestamp"], errors="raise").astype("int64")
    for col in ("open", "high", "low", "close", "volume", "quote_volume"):
        df[col] = pd.to_numeric(df[col], errors="raise").astype("float64")
    df = df.sort_values("timestamp").drop_duplicates("timestamp", keep="last")
    df["datetime"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    return df[RAW_COLUMNS].reset_index(drop=True)


def fetch_klines(symbol: str, tf: str) -> pd.DataFrame:
    interval, step_ms = TIMEFRAMES[tf]
    rows: list[list[str]] = []
    end = HOLDOUT_START_MS - 1
    pages = 0
    while True:
        j = http_get_json(KLINE_URL, {
            "category": "linear",
            "symbol": symbol,
            "interval": interval,
            "limit": 1000,
            "end": end,
        })
        batch = j.get("result", {}).get("list", []) or []
        pages += 1
        if not batch:
            break
        kept = [r for r in batch if int(r[0]) < HOLDOUT_START_MS]
        rows.extend(kept)
        min_ts = min(int(r[0]) for r in batch)
        if len(batch) < 1000 or min_ts <= 0:
            break
        next_end = min_ts - 1
        if next_end >= end:
            break
        end = next_end
        time.sleep(0.05)
    df = _kline_rows_to_frame(rows)
    if len(df) and int(df["timestamp"].max()) >= HOLDOUT_START_MS:
        raise RuntimeError(f"{symbol}/{tf}: holdout leak in fetched klines")
    log(f"  kline {symbol}/{tf}: {len(df)} rows, {pages} page(s)")
    return df


def _fetch_funding_api(symbol: str) -> tuple[pd.DataFrame, int]:
    rows: list[dict] = []
    end = HOLDOUT_START_MS - 1
    pages = 0
    while True:
        j = http_get_json(FUNDING_URL, {
            "category": "linear",
            "symbol": symbol,
            "limit": 200,
            "endTime": end,
        })
        batch = j.get("result", {}).get("list", []) or []
        pages += 1
        if not batch:
            break
        kept = [
            r for r in batch
            if int(r["fundingRateTimestamp"]) < HOLDOUT_START_MS
        ]
        rows.extend(kept)
        min_ts = min(int(r["fundingRateTimestamp"]) for r in batch)
        if len(batch) < 200 or min_ts <= 0:
            break
        next_end = min_ts - 1
        if next_end >= end:
            break
        end = next_end
        time.sleep(0.05)
    if not rows:
        return pd.DataFrame(columns=["funding_ms", "funding"]), pages
    df = pd.DataFrame(rows)
    out = pd.DataFrame({
        "funding_ms": pd.to_numeric(df["fundingRateTimestamp"], errors="raise").astype("int64"),
        "funding": pd.to_numeric(df["fundingRate"], errors="raise").astype("float64"),
    })
    out = out.drop_duplicates("funding_ms", keep="last").sort_values("funding_ms")
    out = out[out["funding_ms"] < HOLDOUT_START_MS].reset_index(drop=True)
    return out, pages


def _fetch_oi_api(symbol: str) -> tuple[pd.DataFrame, int]:
    rows: list[dict] = []
    end = HOLDOUT_START_MS - 1
    pages = 0
    while True:
        j = http_get_json(OI_URL, {
            "category": "linear",
            "symbol": symbol,
            "intervalTime": "1h",
            "limit": 200,
            "endTime": end,
        })
        batch = j.get("result", {}).get("list", []) or []
        pages += 1
        if not batch:
            break
        kept = [r for r in batch if int(r["timestamp"]) < HOLDOUT_START_MS]
        rows.extend(kept)
        min_ts = min(int(r["timestamp"]) for r in batch)
        if len(batch) < 200 or min_ts <= 0:
            break
        next_end = min_ts - 1
        if next_end >= end:
            break
        end = next_end
        time.sleep(0.05)
    if not rows:
        return pd.DataFrame(columns=["ts_ms", "oi"]), pages
    df = pd.DataFrame(rows)
    out = pd.DataFrame({
        "ts_ms": pd.to_numeric(df["timestamp"], errors="raise").astype("int64"),
        "oi": pd.to_numeric(df["openInterest"], errors="raise").astype("float64"),
    })
    out = out[out["oi"] > 0]
    out = out.drop_duplicates("ts_ms", keep="last").sort_values("ts_ms")
    out = out[out["ts_ms"] < HOLDOUT_START_MS].reset_index(drop=True)
    return out, pages


def _read_filtered_parquet(path: Path, ts_col: str) -> pd.DataFrame:
    """Read only rows with ts_col < holdout from an existing side file."""
    table = pq.read_table(path, filters=[(ts_col, "<", HOLDOUT_START_MS)])
    return table.to_pandas()


def build_aux(symbol: str, results: dict) -> None:
    AUX_DIR.mkdir(parents=True, exist_ok=True)
    funding_path = AUX_DIR / f"bybit_{symbol}_funding.parquet"
    oi_path = AUX_DIR / f"bybit_{symbol}_oi_1h.parquet"

    f_src = REPO / "data" / "_raw" / f"bybit_{symbol}_funding.parquet"
    o_src = REPO / "data" / "_raw" / f"bybit_{symbol}_oi_1h.parquet"

    if funding_path.exists() and not results.get("_refresh_aux", False):
        fund = pd.read_parquet(funding_path)
        if symbol in REUSE_SYMBOLS and f_src.exists():
            fund_source = "reused data/_raw/bybit_%s_funding.parquet filtered < holdout" % symbol
        else:
            fund_source = f"bybit {FUNDING_URL} endTime<holdout (cached)"
    elif symbol in REUSE_SYMBOLS and f_src.exists():
        fund = _read_filtered_parquet(f_src, "funding_ms")
        fund = (
            fund[["funding_ms", "funding"]]
            .astype({"funding_ms": "int64", "funding": "float64"})
            .drop_duplicates("funding_ms", keep="last")
            .sort_values("funding_ms")
            .reset_index(drop=True)
        )
        fund_source = "reused data/_raw filtered < holdout"
    else:
        fund, pages = _fetch_funding_api(symbol)
        fund_source = f"bybit {FUNDING_URL} endTime<holdout ({pages} pages)"
    if len(fund) and int(fund["funding_ms"].max()) >= HOLDOUT_START_MS:
        raise RuntimeError(f"{symbol}: holdout leak in funding")
    fund.to_parquet(funding_path, index=False)
    log(f"  funding {symbol}: {len(fund)} rows")

    if oi_path.exists() and not results.get("_refresh_aux", False):
        oi = pd.read_parquet(oi_path)
        if symbol in REUSE_SYMBOLS and o_src.exists():
            oi_source = "reused data/_raw/bybit_%s_oi_1h.parquet filtered < holdout" % symbol
        else:
            oi_source = f"bybit {OI_URL} endTime<holdout (cached)"
    elif symbol in REUSE_SYMBOLS and o_src.exists():
        oi = _read_filtered_parquet(o_src, "ts_ms")
        oi = (
            oi[["ts_ms", "oi"]]
            .astype({"ts_ms": "int64", "oi": "float64"})
            .pipe(lambda d: d[d["oi"] > 0])
            .drop_duplicates("ts_ms", keep="last")
            .sort_values("ts_ms")
            .reset_index(drop=True)
        )
        oi_source = "reused data/_raw filtered < holdout"
    else:
        oi, pages = _fetch_oi_api(symbol)
        oi_source = f"bybit {OI_URL} endTime<holdout ({pages} pages)"
    if len(oi) and int(oi["ts_ms"].max()) >= HOLDOUT_START_MS:
        raise RuntimeError(f"{symbol}: holdout leak in OI")
    oi.to_parquet(oi_path, index=False)
    log(f"  oi {symbol}: {len(oi)} rows")

    def _range(ts: pd.Series) -> list[str | None]:
        if len(ts) == 0:
            return [None, None]
        return [
            str(pd.to_datetime(int(ts.min()), unit="ms", utc=True)),
            str(pd.to_datetime(int(ts.max()), unit="ms", utc=True)),
        ]

    results[symbol]["funding"] = {
        "path": str(funding_path.relative_to(REPO)),
        "rows": int(len(fund)),
        "first_utc": _range(fund["funding_ms"])[0],
        "last_utc": _range(fund["funding_ms"])[1],
        "sha256": sha256_file(funding_path),
        "source": fund_source,
    }
    results[symbol]["oi"] = {
        "path": str(oi_path.relative_to(REPO)),
        "rows": int(len(oi)),
        "first_utc": _range(oi["ts_ms"])[0],
        "last_utc": _range(oi["ts_ms"])[1],
        "sha256": sha256_file(oi_path),
        "source": oi_source,
    }


def _governed_frame(raw: pd.DataFrame, step_ms: int) -> pd.DataFrame:
    df = raw.copy()
    if len(df) and int(df["timestamp"].max()) + step_ms > HOLDOUT_START_MS:
        # Bar may close exactly at holdout start; anything beyond leaks in.
        bad = df[df["timestamp"] + step_ms > HOLDOUT_START_MS]
        if len(bad) and int(bad["timestamp"].max()) >= HOLDOUT_START_MS:
            raise RuntimeError("holdout leak in governed frame")
    df = df[GOVERNED_COLUMNS].sort_values("timestamp").reset_index(drop=True)
    return df


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--symbols", nargs="+", default=SYMBOLS)
    ap.add_argument("--skip-aux", action="store_true")
    ap.add_argument("--refresh", action="store_true",
                    help="re-fetch raw klines/aux even if present (never post-holdout)")
    ap.add_argument("--aux-workers", type=int, default=4)
    args = ap.parse_args(argv)
    retrieved_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    GOVERNED_DIR.mkdir(parents=True, exist_ok=True)

    manifest: dict = {
        "schema": "yuka.wave5.bybit-governed/1",
        "generated_at_utc": retrieved_at,
        "holdout_start_utc": HOLDOUT_START_UTC,
        "holdout_start_ms": HOLDOUT_START_MS,
        "source": {
            "venue": "bybit-linear-perpetual",
            "endpoint": KLINE_URL,
            "url_template": f"{KLINE_URL}?category=linear&symbol=<SYM>&interval=<60|240|D>&limit=1000&end=<ms>",
            "funding_endpoint": f"{FUNDING_URL}?category=linear&symbol=<SYM>&limit=200&endTime=<ms>",
            "oi_endpoint": f"{OI_URL}?category=linear&symbol=<SYM>&intervalTime=1h&limit=200&endTime=<ms>",
            "retrieved_at_utc": retrieved_at,
            "note": "all requests constrained with endTime/end < 2025-12-20T00:00:00Z; "
                    "only completed bars strictly before holdout start",
        },
        "bar_convention": {
            "timestamp": "UTC bar-open epoch milliseconds (int64)",
            "datetime": "UTC bar-open timestamp",
            "close_ms": "timestamp + timeframe_ms",
            "governed_schema": GOVERNED_COLUMNS,
            "holdout_rule": "row open timestamp < 2025-12-20T00:00:00Z; "
                            "last 1h/4h/1d bar closes exactly at holdout start at latest",
            "no_forward_fill": True,
        },
        "symbols": {},
    }

    for symbol in args.symbols:
        sym_entry: dict = {"timeframes": {}}
        for tf, (_interval, step_ms) in TIMEFRAMES.items():
            raw_path = RAW_DIR / symbol / f"{tf}.parquet"
            raw_path.parent.mkdir(parents=True, exist_ok=True)
            gov_path = GOVERNED_DIR / symbol / tf / f"{symbol}_{tf}.parquet"
            gov_path.parent.mkdir(parents=True, exist_ok=True)
            if raw_path.exists() and not args.refresh:
                raw = pd.read_parquet(raw_path)
                src_note = "cached raw"
            else:
                raw = fetch_klines(symbol, tf)
                raw.to_parquet(raw_path, index=False)
                src_note = "fetched"
            if len(raw) and int(raw["timestamp"].max()) >= HOLDOUT_START_MS:
                raise RuntimeError(f"{symbol}/{tf}: cached raw contains holdout rows")
            gov = _governed_frame(raw, step_ms)
            gov.to_parquet(gov_path, index=False)
            ts = gov["timestamp"]
            sym_entry["timeframes"][tf] = {
                "raw_path": str(raw_path.relative_to(REPO)),
                "raw_sha256": sha256_file(raw_path),
                "governed_path": str(gov_path.relative_to(REPO)),
                "governed_sha256": sha256_file(gov_path),
                "rows": int(len(gov)),
                "first_open_utc": str(pd.to_datetime(int(ts.min()), unit="ms", utc=True)) if len(ts) else None,
                "last_open_utc": str(pd.to_datetime(int(ts.max()), unit="ms", utc=True)) if len(ts) else None,
                "last_close_utc": str(pd.to_datetime(int(ts.max()) + step_ms, unit="ms", utc=True)) if len(ts) else None,
                "interval_ms": int(step_ms),
                "source_note": src_note,
            }
        manifest["symbols"][symbol] = sym_entry

    if not args.skip_aux:
        refresh_aux = bool(args.refresh)
        manifest["symbols"]["_refresh_aux"] = refresh_aux
        with ThreadPoolExecutor(max_workers=int(args.aux_workers)) as ex:
            futs = {ex.submit(build_aux, sym, manifest["symbols"]): sym
                    for sym in args.symbols}
            for fut in as_completed(futs):
                fut.result()
        manifest["symbols"].pop("_refresh_aux", None)

    manifest_path = GOVERNED_DIR / "MANIFEST.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    log(f"wrote {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
