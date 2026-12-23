#!/usr/bin/env python3
"""Incrementally update Bybit governed-lake 1h/4h OHLCV bars.

Fetches only bars after the current last bar-open timestamp from Bybit V5
public klines, ignores the still-forming bar, validates OHLCV, and writes the
merged frame atomically (temp file + replace). Does not alter historical rows.

Usage:
    python tools/update_bybit_klines.py
    python tools/update_bybit_klines.py --symbols BTCUSDT ETHUSDT --timeframes 4h
"""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd

REPO = Path(__file__).resolve().parent.parent
DEFAULT_LAKE = Path(
    "/home/da/桌面/iflow/database/03_governed_lake/v2_parquet_lake/"
    "crypto/bybit_perpetuals"
)
BASE_URL = "https://api.bybit.com/v5/market/kline"
SYMBOLS = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT"]
# timeframe -> (Bybit interval, bar length ms)
TIMEFRAMES = {"1h": ("60", 3600_000), "4h": ("240", 14400_000)}


def get_json(params: dict[str, Any], timeout: int = 30) -> dict:
    req = Request(
        f"{BASE_URL}?{urlencode(params)}",
        headers={"User-Agent": "yukaCTA/1.0", "Accept": "application/json"},
    )
    last: Exception | None = None
    for attempt in range(4):
        try:
            with urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            if data.get("retCode") != 0:
                raise RuntimeError(f"bybit error: {data.get('retCode')} {data.get('retMsg')}")
            return data
        except (URLError, TimeoutError, OSError, RuntimeError) as exc:
            last = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"request failed {params}: {last}")


def fetch_klines_after(symbol: str, interval: str, start_ms: int, now_ms: int) -> list[dict]:
    rows: list[dict] = []
    cursor = start_ms
    while cursor < now_ms:
        data = get_json(
            {
                "category": "linear",
                "symbol": symbol,
                "interval": interval,
                "start": cursor,
                "end": now_ms,
                "limit": 1000,
            }
        )
        items = data.get("result", {}).get("list", [])
        if not items:
            break
        parsed = []
        for it in items:
            # Bybit order: start, open, high, low, close, volume, turnover
            ts = int(it[0])
            parsed.append(
                {
                    "timestamp": ts,
                    "datetime": str(pd.to_datetime(ts, unit="ms", utc=True).tz_localize(None)),
                    "open": float(it[1]),
                    "high": float(it[2]),
                    "low": float(it[3]),
                    "close": float(it[4]),
                    "volume": float(it[5]),
                    "quote_volume": float(it[6]),
                }
            )
        rows.extend(parsed)
        nxt = max(p["timestamp"] for p in parsed) + 1
        if nxt <= cursor:
            break
        cursor = nxt
        if len(items) < 1000:
            break
        time.sleep(0.05)
    # Keep only complete bars and rows after the existing boundary.
    step = TIMEFRAMES_DURATION[interval]
    return [r for r in rows if r["timestamp"] >= start_ms and r["timestamp"] + step <= now_ms]


TIMEFRAMES_DURATION = {v[0]: v[1] for v in TIMEFRAMES.values()}


def validate_rows(df: pd.DataFrame, label: str) -> None:
    if df["timestamp"].duplicated().any():
        raise ValueError(f"{label}: duplicate timestamps after merge")
    if not df["timestamp"].is_monotonic_increasing:
        raise ValueError(f"{label}: timestamps not increasing")
    if not (
        (df["high"] >= df[["open", "close"]].max(axis=1)).all()
        and (df["low"] <= df[["open", "close"]].min(axis=1)).all()
        and (df[["open", "high", "low", "close"]] > 0).all().all()
        and (df["volume"] >= 0).all()
    ):
        raise ValueError(f"{label}: OHLCV invariant violation")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--symbols", nargs="+", default=SYMBOLS)
    ap.add_argument("--timeframes", nargs="+", default=["1h", "4h"], choices=sorted(TIMEFRAMES))
    ap.add_argument("--lake-dir", default=str(DEFAULT_LAKE))
    ap.add_argument("--out", default=str(REPO / "reports" / "wave3" / "bybit_kline_update.json"))
    args = ap.parse_args(argv)
    lake = Path(args.lake_dir)
    now_ms = int(time.time() * 1000)
    summary: dict[str, Any] = {
        "updated_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "now_ms": now_ms,
        "source": "Bybit V5 /v5/market/kline linear",
        "symbols": {},
    }
    for sym in args.symbols:
        entry: dict[str, Any] = {}
        for tf in args.timeframes:
            interval, step = TIMEFRAMES[tf]
            path = lake / sym / tf / f"{sym}_{tf}.parquet"
            if not path.exists():
                raise FileNotFoundError(path)
            old = pd.read_parquet(path)
            last = int(old["timestamp"].max())
            start = last + step
            new_rows = fetch_klines_after(sym, interval, start, now_ms)
            if new_rows:
                add = pd.DataFrame(new_rows)
                add = add[list(old.columns)]
                merged = pd.concat([old, add], ignore_index=True)
                merged = merged.drop_duplicates("timestamp", keep="last").sort_values("timestamp")
                validate_rows(merged, f"{sym}/{tf}")
                tmp = path.with_suffix(".parquet.tmp")
                merged.to_parquet(tmp, index=False)
                os.replace(tmp, path)
            else:
                merged = old
            entry[tf] = {
                "path": str(path),
                "before_last_open_ms": last,
                "after_last_open_ms": int(merged["timestamp"].max()),
                "before_rows": int(len(old)),
                "after_rows": int(len(merged)),
                "added": int(len(merged) - len(old)),
                "added_first_utc": (
                    str(pd.to_datetime(new_rows[0]["timestamp"], unit="ms", utc=True))
                    if new_rows else None
                ),
                "added_last_utc": (
                    str(pd.to_datetime(new_rows[-1]["timestamp"], unit="ms", utc=True))
                    if new_rows else None
                ),
                "last_complete_close_utc": str(
                    pd.to_datetime(int(merged["timestamp"].max()) + step, unit="ms", utc=True)
                ),
            }
            print(
                f"{sym} {tf}: +{entry[tf]['added']} -> {entry[tf]['after_rows']} rows, "
                f"last open {pd.to_datetime(entry[tf]['after_last_open_ms'], unit='ms', utc=True)}"
            )
        summary["symbols"][sym] = entry
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
