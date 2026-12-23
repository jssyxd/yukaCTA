#!/usr/bin/env python3
"""Incrementally refresh Bybit funding and open-interest snapshots.

Reads the existing ``data/_raw/bybit_<SYM>_funding.parquet`` and
``data/_raw/bybit_<SYM>_oi_1h.parquet``, fetches only rows after the current
last timestamp from Bybit V5, merges deterministically, drops non-positive OI,
and records coverage/interval diagnostics.

Usage:
    python tools/update_bybit_aux.py
    python tools/update_bybit_aux.py --symbols BTCUSDT ETHUSDT
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd

REPO = Path(__file__).resolve().parent.parent
BASE_URL = "https://api.bybit.com"
HOUR_MS = 3600 * 1000
SYMBOLS = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT"]


def get_json(url: str, params: dict[str, Any], timeout: int = 30) -> dict:
    req = Request(
        f"{url}?{urlencode(params)}",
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
    raise RuntimeError(f"request failed {url} {params}: {last}")


def fetch_funding_after(symbol: str, start_ms: int, end_ms: int) -> list[tuple[int, float]]:
    rows: list[tuple[int, float]] = []
    cursor = start_ms
    while cursor < end_ms:
        data = get_json(
            f"{BASE_URL}/v5/market/funding/history",
            {
                "category": "linear",
                "symbol": symbol,
                "startTime": cursor,
                "endTime": end_ms,
                "limit": 200,
            },
        )
        items = data.get("result", {}).get("list", [])
        if not items:
            break
        got = [(int(r["fundingRateTimestamp"]), float(r["fundingRate"])) for r in items]
        rows.extend(got)
        nxt = max(t for t, _ in got) + 1
        if nxt <= cursor:
            break
        cursor = nxt
        if len(items) < 200:
            break
        time.sleep(0.05)
    return rows


def fetch_oi_after(symbol: str, start_ms: int, end_ms: int) -> list[tuple[int, float]]:
    rows: list[tuple[int, float]] = []
    cursor = start_ms
    while cursor < end_ms:
        data = get_json(
            f"{BASE_URL}/v5/market/open-interest",
            {
                "category": "linear",
                "symbol": symbol,
                "intervalTime": "1h",
                "startTime": cursor,
                "endTime": end_ms,
                "limit": 200,
            },
        )
        items = data.get("result", {}).get("list", [])
        if not items:
            break
        got = [(int(r["timestamp"]), float(r["openInterest"])) for r in items]
        rows.extend(got)
        nxt = max(t for t, _ in got) + 1
        if nxt <= cursor:
            break
        cursor = nxt
        if len(items) < 200:
            break
        time.sleep(0.05)
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--symbols", nargs="+", default=SYMBOLS)
    ap.add_argument("--raw-dir", default=str(REPO / "data" / "_raw"))
    ap.add_argument("--out", default=str(REPO / "reports" / "wave3" / "bybit_aux_update.json"))
    args = ap.parse_args(argv)
    raw_dir = Path(args.raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    now_ms = int(time.time() * 1000)
    summary: dict[str, Any] = {
        "updated_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "source": "Bybit V5 public REST",
        "symbols": {},
    }

    for sym in args.symbols:
        item: dict[str, Any] = {}
        # funding
        fpath = raw_dir / f"bybit_{sym}_funding.parquet"
        old_f = pd.read_parquet(fpath) if fpath.exists() else pd.DataFrame(columns=["funding_ms", "funding"])
        start = int(old_f["funding_ms"].max()) + 1 if len(old_f) else 1577836800000
        new_f = fetch_funding_after(sym, start, now_ms)
        if new_f:
            add = pd.DataFrame(new_f, columns=["funding_ms", "funding"])
            old_f = (pd.concat([old_f, add], ignore_index=True)
                     .drop_duplicates("funding_ms").sort_values("funding_ms"))
            old_f.to_parquet(fpath, index=False)
        intervals = (pd.to_datetime(old_f["funding_ms"].sort_values(), unit="ms").diff()
                     .dropna().dt.total_seconds().div(3600).round(3).value_counts().to_dict())
        item["funding"] = {
            "rows": int(len(old_f)),
            "added": len(new_f),
            "start_utc": str(pd.to_datetime(old_f["funding_ms"].min(), unit="ms")),
            "end_utc": str(pd.to_datetime(old_f["funding_ms"].max(), unit="ms")),
            "interval_hours": {str(k): int(v) for k, v in intervals.items()},
        }
        # open interest
        opath = raw_dir / f"bybit_{sym}_oi_1h.parquet"
        old_o = pd.read_parquet(opath) if opath.exists() else pd.DataFrame(columns=["ts_ms", "oi"])
        start = int(old_o["ts_ms"].max()) + 1 if len(old_o) else 1577836800000
        new_o = fetch_oi_after(sym, start, now_ms)
        if new_o:
            add = pd.DataFrame(new_o, columns=["ts_ms", "oi"])
            old_o = (pd.concat([old_o, add], ignore_index=True)
                     .drop_duplicates("ts_ms").sort_values("ts_ms"))
        nonpos = old_o["oi"] <= 0
        n_drop = int(nonpos.sum())
        if n_drop:
            old_o = old_o[~nonpos]
        old_o.to_parquet(opath, index=False)
        item["oi"] = {
            "rows": int(len(old_o)),
            "added": len(new_o),
            "dropped_nonpositive": n_drop,
            "start_utc": str(pd.to_datetime(old_o["ts_ms"].min(), unit="ms")),
            "end_utc": str(pd.to_datetime(old_o["ts_ms"].max(), unit="ms")),
        }
        summary["symbols"][sym] = item
        print(
            f"{sym}: funding +{item['funding']['added']} -> {item['funding']['rows']} rows "
            f"({item['funding']['end_utc']}); oi +{item['oi']['added']} -> {item['oi']['rows']} "
            f"rows ({item['oi']['end_utc']}), dropped_nonpositive={n_drop}"
        )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
