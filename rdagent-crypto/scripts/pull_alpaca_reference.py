#!/usr/bin/env python3
"""拉取 Alpaca TradFi 现货日线，作为 HIP-3 永续（XYZ:*）的参考基准。

产出与 Qlib 兼容的 CSV（date,symbol,open,high,low,close,volume,factor,…），
写进与 CryptoHFTData 同一个 CSV 目录 → 下一次 build_qlib_crypto 会把它们
一起 dump 成 Qlib 二进制库。这样同一张日历上同时存在：

    XYZ_AAPL   ← HIP-3 永续（来自 CryptoHFTData）
    AAPL       ← 真股票现货（来自 Alpaca，feed=sip）

基差因子 = ret(XYZ_AAPL) - ret(AAPL) 就能直接在 Qlib 里算。

用法：
    bash scripts/env.sh python scripts/pull_alpaca_reference.py
    bash scripts/env.sh python scripts/pull_alpaca_reference.py --symbols AAPL,NVDA --start 2024-01-01
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

BASE = "https://data.alpaca.markets"


def env(name: str, default: str = "") -> str:
    v = (os.environ.get(name) or "").strip()
    return v or default


def parse_map(raw: str) -> dict[str, list[str]]:
    """'XYZ:AAPL=AAPL,XYZ:NVDA=NVDA' -> {'AAPL': ['XYZ:AAPL'], ...}（反向：现货 → 永续列表）"""
    out: dict[str, list[str]] = {}
    for item in raw.split(","):
        if "=" not in item:
            continue
        perp, spot = (x.strip() for x in item.split("=", 1))
        if spot:
            out.setdefault(spot, []).append(perp)
    return out


def fetch_bars(symbol: str, start: str, end: str, timeframe: str, feed: str,
               adjustment: str, limit: int, max_calls: int = 60) -> list[dict]:
    key, secret = env("ALPACA_API_KEY"), env("ALPACA_API_SECRET")
    if not key or not secret:
        raise SystemExit("缺少 ALPACA_API_KEY / ALPACA_API_SECRET（见 env/24-data-alpaca.env 与 env/90-local.env）")

    headers = {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret}
    rows: list[dict] = []
    token = None
    for _ in range(max_calls):
        params = {"symbols": symbol, "timeframe": timeframe, "start": start, "end": end,
                  "limit": limit, "feed": feed, "adjustment": adjustment, "sort": "asc"}
        if token:
            params["page_token"] = token
        url = f"{BASE}/v2/stocks/bars?" + urllib.parse.urlencode(params)
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=45) as r:
                data = json.loads(r.read().decode("utf-8", "ignore"))
        except urllib.error.HTTPError as e:
            body = e.read(200).decode("utf-8", "ignore")
            print(f"  ! {symbol} HTTP {e.code} {body[:120]}")
            break
        for sym, bars in (data.get("bars") or {}).items():
            for b in bars:
                rows.append({
                    "date": b["t"][:10],
                    "symbol": sym,
                    "open": b["o"], "high": b["h"], "low": b["l"], "close": b["c"],
                    "volume": b["v"], "factor": 1.0,
                    "vwap": b.get("vw"), "trades": b.get("n"),
                })
        token = data.get("next_page_token")
        if not token:
            break
        time.sleep(0.25)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", default="", help="现货代码，逗号分隔；默认用 ALPACA_SYMBOL_MAP 的全部")
    ap.add_argument("--start", default=env("ALPACA_HISTORY_START", "2016-01-01"))
    ap.add_argument("--end", default=time.strftime("%Y-%m-%d"))
    ap.add_argument("--timeframe", default=env("ALPACA_TIMEFRAME", "1Day"))
    ap.add_argument("--feed", default=env("ALPACA_FEED", "sip"))
    ap.add_argument("--adjustment", default=env("ALPACA_ADJUSTMENT", "raw"))
    ap.add_argument("--out", default=env("QLIB_CRYPTO_CSV", str(Path.home() / "rdagent-crypto/qlib_csv")),
                    help="CSV 目录（默认与 CHD 同一个，这样一次 dump 同时含永续与现货）")
    args = ap.parse_args()

    mapping = parse_map(env("ALPACA_SYMBOL_MAP"))
    if args.symbols:
        spots = [s.strip() for s in args.symbols.split(",") if s.strip()]
    else:
        spots = sorted(mapping)
    if not spots:
        raise SystemExit("没有可拉取的标的（检查 ALPACA_SYMBOL_MAP）")

    out_dir = Path(args.out).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    limit = int(env("ALPACA_MAX_LIMIT", "10000"))

    total = 0
    for sym in spots:
        rows = fetch_bars(sym, args.start, args.end, args.timeframe, args.feed, args.adjustment, limit)
        if not rows:
            print(f"  [skip] {sym}: 无数据")
            continue
        import csv as _csv
        with open(out_dir / f"{sym}.csv", "w", newline="", encoding="utf-8") as f:
            w = _csv.DictWriter(f, fieldnames=["date", "symbol", "open", "high", "low", "close",
                                              "volume", "factor", "vwap", "trades"])
            w.writeheader()
            w.writerows(rows)
        total += len(rows)
        print(f"  [ok] {sym:<6} {len(rows):>5} 根  {rows[0]['date']} ~ {rows[-1]['date']}"
              f"   对应永续: {','.join(mapping.get(sym, [])) or '(无)'}")

    # 映射表：现货 ↔ 永续
    with open(out_dir / "alpaca_symbol_map.csv", "w", newline="", encoding="utf-8") as f:
        import csv as _csv
        w = _csv.writer(f)
        w.writerow(["alpaca_spot", "hip3_perp"])
        for spot, perps in sorted(mapping.items()):
            for p in perps:
                w.writerow([spot, p])

    print(f"\n共 {total} 行 → {out_dir}")
    print("下一步：bash scripts/env.sh python scripts/build_qlib_crypto.py "
          "--source <chd_dir> --out $QLIB_CRYPTO_DATA   # 会把两边一起 dump 成 Qlib 库")
    return 0


if __name__ == "__main__":
    sys.exit(main())
