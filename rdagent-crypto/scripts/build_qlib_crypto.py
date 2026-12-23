#!/usr/bin/env python3
"""CryptoHFTData → Qlib binary（加密标的因子/模型研究的数据底座）。

两种输入：
  --source <dir>   已下载的 CHD hive 目录
                   布局：<exchange>/<YYYY-MM-DD>/<HH>/<SYMBOL>_<datatype>.parquet
  --api            直接调 CryptoHFTData SDK 拉取（少量标的/短区间最省事）

产物：
  <csv_dir>/<SYM>.csv   date,symbol,open,high,low,close,volume,factor
  <qlib_dir>/           Qlib binary（calendars/ features/ instruments/all.txt）
  <symbol_map.csv>      CHD 符号 ↔ Qlib 标的代码 对照表

用法：
  python scripts/build_qlib_crypto.py --api --symbols XYZ:AAPL,BTCUSDT \\
      --start 2025-07-01 --end 2025-08-01 --out $QLIB_CRYPTO_DATA
  python scripts/build_qlib_crypto.py --source $CRYPTOHFTDATA_DATA_DIR --out $QLIB_CRYPTO_DATA
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

QLIB_PIN = "2fb9380b342556ddb50a4b24e4fe8655d548b2b8"
DUMP_BIN_URL = f"https://raw.githubusercontent.com/microsoft/qlib/{QLIB_PIN}/scripts/dump_bin.py"


def env(name: str, default: str = "") -> str:
    return (os.environ.get(name) or default).strip()


def qlib_symbol(chd_symbol: str) -> str:
    """XYZ:AAPL -> XYZ_AAPL（Qlib 标的代码不能带 ':'，Windows 下也不能带）"""
    return chd_symbol.replace(":", "_").replace("/", "_").replace("-", "_").upper()


def trades_to_daily(df, ts_col_candidates=("trade_time", "event_time", "timestamp")):
    """CHD trades -> 日线 OHLCV。价格/数量是十进制字符串，需显式转数值。"""
    import pandas as pd

    ts_col = next((c for c in ts_col_candidates if c in df.columns), None)
    if ts_col is None:
        raise SystemExit(f"找不到时间列，现有列：{list(df.columns)}")
    ts = pd.to_numeric(df[ts_col], errors="coerce")
    # CHD：exchange 时间戳是毫秒(~1.7e12)，received_time 是纳秒(~1.7e18)
    mx = ts.max()
    unit = "ns" if mx > 1e15 else ("ms" if mx > 1e12 else "s")
    dt = pd.to_datetime(ts, unit=unit, utc=True)
    price = pd.to_numeric(df["price"], errors="coerce")
    qty = pd.to_numeric(df["quantity"], errors="coerce")
    tmp = pd.DataFrame({"dt": dt, "price": price, "qty": qty, "symbol": df["symbol"].values}).dropna()
    tmp["day"] = tmp["dt"].dt.strftime("%Y-%m-%d")
    g = tmp.groupby(["symbol", "day"], observed=True)
    out = g.agg(
        open=("price", "first"),
        high=("price", "max"),
        low=("price", "min"),
        close=("price", "last"),
        volume=("qty", "sum"),
    ).reset_index()
    out["factor"] = 1.0
    out = out.rename(columns={"symbol": "symbol", "day": "date"})
    return out[["date", "symbol", "open", "high", "low", "close", "volume", "factor"]]


def load_from_source(source: Path):
    import pandas as pd

    files = sorted(source.rglob("*_trades.parquet"))
    if not files:
        raise SystemExit(f"{source} 下没找到 *_trades.parquet（CHD bulk 目录布局见 --help）")
    frames = []
    for f in files:
        try:
            frames.append(pd.read_parquet(f))
        except Exception as e:  # noqa: BLE001
            print(f"  跳过 {f.name}: {e}")
    if not frames:
        raise SystemExit("没有可读的 parquet")
    return pd.concat(frames, ignore_index=True)


def load_from_api(symbols: list[str], start: str, end: str, exchange: str):
    import cryptohftdata as chd

    frames = []
    for sym in symbols:
        print(f"  拉取 {sym} {start}~{end}")
        df = chd.get_trades(
            symbol=sym,
            exchange=exchange,
            start_date=start,
            end_date=end,
            max_workers=int(env("CHD_MAX_WORKERS", "4")),
        )
        if df is not None and len(df):
            frames.append(df)
    import pandas as pd

    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def write_csvs(daily, csv_dir: Path):
    csv_dir.mkdir(parents=True, exist_ok=True)
    mapping = []
    for sym, grp in daily.groupby("symbol", observed=True):
        code = qlib_symbol(str(sym))
        grp = grp.sort_values("date")
        grp.to_csv(csv_dir / f"{code}.csv", index=False)
        mapping.append({"chd_symbol": sym, "qlib_symbol": code, "rows": len(grp),
                        "start": str(grp["date"].min()), "end": str(grp["date"].max())})
    return mapping


def dump_to_qlib(csv_dir: Path, qlib_dir: Path, tools_dir: Path):
    dump_bin = tools_dir / "dump_bin.py"
    if not dump_bin.exists():
        tools_dir.mkdir(parents=True, exist_ok=True)
        print(f"下载 dump_bin.py -> {dump_bin}")
        urllib.request.urlretrieve(DUMP_BIN_URL, dump_bin)
    qlib_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, str(dump_bin), "dump_all",
        f"--data_path={csv_dir}",
        f"--qlib_dir={qlib_dir}",
        "--date_field_name=date",
        "--symbol_field_name=symbol",
        "--include_fields=open,high,low,close,volume,factor",
        "--max_workers=4",
    ]
    print("执行：", " ".join(cmd))
    subprocess.run(cmd, check=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="CryptoHFTData → Qlib binary")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--source", help="已下载的 CHD hive 目录")
    src.add_argument("--api", action="store_true", help="从 CryptoHFTData API 拉取")
    ap.add_argument("--symbols", default="", help="--api 模式必填，逗号分隔，如 XYZ:AAPL,BTCUSDT")
    ap.add_argument("--start", default=env("CHD_START_DATE", "2025-07-01"))
    ap.add_argument("--end", default=env("CHD_END_DATE", "2025-08-01"))
    ap.add_argument("--exchange", default=env("CRYPTOHFTDATA_EXCHANGE", "hyperliquid_futures"))
    ap.add_argument("--out", default=env("QLIB_CRYPTO_DATA", str(Path.home() / ".qlib/qlib_data/crypto_hft")))
    # 中间产物与构建工具都放运行时目录（本机 ext4），不放仓库所在的网络盘。
    ap.add_argument("--csv-dir", default=env("QLIB_CRYPTO_CSV",
                                              env("RDAGENT_WORK", str(Path.home() / "rdagent-work")) + "/qlib_csv"))
    ap.add_argument("--tools-dir", default=env("RDAGENT_WORK",
                                               env("RDAGENT_ROOT", str(Path.home() / "rdagent-crypto"))) + "/tools")
    ap.add_argument("--skip-dump", action="store_true", help="只出 CSV，不生成 Qlib binary")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.api and not args.symbols:
        raise SystemExit("--api 模式需要 --symbols")

    symbols = [s.strip() for s in args.symbols.split(",") if s.strip()]

    if args.api:
        if args.dry_run:
            print(f"[dry-run] 将从 API 拉 {len(symbols)} 个标的 {args.start}~{args.end} ({args.exchange})")
            return 0
        raw = load_from_api(symbols, args.start, args.end, args.exchange)
    else:
        source = Path(args.source).expanduser()
        if args.dry_run:
            files = sorted(source.rglob("*_trades.parquet"))
            print(f"[dry-run] {source} 下 {len(files)} 个 trades 文件")
            for f in files[:10]:
                print("  ", f)
            return 0
        raw = load_from_source(source)

    if len(raw) == 0:
        raise SystemExit("没有数据")

    daily = trades_to_daily(raw)
    print(f"日线：{len(daily)} 行 / {daily['symbol'].nunique()} 个标的 / "
          f"{daily['date'].min()} ~ {daily['date'].max()}")

    csv_dir = Path(args.csv_dir).expanduser()
    mapping = write_csvs(daily, csv_dir)
    map_path = csv_dir / "symbol_map.csv"
    import csv as _csv
    with open(map_path, "w", newline="", encoding="utf-8") as f:
        w = _csv.DictWriter(f, fieldnames=["chd_symbol", "qlib_symbol", "rows", "start", "end"])
        w.writeheader()
        w.writerows(mapping)
    print(f"CSV → {csv_dir}；对照表 → {map_path}")

    if args.skip_dump:
        print("--skip-dump：跳过 Qlib binary 生成")
        return 0

    qlib_dir = Path(args.out).expanduser()
    dump_to_qlib(csv_dir, qlib_dir, Path(args.tools_dir).expanduser())
    print(f"Qlib binary → {qlib_dir}")
    print("\n下一步：把 provider_uri 指到这个目录，并在 conf.yaml 里把 market 设成你的加密标的池。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
