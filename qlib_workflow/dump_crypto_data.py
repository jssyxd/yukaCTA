#!/usr/bin/env python3
"""Convert our crypto 1h parquet data into qlib's binary dataset format.

qlib's binary ("dump_bin") layout that this script produces:

    <out>/
      calendars/60min.txt          # hourly calendar (bar CLOSE timestamps)
      calendars/60min_future.txt   # same + one sentinel bar (qlib needs calendar[i+1])
      instruments/all.txt          # "<SYMBOL>\t<start>\t<end>"
      features/<symbol>/open.60min.bin
      features/<symbol>/high.60min.bin
      features/<symbol>/low.60min.bin
      features/<symbol>/close.60min.bin
      features/<symbol>/volume.60min.bin
      features/<symbol>/vwap.60min.bin
      features/<symbol>/factor.60min.bin      # 1.0, used by qlib for trade-unit rounding
      features/<symbol>/oi.60min.bin          # optional (open interest)
      features/<symbol>/funding.60min.bin     # optional
      manifest.json

Each ``*.bin`` file is qlib's ``<f4 start_index><f4 value0><f4 value1>...`` layout: the
first float is the *calendar index* of the first row, the remaining floats are the values
(one per calendar slot, NaN where the instrument has no bar).

Frequency note: qlib's ``Freq.parse`` only accepts month/week/day/minute bases, so an
hourly bar is expressed as ``60min`` (count=60, base=min).  There is no ``1h`` in qlib.

Usage
-----
    python qlib_workflow/dump_crypto_data.py \
        --data-dir /home/da/桌面/iflow/yukaCTA/data \
        --out ~/.qlib/qlib_data/crypto_1h

    # deterministic synthetic dataset (smoke test / CI, no network, no real data needed)
    python qlib_workflow/dump_crypto_data.py --make-fixture --out /tmp/qlib_fixture

The script is re-runnable: it overwrites the output directory content deterministically.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import timedelta
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

# qlib frequency name for a 60-minute bar (qlib has no "1h")
FREQ = "60min"

# fields written for every instrument
BASE_FIELDS = ["open", "high", "low", "close", "volume", "vwap", "factor"]
OPTIONAL_FIELDS = ["oi", "funding"]

# column aliases accepted in the source parquet files
COLUMN_ALIASES = {
    "open": ["open", "o"],
    "high": ["high", "h"],
    "low": ["low", "l"],
    "close": ["close", "c"],
    "volume": ["volume", "vol", "v"],
    "oi": ["oi", "open_interest", "openinterest"],
    "funding": ["funding", "funding_rate"],
}

# timestamp column aliases (ms epoch)
TS_COLUMNS = ["open_ms", "close_ms", "timestamp_ms", "time_ms", "ts_ms"]


def log(msg: str) -> None:
    print(f"[dump_crypto_data] {msg}", flush=True)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------- #
# source loading
# --------------------------------------------------------------------------- #
def find_source_files(data_dir: Path, symbols: Optional[List[str]]) -> List[Path]:
    """Locate the per-symbol parquet files written by the data worker.

    Expected layout (data worker): ``<data_dir>/<SYMBOL>/1h.parquet``.
    Anything matching ``<data_dir>/<SYMBOL>/*.parquet`` is accepted as well.
    """
    if not data_dir.exists():
        return []
    files: List[Path] = []
    sym_dirs = sorted(
        p
        for p in data_dir.iterdir()
        if p.is_dir() and not p.name.startswith("_") and p.name not in ("crosscheck",)
    )
    for d in sym_dirs:
        if symbols and d.name not in symbols:
            continue
        pq = sorted(d.glob("*.parquet"))
        if not pq:
            continue
        # prefer the canonical 1h file
        preferred = [p for p in pq if p.stem in ("1h", "1hour", "hourly")]
        files.extend(preferred if preferred else pq[:1])
    return files


def _pick_column(df: pd.DataFrame, field: str) -> Optional[pd.Series]:
    for name in COLUMN_ALIASES.get(field, [field]):
        if name in df.columns:
            return df[name]
    return None


def load_symbol_frame(path: Path, convention: str = "close") -> pd.DataFrame:
    """Load one symbol's parquet into a canonical frame indexed by bar-close timestamp."""
    df = pd.read_parquet(path)
    if isinstance(df, pd.Series):
        df = df.to_frame()

    # --- index -------------------------------------------------------------
    idx = None
    if isinstance(df.index, pd.DatetimeIndex):
        idx = df.index
    else:
        for name in TS_COLUMNS:
            if name in df.columns:
                unit = "ms" if name.endswith("_ms") else "s"
                idx = pd.to_datetime(df[name], unit=unit, utc=True).tz_convert(None)
                break
    if idx is None:
        raise ValueError(f"{path}: no datetime index and no known timestamp column")
    df = df.copy()
    df.index = pd.DatetimeIndex(idx)
    if df.index.tz is not None:
        df.index = df.index.tz_convert(None)  # naive UTC, like qlib's calendar
    df.index.name = "datetime"

    if convention == "open":
        # the source indexes bars by their OPEN boundary -> shift to close boundary
        df.index = df.index + pd.Timedelta(hours=1)

    # --- closed bars only --------------------------------------------------
    # The index is the bar CLOSE time.  A close time in the future is a bar
    # that has not finished yet; writing it into the qlib calendar would put
    # a trade in the dataset that the market never produced.
    df = df[df.index <= pd.Timestamp.utcnow().tz_localize(None)]

    # --- columns -----------------------------------------------------------
    out = pd.DataFrame(index=df.index)
    for field in BASE_FIELDS + OPTIONAL_FIELDS:
        col = _pick_column(df, field)
        if col is None:
            continue
        out[field] = pd.to_numeric(col, errors="coerce").to_numpy()
    if "close" not in out.columns:
        raise ValueError(f"{path}: no close column found (have {list(df.columns)})")
    if "open" not in out.columns:
        out["open"] = out["close"]
    if "high" not in out.columns:
        out["high"] = out[["open", "close"]].max(axis=1)
    if "low" not in out.columns:
        out["low"] = out[["open", "close"]].min(axis=1)
    if "volume" not in out.columns:
        out["volume"] = 0.0
    if "vwap" not in out.columns:
        out["vwap"] = (out["high"] + out["low"] + out["close"]) / 3.0
    out["factor"] = 1.0

    out = out[~out.index.duplicated(keep="last")].sort_index()
    return out


def make_fixture(out: Path, symbols: List[str], bars: int, seed: int, start: str) -> Dict[str, pd.DataFrame]:
    """Deterministic synthetic 1h data.

    Volume is scaled so that the bar notional is orders of magnitude larger than any
    sane account size: qlib's ``impact_cost`` is quadratic in the order's share of the
    bar volume, and a tiny synthetic volume makes every order unfundable.
    """
    rng = np.random.default_rng(seed)
    cal = pd.date_range(pd.Timestamp(start), periods=bars, freq="h")
    frames: Dict[str, pd.DataFrame] = {}
    for i, sym in enumerate(symbols):
        drift = 0.0002
        vol = 0.004
        r = rng.normal(drift, vol, bars)
        close = 20000.0 * (1 + 0.3 * i) * np.exp(np.cumsum(r))
        open_ = np.concatenate([[close[0]], close[:-1]])
        high = np.maximum(open_, close) * (1 + abs(rng.normal(0, 0.0005, bars)))
        low = np.minimum(open_, close) * (1 - abs(rng.normal(0, 0.0005, bars)))
        # ~ 50M USD notional per bar
        base_volume = 2_500.0 * (1 + 0.5 * i)
        volume = base_volume * np.exp(rng.normal(0, 0.3, bars))
        frames[sym] = pd.DataFrame(
            {
                "open": open_,
                "high": high,
                "low": low,
                "close": close,
                "volume": volume,
                "vwap": (high + low + close) / 3.0,
                "factor": np.ones(bars),
            },
            index=cal,
        )
        frames[sym].index.name = "datetime"
    return frames


# --------------------------------------------------------------------------- #
# writing
# --------------------------------------------------------------------------- #
def write_bin(path: Path, values: np.ndarray, start_index: int) -> None:
    """qlib binary feature file: <f4 start_index><f4 v0><f4 v1>..."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(values, dtype="<f")
    if arr.size == 0:
        arr = np.array([np.nan], dtype="<f")
    with path.open("wb") as f:
        np.hstack([np.float32(start_index), arr]).astype("<f").tofile(f)


def write_calendar(path: Path, times: List[pd.Timestamp]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for t in times:
            f.write(t.strftime("%Y-%m-%d %H:%M:%S") + "\n")


def dump(
    frames: Dict[str, pd.DataFrame],
    out: Path,
    sources: Optional[Dict[str, str]] = None,
) -> Dict:
    out.mkdir(parents=True, exist_ok=True)

    # ---- calendar: union of all bar timestamps -----------------------------
    all_ts = sorted(set().union(*[set(f.index) for f in frames.values()]))
    calendar = pd.DatetimeIndex(all_ts)
    pos = {t: i for i, t in enumerate(calendar)}

    write_calendar(out / "calendars" / f"{FREQ}.txt", list(calendar))
    # qlib's TradeCalendarManager needs calendar[i+1] to close the last step
    future = list(calendar) + [calendar[-1] + pd.Timedelta(hours=1)]
    write_calendar(out / "calendars" / f"{FREQ}_future.txt", future)

    # ---- instruments ------------------------------------------------------
    inst_lines = []
    for sym in sorted(frames):
        f = frames[sym]
        if len(f) == 0:
            continue
        inst_lines.append(
            f"{sym}\t{f.index[0].strftime('%Y-%m-%d %H:%M:%S')}\t{f.index[-1].strftime('%Y-%m-%d %H:%M:%S')}"
        )
    (out / "instruments").mkdir(parents=True, exist_ok=True)
    (out / "instruments" / "all.txt").write_text("\n".join(inst_lines) + "\n")

    # ---- feature binaries --------------------------------------------------
    manifest_symbols = {}
    for sym in sorted(frames):
        f = frames[sym]
        fields = [c for c in BASE_FIELDS + OPTIONAL_FIELDS if c in f.columns]
        start_index = pos[f.index[0]]
        # one row per calendar slot from the symbol's first bar to the end of the calendar
        n = len(calendar) - start_index
        manifest_symbols[sym] = {
            "rows": int(len(f)),
            "start": str(f.index[0]),
            "end": str(f.index[-1]),
            "start_index": int(start_index),
            "fields": fields,
            "source": (sources or {}).get(sym, "synthetic-fixture"),
        }
        for field in fields:
            values = np.full(n, np.nan, dtype=np.float64)
            # align the symbol's rows onto the calendar slots
            slots = np.array([pos[t] for t in f.index], dtype=np.int64) - start_index
            values[slots] = f[field].to_numpy(dtype=np.float64)
            write_bin(out / "features" / sym.lower() / f"{field}.{FREQ}.bin", values, start_index)

    manifest = {
        "format": "qlib-binary",
        "freq": FREQ,
        "calendar": {
            "start": str(calendar[0]),
            "end": str(calendar[-1]),
            "bars": int(len(calendar)),
            "future_bars": int(len(future) - len(calendar)),
        },
        "symbols": manifest_symbols,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    return manifest


# --------------------------------------------------------------------------- #
def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="/home/da/桌面/iflow/yukaCTA/data",
                    help="directory with the shared parquet data (default: the repo's data/)")
    ap.add_argument("--out", default=os.path.expanduser("~/.qlib/qlib_data/crypto_1h"),
                    help="output qlib dataset directory")
    ap.add_argument("--symbols", default="", help="comma separated symbol filter (default: all found)")
    ap.add_argument("--timestamp-convention", choices=["close", "open"], default="close",
                    help="whether the source indexes bars by their open or close boundary")
    ap.add_argument("--make-fixture", action="store_true",
                    help="build a deterministic synthetic dataset instead of reading parquet")
    ap.add_argument("--fixture-symbols", default="BTCUSDT,ETHUSDT")
    ap.add_argument("--fixture-bars", type=int, default=2000)
    ap.add_argument("--fixture-seed", type=int, default=20261212)
    ap.add_argument("--fixture-start", default="2025-07-01")
    ap.add_argument("--clean", action="store_true", help="remove the output dir before dumping")
    args = ap.parse_args(argv)

    out = Path(args.out).expanduser()

    if args.make_fixture:
        symbols = [s.strip() for s in args.fixture_symbols.split(",") if s.strip()]
        log(f"building FIXTURE dataset: {symbols} x {args.fixture_bars} bars -> {out}")
        frames = make_fixture(out, symbols, args.fixture_bars, args.fixture_seed, args.fixture_start)
        sources = {s: "synthetic-fixture" for s in symbols}
    else:
        data_dir = Path(args.data_dir).expanduser()
        symbols = [s.strip() for s in args.symbols.split(",") if s.strip()]
        files = find_source_files(data_dir, symbols or None)
        if not files:
            log(f"ERROR: no parquet found under {data_dir}")
            log("       the data worker has not written data yet (expected <data_dir>/<SYM>/1h.parquet).")
            log("       Use --make-fixture to build a synthetic dataset for smoke tests.")
            return 2
        frames, sources = {}, {}
        for path in files:
            sym = path.parent.name
            try:
                frames[sym] = load_symbol_frame(path, convention=args.timestamp_convention)
            except Exception as exc:  # noqa: BLE001 - report and continue with the rest
                log(f"  skip {sym}: {exc}")
                continue
            sources[sym] = str(path)
            log(f"  {sym}: {len(frames[sym])} bars  {frames[sym].index[0]} .. {frames[sym].index[-1]}")
        if not frames:
            log("ERROR: no usable symbol frames")
            return 2

    if args.clean and out.exists():
        import shutil

        shutil.rmtree(out)
    manifest = dump(frames, out, sources=sources)
    log(f"wrote {len(manifest['symbols'])} symbols, {manifest['calendar']['bars']} hourly bars -> {out}")
    log(f"calendar: {manifest['calendar']['start']} .. {manifest['calendar']['end']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
