#!/usr/bin/env python3
"""Verify the Wave 3 Bybit governed-lake data contract (1h and 4h).

Checks each symbol's 1h/4h governed parquet files (row count, UTC range, bar
grid, OHLC invariants), verifies 4h bars equal a 1h roll-up, and checks the
Bybit funding/OI side files. Exits non-zero on any violation.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
from yuka.data import resolve_aux_dir, resolve_lake_dir  # noqa: E402

SYMBOLS = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT"]
TIMEFRAMES = {"1h": 3600_000, "4h": 14400_000}


def _check_bar_frame(df: pd.DataFrame, step_ms: int, label: str, failures: list[str]) -> dict:
    ts = pd.to_numeric(df["timestamp"], errors="raise").astype("int64")
    diffs = ts.diff().dropna()
    entry = {
        "rows": int(len(df)),
        "first_open_utc": str(pd.to_datetime(int(ts.min()), unit="ms", utc=True)),
        "last_open_utc": str(pd.to_datetime(int(ts.max()), unit="ms", utc=True)),
        "last_complete_close_utc": str(
            pd.to_datetime(int(ts.max()) + step_ms, unit="ms", utc=True)
        ),
        "monotonic": bool(ts.is_monotonic_increasing),
        "duplicates": int(ts.duplicated().sum()),
        "gaps": int((diffs != step_ms).sum()),
        "ohlc_valid": bool(
            (df["high"] >= df[["open", "close"]].max(axis=1)).all()
            and (df["low"] <= df[["open", "close"]].min(axis=1)).all()
            and (df[["open", "high", "low", "close"]] > 0).all().all()
            and (df["volume"] >= 0).all()
        ),
    }
    expected = int((int(ts.max()) - int(ts.min())) // step_ms) + 1 if len(df) else 0
    entry["expected_grid_rows"] = expected
    if entry["rows"] != expected:
        failures.append(f"{label}: rows {entry['rows']} != grid {expected}")
    if not entry["monotonic"] or entry["duplicates"] or entry["gaps"] or not entry["ohlc_valid"]:
        failures.append(f"{label}: integrity failure {entry}")
    return entry


def _check_4h_rollup(df1h: pd.DataFrame, df4h: pd.DataFrame, symbol: str, failures: list[str]) -> dict:
    left = df1h.copy()
    left["bucket"] = (left["timestamp"].astype("int64") // 14400_000) * 14400_000
    agg = left.groupby("bucket").agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        volume=("volume", "sum"),
        n=("timestamp", "size"),
    )
    agg = agg[agg["n"] == 4]  # only complete 4h windows
    right = df4h.set_index("timestamp")
    joined = agg.join(right[["open", "high", "low", "close", "volume"]],
                      rsuffix="_4h", how="inner")
    bad = 0
    for col in ("open", "high", "low", "close"):
        bad += int((joined[col] != joined[f"{col}_4h"]).sum())
    if bad:
        failures.append(f"{symbol}: 4h OHLC roll-up mismatch on {bad} field(s)")
    # Native 4h volume can differ slightly from the sum of early 1h bars due
    # to exchange-side rounding (observed max ~0.28%); OHLC must be exact.
    rel = ((joined["volume"] - joined["volume_4h"]).abs()
           / joined["volume_4h"].abs().clip(lower=1e-12))
    vol_bad = rel > 0.005
    vol_bad_count = int(vol_bad.sum())
    if vol_bad_count:
        failures.append(f"{symbol}: 4h volume roll-up differs >0.5% on {vol_bad_count} bar(s)")
    return {
        "overlap_bars": int(len(joined)),
        "ohlc_mismatch_fields": bad,
        "volume_max_rel_diff": float(rel.max()) if len(rel) else 0.0,
        "volume_mismatch_over_0.5pct": vol_bad_count,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lake-dir", default=resolve_lake_dir())
    ap.add_argument("--aux-dir", default=resolve_aux_dir())
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    lake = Path(args.lake_dir)
    aux = Path(args.aux_dir)
    failures: list[str] = []
    report: dict = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "lake_dir": str(lake),
        "aux_dir": str(aux),
        "symbols": {},
    }
    for sym in SYMBOLS:
        entry: dict = {}
        frames: dict[str, pd.DataFrame] = {}
        for tf, step in TIMEFRAMES.items():
            path = lake / sym / tf / f"{sym}_{tf}.parquet"
            if not path.exists():
                failures.append(f"{sym}/{tf}: missing {path}")
                continue
            df = pd.read_parquet(path)
            frames[tf] = df
            entry[tf] = {"path": str(path), **_check_bar_frame(df, step, f"{sym}/{tf}", failures)}
        if "1h" in frames and "4h" in frames:
            entry["rollup_1h_to_4h"] = _check_4h_rollup(frames["1h"], frames["4h"], sym, failures)

        fpath = aux / f"bybit_{sym}_funding.parquet"
        opath = aux / f"bybit_{sym}_oi_1h.parquet"
        if fpath.exists():
            f = pd.read_parquet(fpath)
            fms = pd.to_numeric(f["funding_ms"], errors="raise").astype("int64")
            iv = (pd.to_datetime(fms.sort_values(), unit="ms", utc=True).diff().dropna()
                  .dt.total_seconds().div(3600).value_counts().head(6).to_dict())
            entry["funding"] = {
                "rows": int(len(f)),
                "last_utc": str(pd.to_datetime(int(fms.max()), unit="ms", utc=True)),
                "interval_hours": {str(k): int(v) for k, v in iv.items()},
            }
        else:
            failures.append(f"{sym}: missing funding file {fpath}")
        if opath.exists():
            o = pd.read_parquet(opath)
            oms = pd.to_numeric(o["ts_ms"], errors="raise").astype("int64")
            nonpositive = int((pd.to_numeric(o["oi"], errors="coerce") <= 0).sum())
            entry["oi"] = {
                "rows": int(len(o)),
                "last_utc": str(pd.to_datetime(int(oms.max()), unit="ms", utc=True)),
                "nonpositive": nonpositive,
            }
            if nonpositive:
                failures.append(f"{sym}: {nonpositive} non-positive OI row(s)")
        else:
            failures.append(f"{sym}: missing OI file {opath}")
        report["symbols"][sym] = entry
    report["failures"] = failures
    text = json.dumps(report, indent=2)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    print(text)
    if failures:
        print(f"\nDATA CONTRACT FAILED ({len(failures)} issue(s))", file=sys.stderr)
        return 1
    print("\nDATA CONTRACT PASS (1h + 4h)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
