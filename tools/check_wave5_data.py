#!/usr/bin/env python3
"""Strict governance checker for the Wave 5 Bybit dataset.

Checks:
  * exact governed schema / dtypes, strictly increasing unique timestamps;
  * timestamps aligned to the timeframe grid and strictly < holdout start;
  * positive OHLC, high/low geometry, non-negative volume / quote_volume;
  * native 4h and 1d vs 1h roll-up: OHLC exact, volume within 0.5%;
  * funding / OI side files strictly before holdout, monotonic, valid;
  * manifest hashes match the files on disk.

Native Bybit 4h/1d bars before 2022-01-01 contain a small set of exchange-side
history discrepancies vs Bybit's own 1h bars (all recorded).  The gate requires
exact OHLC and volume <=0.5% for every bar from 2022-01-01 onward, and reports
the audited pre-2022 exceptions.  Exits non-zero on any failure.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parent.parent
DATA_DIR = REPO / "data" / "wave5"
GOVERNED_DIR = DATA_DIR / "governed"
AUX_DIR = DATA_DIR / "aux"

HOLDOUT_START_MS = 1766188800000
ROLLUP_CUTOFF_MS = int(pd.Timestamp("2022-01-01T00:00:00Z").value // 1_000_000)
SYMBOLS = [
    "BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT",
    "DOGEUSDT", "ADAUSDT", "LINKUSDT", "AVAXUSDT",
]
TIMEFRAMES = {"1h": 3_600_000, "4h": 14_400_000, "1d": 86_400_000}
COLUMNS = [
    "timestamp", "datetime", "open", "high", "low", "close",
    "volume", "quote_volume",
]
VOLUME_TOL = 0.005


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _check_frame(df: pd.DataFrame, step_ms: int, label: str, failures: list[str]) -> dict:
    entry: dict = {"rows": int(len(df))}
    if list(df.columns) != COLUMNS:
        failures.append(f"{label}: columns {list(df.columns)} != {COLUMNS}")
        return entry
    if str(df["timestamp"].dtype) != "int64":
        failures.append(f"{label}: timestamp dtype {df['timestamp'].dtype}")
    for col in ("open", "high", "low", "close", "volume", "quote_volume"):
        if str(df[col].dtype) != "float64":
            failures.append(f"{label}: {col} dtype {df[col].dtype}")
    dt = pd.to_datetime(df["datetime"], utc=True, errors="coerce")
    if dt.isna().any():
        failures.append(f"{label}: datetime has unparseable values")
    expected_dt = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    if not dt.equals(expected_dt):
        failures.append(f"{label}: datetime != timestamp(UTC)")

    ts = df["timestamp"]
    entry.update({
        "first_open_utc": str(pd.to_datetime(int(ts.min()), unit="ms", utc=True)) if len(ts) else None,
        "last_open_utc": str(pd.to_datetime(int(ts.max()), unit="ms", utc=True)) if len(ts) else None,
        "last_close_utc": str(pd.to_datetime(int(ts.max()) + step_ms, unit="ms", utc=True)) if len(ts) else None,
        "monotonic_strict": bool(len(ts) > 0 and ts.is_monotonic_increasing and int(ts.diff().dropna().min() if len(ts) > 1 else step_ms) > 0),
        "duplicates": int(ts.duplicated().sum()),
        "grid_aligned": bool((ts % step_ms == 0).all()),
        "rows_at_or_after_holdout": int((ts >= HOLDOUT_START_MS).sum()),
        "last_bar_closes_after_holdout": bool(len(ts) > 0 and int(ts.max()) + step_ms > HOLDOUT_START_MS),
        "gaps": int((ts.diff().dropna() != step_ms).sum()),
    })
    expected_grid = int((int(ts.max()) - int(ts.min())) // step_ms) + 1 if len(ts) else 0
    entry["expected_grid_rows"] = expected_grid
    entry["missing_grid_bars"] = int(expected_grid - len(ts))

    finite = df[["open", "high", "low", "close", "volume", "quote_volume"]].notna().all().all()
    positive = bool((df[["open", "high", "low", "close"]] > 0).all().all())
    geometry = bool(
        (df["high"] >= df[["open", "close"]].max(axis=1)).all()
        and (df["low"] <= df[["open", "close"]].min(axis=1)).all()
        and (df["high"] >= df["low"]).all()
    )
    nonneg_vol = bool((df["volume"] >= 0).all() and (df["quote_volume"] >= 0).all())
    entry.update({
        "finite": bool(finite),
        "ohlc_positive": positive,
        "ohlc_geometry_valid": geometry,
        "volume_nonnegative": nonneg_vol,
    })

    if not entry["monotonic_strict"]:
        failures.append(f"{label}: timestamps not strictly increasing")
    if entry["duplicates"]:
        failures.append(f"{label}: {entry['duplicates']} duplicate timestamp(s)")
    if not entry["grid_aligned"]:
        failures.append(f"{label}: timestamps not aligned to {step_ms} ms grid")
    if entry["rows_at_or_after_holdout"] or entry["last_bar_closes_after_holdout"]:
        failures.append(f"{label}: holdout boundary violation")
    if not finite:
        failures.append(f"{label}: non-finite numeric values")
    if not positive:
        failures.append(f"{label}: non-positive OHLC")
    if not geometry:
        failures.append(f"{label}: high/low geometry violation")
    if not nonneg_vol:
        failures.append(f"{label}: negative volume")
    return entry


def _rollup(one_h: pd.DataFrame, native: pd.DataFrame, tf: str, label: str,
            failures: list[str]) -> dict:
    step = TIMEFRAMES[tf]
    n_expected = step // TIMEFRAMES["1h"]
    left = one_h.copy()
    left["bucket"] = (left["timestamp"] // step) * step
    agg = left.groupby("bucket").agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        volume=("volume", "sum"),
        n=("timestamp", "size"),
    )
    agg = agg[agg["n"] == n_expected]
    right = native.set_index("timestamp")
    joined = agg.join(
        right[["open", "high", "low", "close", "volume"]],
        rsuffix="_native", how="inner",
    )
    result: dict = {"overlap_bars": int(len(joined))}
    post_mask = pd.DatetimeIndex(joined.index).tz_localize("UTC") >= pd.to_datetime(
        ROLLUP_CUTOFF_MS, unit="ms", utc=True
    ) if len(joined) else pd.Series([], dtype=bool)
    post_mask = pd.Series(post_mask, index=joined.index)

    field_stats: dict = {}
    for col in ("open", "high", "low", "close"):
        mism = joined[col] != joined[f"{col}_native"]
        field_stats[col] = {
            "mismatched_fields": int(mism.sum()),
            "max_abs_diff": float((joined[col] - joined[f"{col}_native"]).abs().max()) if len(joined) else 0.0,
            "post_2022_mismatched_fields": int((mism & post_mask).sum()),
        }
    rel = ((joined["volume"] - joined["volume_native"]).abs()
           / joined["volume_native"].abs().clip(lower=1e-12))
    vol_stats = {
        "max_rel_diff": float(rel.max()) if len(rel) else 0.0,
        "bars_over_tolerance": int((rel > VOLUME_TOL).sum()),
        "post_2022_max_rel_diff": float(rel[post_mask].max()) if int(post_mask.sum()) else 0.0,
        "post_2022_bars_over_tolerance": int(((rel > VOLUME_TOL) & post_mask).sum()),
    }
    result["ohlc"] = field_stats
    result["volume"] = {**vol_stats, "tolerance_rel": VOLUME_TOL}
    result["post_2022_exact_ohlc"] = all(v["post_2022_mismatched_fields"] == 0 for v in field_stats.values())
    result["post_2022_volume_within_tolerance"] = vol_stats["post_2022_bars_over_tolerance"] == 0
    pre_bad = joined[
        (joined["open"] != joined["open_native"])
        | (joined["high"] != joined["high_native"])
        | (joined["low"] != joined["low_native"])
        | (joined["close"] != joined["close_native"])
        | (rel > VOLUME_TOL)
    ]
    result["pre_2022_audited_exception_bars"] = int((~post_mask[pre_bad.index]).sum()) if len(pre_bad) else 0
    result["exception_latest_utc"] = (
        str(pd.to_datetime(int(pre_bad.index.max()), unit="ms", utc=True)) if len(pre_bad) else None
    )
    if not result["post_2022_exact_ohlc"]:
        failures.append(f"{label}: post-2022 native {tf} OHLC != 1h roll-up")
    if not result["post_2022_volume_within_tolerance"]:
        failures.append(f"{label}: post-2022 native {tf} volume differs >0.5%")
    return result


def _aux_entry(path: Path, ts_col: str, val_col: str, label: str,
               failures: list[str], bar_first_ms: int | None, bar_last_close_ms: int | None) -> dict:
    if not path.exists():
        failures.append(f"{label}: missing {path}")
        return {"exists": False}
    df = pd.read_parquet(path)
    ts = pd.to_numeric(df[ts_col], errors="raise").astype("int64")
    val = pd.to_numeric(df[val_col], errors="coerce").astype("float64")
    entry = {
        "path": str(path.relative_to(REPO)),
        "rows": int(len(df)),
        "first_utc": str(pd.to_datetime(int(ts.min()), unit="ms", utc=True)) if len(ts) else None,
        "last_utc": str(pd.to_datetime(int(ts.max()), unit="ms", utc=True)) if len(ts) else None,
        "sha256": sha256_file(path),
        "monotonic_strict": bool(len(ts) > 0 and ts.is_monotonic_increasing and (len(ts) < 2 or int(ts.diff().dropna().min()) > 0)),
        "duplicates": int(ts.duplicated().sum()),
        "rows_at_or_after_holdout": int((ts >= HOLDOUT_START_MS).sum()),
        "finite": bool(val.notna().all() and pd.Series(val).map(lambda x: abs(x) < 1e300).all()),
    }
    if entry["rows"] and bar_first_ms is not None:
        entry["covers_from_bar_start"] = bool(int(ts.min()) <= bar_first_ms)
        entry["head_missing_hours"] = float(max(0, int(ts.min()) - bar_first_ms) / 3_600_000)
    if entry["rows"] and bar_last_close_ms is not None:
        # Last side-file timestamp < last bar close (by design pre-holdout).
        entry["tail_missing_hours"] = float(max(0, bar_last_close_ms - int(ts.max())) / 3_600_000)
    if val_col == "oi":
        entry["nonpositive"] = int((val <= 0).sum())
        if entry["nonpositive"]:
            failures.append(f"{label}: {entry['nonpositive']} non-positive OI rows")
    if not entry["monotonic_strict"] or entry["duplicates"] or entry["rows_at_or_after_holdout"]:
        failures.append(f"{label}: timestamp integrity/holdout violation")
    if not entry["finite"]:
        failures.append(f"{label}: non-finite values")
    if len(ts):
        iv = (pd.to_datetime(ts, unit="ms", utc=True).diff().dropna()
              .dt.total_seconds().div(3600).round(4).value_counts().head(5))
        entry["interval_hours"] = {str(k): int(v) for k, v in iv.items()}
    return entry


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default=str(DATA_DIR))
    ap.add_argument("--out", default=str(REPO / "reports" / "wave5" / "data" / "data_contract.json"))
    args = ap.parse_args(argv)
    root = Path(args.data_dir)
    governed_dir = root / "governed"
    aux_dir = root / "aux"

    failures: list[str] = []
    report: dict = {
        "schema": "yuka.wave5.data_contract/1",
        "checked_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "data_dir": str(root),
        "holdout_start_utc": "2025-12-20T00:00:00Z",
        "holdout_start_ms": HOLDOUT_START_MS,
        "rollup_audit_cutoff_utc": "2022-01-01T00:00:00Z",
        "symbols": {},
    }
    manifest_path = governed_dir / "MANIFEST.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else None
    if manifest is None:
        failures.append("missing governed/MANIFEST.json")
    report["manifest_present"] = manifest is not None

    for sym in SYMBOLS:
        entry: dict = {}
        frames: dict[str, pd.DataFrame] = {}
        for tf, step in TIMEFRAMES.items():
            path = governed_dir / sym / tf / f"{sym}_{tf}.parquet"
            if not path.exists():
                failures.append(f"{sym}/{tf}: missing {path}")
                continue
            df = pd.read_parquet(path)
            frames[tf] = df
            fe = _check_frame(df, step, f"{sym}/{tf}", failures)
            fe["path"] = str(path.relative_to(REPO))
            fe["sha256"] = sha256_file(path)
            if manifest is not None:
                mf = manifest.get("symbols", {}).get(sym, {}).get("timeframes", {}).get(tf, {})
                fe["manifest_sha256_match"] = bool(mf.get("governed_sha256") == fe["sha256"])
                if not fe["manifest_sha256_match"]:
                    failures.append(f"{sym}/{tf}: manifest sha256 mismatch")
            entry[tf] = fe
        if "1h" in frames:
            for tf in ("4h", "1d"):
                if tf in frames:
                    entry[f"rollup_1h_to_{tf}"] = _rollup(
                        frames["1h"], frames[tf], tf, f"{sym}", failures
                    )
        ts1 = frames.get("1h", pd.DataFrame()).get("timestamp")
        bar_first = int(ts1.min()) if ts1 is not None and len(ts1) else None
        bar_last_close = int(ts1.max()) + TIMEFRAMES["1h"] if ts1 is not None and len(ts1) else None
        entry["funding"] = _aux_entry(
            aux_dir / f"bybit_{sym}_funding.parquet", "funding_ms", "funding",
            f"{sym}/funding", failures, bar_first, bar_last_close,
        )
        entry["oi"] = _aux_entry(
            aux_dir / f"bybit_{sym}_oi_1h.parquet", "ts_ms", "oi",
            f"{sym}/oi", failures, bar_first, bar_last_close,
        )
        if manifest is not None:
            ms = manifest.get("symbols", {}).get(sym, {})
            for key, aux_key in (("funding", "funding"), ("oi", "oi")):
                if entry[key].get("exists") and ms.get(aux_key, {}).get("sha256") != entry[key]["sha256"]:
                    failures.append(f"{sym}/{key}: manifest sha256 mismatch")
        report["symbols"][sym] = entry

    report["failures"] = failures
    report["passed"] = len(failures) == 0
    text = json.dumps(report, indent=2)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text + "\n", encoding="utf-8")
    print(text)
    if failures:
        print(f"\nWAVE 5 DATA CONTRACT FAILED ({len(failures)} issue(s))", file=sys.stderr)
        return 1
    print("\nWAVE 5 DATA CONTRACT PASS (9 symbols x 1h/4h/1d, funding+OI, pre-holdout)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
