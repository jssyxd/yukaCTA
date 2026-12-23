"""Self-contained checks for :mod:`yuka.data`.

Run directly::

    python src/yuka/test_data.py            # uses $YUKA_DATA_DIR or the shared default
    YUKA_DATA_DIR=/path/to/data python src/yuka/test_data.py

Plain asserts only - no pytest needed.  Exits non-zero on the first failure.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from yuka.data import (  # noqa: E402
    BAR_COLUMNS,
    DEFAULT_DATA_DIR,
    NUMERIC_COLUMNS,
    available_symbols,
    load_bars,
    load_manifest,
    load_panel,
    resolve_data_dir,
)

EXPECTED_CORE = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]


def main() -> int:
    data_dir = resolve_data_dir(os.environ.get("YUKA_DATA_DIR") or DEFAULT_DATA_DIR)
    print(f"data_dir = {data_dir}")
    assert data_dir.is_dir(), f"dataset directory missing: {data_dir}"

    # ---------------------------------------------------------------- symbols
    syms = available_symbols(data_dir)
    print(f"available_symbols -> {syms}")
    assert syms, "no symbols cached"
    for core in EXPECTED_CORE:
        assert core in syms, f"core symbol {core} missing from {syms}"

    # ------------------------------------------------------------------ bars
    df = load_bars("BTCUSDT", data_dir=str(data_dir))
    assert isinstance(df, pd.DataFrame), "load_bars must return a DataFrame"
    assert list(df.columns) == BAR_COLUMNS, f"unexpected columns: {list(df.columns)}"
    assert isinstance(df.index, pd.DatetimeIndex), "index must be a DatetimeIndex"
    assert df.index.tz is not None and str(df.index.tz) == "UTC", \
        f"index must be tz-aware UTC, got {df.index.tz}"
    assert df.index.is_monotonic_increasing, "index must be sorted ascending"
    assert not df.index.has_duplicates, "index must not contain duplicates"
    for col in NUMERIC_COLUMNS:
        assert df[col].dtype == "float64", f"{col} must be float64, got {df[col].dtype}"
    # pandas 3 uses a dedicated ``str`` dtype instead of ``object`` for strings.
    assert pd.api.types.is_string_dtype(df["symbol"]) and set(df["symbol"].unique()) == {"BTCUSDT"}, \
        "symbol column must carry the instrument key"
    assert df["low"].le(df[["open", "close"]].min(axis=1)).all(), "low > min(open,close)"
    assert df["high"].ge(df[["open", "close"]].max(axis=1)).all(), "high < max(open,close)"
    assert df["volume"].ge(0).all(), "negative volume"
    now = pd.Timestamp.now(tz="UTC")
    assert df.index.max() <= now, "bars in the future"
    print(f"BTCUSDT: {len(df)} bars  {df.index[0]} -> {df.index[-1]}  "
          f"oi={df['oi'].notna().sum()}  funding={df['funding'].notna().sum()}")

    # on-disk parity.  The loader drops bars that have not closed yet, so the
    # file may legitimately carry one more (still-forming) bar than the loader
    # returns; everything else must match exactly.
    raw = pd.read_parquet(data_dir / "BTCUSDT" / "1h.parquet")
    raw_idx = pd.DatetimeIndex(raw.index).tz_convert("UTC")
    assert raw_idx.is_monotonic_increasing and not raw_idx.has_duplicates, \
        "raw parquet index is not clean"
    assert len(raw) - len(df) <= 1, "loader dropped more than the unclosed bar"
    expected = raw_idx[raw_idx >= df.index[0]][: len(df)]
    assert expected.equals(df.index), "index differs from the parquet on disk"

    # --------------------------------------------------------------- slicing
    mid = df.index[len(df) // 2]
    sub = load_bars("BTCUSDT", start=mid, end=mid + pd.Timedelta(hours=5),
                     data_dir=str(data_dir))
    assert len(sub) and sub.index.min() >= mid, "start filter broken"
    assert sub.index.max() <= mid + pd.Timedelta(hours=5), "end filter broken"
    naive = load_bars("BTCUSDT", start=str(mid.tz_localize(None)),
                      data_dir=str(data_dir))
    assert len(naive) == len(df[df.index >= mid]), "naive start bound mis-parsed"
    print(f"slice [{mid} .. +5h] -> {len(sub)} bars (inclusive)")

    # ----------------------------------------------------------------- panel
    panel = load_panel(EXPECTED_CORE, data_dir=str(data_dir))
    assert set(panel) == set(EXPECTED_CORE), f"panel keys: {sorted(panel)}"
    for sym, frame in panel.items():
        assert list(frame.columns) == BAR_COLUMNS, f"{sym}: wrong columns"
        assert frame.index.tz is not None and str(frame.index.tz) == "UTC", f"{sym}: tz"
        assert not frame.index.has_duplicates, f"{sym}: duplicate index"
        assert frame["symbol"].eq(sym).all(), f"{sym}: symbol column mismatch"
    print("panel rows: " + ", ".join(f"{k}={len(v)}" for k, v in panel.items()))

    # -------------------------------------------------------------- manifest
    manifest = load_manifest(data_dir)
    assert manifest is not None, "MANIFEST.json missing"
    assert "sources" in manifest and "datasets" in manifest, "manifest schema"
    for entry in manifest["datasets"]:
        assert entry["symbol"] in syms, f"manifest lists unknown symbol {entry['symbol']}"
        assert entry.get("sha256"), f"{entry['symbol']}: missing sha256"
        assert "gaps" in entry and entry["gaps"] is not None, f"{entry['symbol']}: no gaps"
    print(f"manifest: {len(manifest['datasets'])} datasets, "
          f"{len(manifest['sources'])} sources")

    # ------------------------------------------------------------ error path
    try:
        load_bars("NOPEUSDT", data_dir=str(data_dir))
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("missing symbol must raise FileNotFoundError")

    print("\ntest_data: ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
