"""Tests for governed-lake datasets, manifest hashes and holdout isolation."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from yuka.ml import dataset as ds  # noqa: E402


def _write_lake(tmp_path: Path) -> tuple[Path, dict]:
    lake = tmp_path / "lake"
    sym_dir = lake / "TESTUSDT" / "1h"
    sym_dir.mkdir(parents=True)
    opens = pd.to_datetime(
        [
            "2021-12-21T20:00:00Z",  # history first bar, close 21:00
            "2025-12-19T22:00:00Z",  # close 23:00 (history)
            "2025-12-19T23:00:00Z",  # close == holdout_start (excluded from history)
            "2025-12-20T00:00:00Z",  # close 01:00 (inside holdout)
            "2026-12-19T23:00:00Z",  # close == holdout_end (excluded from holdout)
        ],
        utc=True,
    )
    n = len(opens)
    close = [100.0 + i for i in range(n)]
    frame = pd.DataFrame(
        {
            "timestamp": (opens.astype("int64") // 1_000_000).astype("int64"),
            "datetime": opens.strftime("%Y-%m-%d %H:%M:%S"),
            "open": close,
            "high": [c + 1 for c in close],
            "low": [c - 1 for c in close],
            "close": close,
            "volume": [10.0] * n,
            "quote_volume": [1000.0] * n,
        }
    )
    path = sym_dir / "TESTUSDT_1h.parquet"
    frame.to_parquet(path, index=False)
    manifest = {
        "source": ds.EXPECTED_SOURCE,
        "exchange": ds.EXPECTED_EXCHANGE,
        "category": ds.EXPECTED_CATEGORY,
        "lake_dir": str(lake),
        "aux_dir": str(tmp_path / "aux_empty"),
        "holdout_utc": {
            "start": "2025-12-20T00:00:00Z",
            "end": "2026-12-20T00:00:00Z",
            "interval": "half-open [start, end)",
        },
        "symbols": {
            "TESTUSDT": {
                "1h": {
                    "path": str(path),
                    "rows": n,
                    "first_open_utc": opens[0].isoformat().replace("+00:00", "Z"),
                    "last_open_utc": opens[-1].isoformat().replace("+00:00", "Z"),
                    "sha256": ds.sha256_file(path),
                }
            }
        },
    }
    return path, manifest


def test_verify_manifest_and_hash(tmp_path: Path) -> None:
    path, manifest = _write_lake(tmp_path)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    report = ds.verify_manifest(
        manifest_path=manifest_path, symbols=["TESTUSDT"], verify_aux=False
    )
    assert report["source"] == ds.EXPECTED_SOURCE
    assert report["checked"]["TESTUSDT"]["1h"]["sha256"] == ds.sha256_file(path)

    bad = json.loads(json.dumps(manifest))
    bad["symbols"]["TESTUSDT"]["1h"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="sha256 mismatch"):
        ds.verify_manifest(bad, symbols=["TESTUSDT"], verify_aux=False)


def test_manifest_rejects_legacy_provenance(tmp_path: Path) -> None:
    _, manifest = _write_lake(tmp_path)
    legacy = dict(manifest)
    legacy["source"] = "binance_legacy"
    with pytest.raises(ValueError, match="unsupported dataset source"):
        ds.validate_manifest_provenance(legacy)
    legacy_dir = dict(manifest)
    legacy_dir["lake_dir"] = ds.DEFAULT_DATA_DIR
    with pytest.raises(ValueError, match="legacy data/ provenance"):
        ds.validate_manifest_provenance(legacy_dir)
    with pytest.raises(ValueError, match="legacy data/ provenance"):
        ds.reject_legacy_path(Path(ds.DEFAULT_DATA_DIR) / "BTCUSDT_1h.parquet", kind="ohlcv")
    # Bybit aux side files under data/_raw are the one documented exception.
    ds.reject_legacy_path(
        Path(ds.DEFAULT_DATA_DIR) / "_raw" / "bybit_BTCUSDT_funding.parquet",
        kind="aux",
    )
    with pytest.raises(ValueError, match="non-Bybit provenance"):
        ds.reject_legacy_path(
            Path(ds.DEFAULT_DATA_DIR) / "_raw" / "binance_BTCUSDT_funding.parquet",
            kind="aux",
        )


def test_half_open_history_and_holdout_split(tmp_path: Path) -> None:
    _, manifest = _write_lake(tmp_path)
    hist = ds.load_history_bars("TESTUSDT", manifest=manifest)
    hold = ds.load_holdout_bars("TESTUSDT", manifest=manifest)
    assert list(hist.index) == list(
        pd.to_datetime(["2021-12-21T21:00:00Z", "2025-12-19T23:00:00Z"], utc=True)
    )
    assert hist.index.max() < pd.Timestamp("2025-12-20T00:00:00Z")
    assert list(hold.index) == list(
        pd.to_datetime(["2025-12-20T00:00:00Z", "2025-12-20T01:00:00Z"], utc=True)
    )
    assert hold.index.min() >= pd.Timestamp("2025-12-20T00:00:00Z")
    assert (hold.index < pd.Timestamp("2026-12-20T00:00:00Z")).all()


def test_holdout_assertions_are_timestamp_based() -> None:
    idx = pd.to_datetime(
        ["2025-12-19T23:00:00Z", "2025-12-20T00:00:00Z"], utc=True
    )
    df = pd.DataFrame({"close": [1.0, 2.0]}, index=idx)
    with pytest.raises(ValueError, match="holdout leakage"):
        ds.assert_before_holdout(df)
    with pytest.raises(ValueError, match="sealed holdout"):
        ds.assert_no_holdout(df)
    ok = df.iloc[:1]
    ds.assert_before_holdout(ok)
    ds.assert_no_holdout(ok)


def test_artifact_write_verify_and_tamper(tmp_path: Path) -> None:
    _, manifest = _write_lake(tmp_path)
    hist = ds.load_history_bars("TESTUSDT", manifest=manifest)
    long = ds.frames_to_long({"TESTUSDT": hist})
    pq = tmp_path / "train_val.parquet"
    meta = tmp_path / "dataset_manifest.json"
    info = ds.write_dataset_artifact(long, pq, meta, kind="history", symbols=["TESTUSDT"])
    assert info["rows"] == 2
    verified = ds.verify_dataset_artifact(pq, meta, kind="history")
    assert verified["sha256"] == info["sha256"]

    # A holdout row may never enter a history artifact.
    hold = ds.load_holdout_bars("TESTUSDT", manifest=manifest)
    bad_long = pd.concat([long, ds.frames_to_long({"TESTUSDT": hold})], ignore_index=True)
    with pytest.raises(ValueError, match="holdout row"):
        ds.write_dataset_artifact(bad_long, tmp_path / "bad.parquet", tmp_path / "bad.json",
                                  kind="history")

    # Holdout artifact verification rejects out-of-range timestamps.
    hpq = tmp_path / "holdout.parquet"
    hmeta = tmp_path / "holdout_manifest.json"
    hold_long = ds.frames_to_long({"TESTUSDT": hold})
    ds.write_dataset_artifact(hold_long, hpq, hmeta, kind="holdout", symbols=["TESTUSDT"])
    ds.verify_dataset_artifact(hpq, hmeta, kind="holdout")

    # Tampered parquet fails sha verification.
    frame = pd.read_parquet(pq)
    frame.loc[0, "close"] = -1.0
    frame.to_parquet(pq, index=False)
    with pytest.raises(ValueError, match="sha256 mismatch"):
        ds.verify_dataset_artifact(pq, meta, kind="history")


def test_loaded_frame_columns_exact(tmp_path: Path) -> None:
    path, manifest = _write_lake(tmp_path)
    df = ds.load_verified_governed_bars("TESTUSDT", manifest=manifest)
    from yuka.data import GOVERNED_COLUMNS

    assert list(df.columns) == list(GOVERNED_COLUMNS)
    assert df["funding_count"].iloc[0] == 0
