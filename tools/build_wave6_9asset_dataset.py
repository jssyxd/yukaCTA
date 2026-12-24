#!/usr/bin/env python3
"""Build the Wave 6 nine-asset rolling train/val datasets (1h + 4h).

Wave 5 trained the Kaggle LightGBM student on four assets only.  Wave 6 keeps
everything that Wave 5 froze -- the F0..F55/F57 feature matrix, the
``ret_h1 / ret_h6 / ret_h24`` labels, the 49-bar purge gap and the D1 sample
weight -- and only widens the symbol set to the nine governed Bybit perpetuals.

Fold geometry is **reused verbatim** from ``reports/wave5/folds_<tf>.json``
(12 folds on 1h, 9 folds on 4h).  Nothing is recomputed: the same bar indices
and the same UTC block bounds are written into the new artifact, so a Wave 6
fold window is the Wave 5 fold window.

Alignment: every symbol's governed bars are cut to
``[folds[0].train_start_ts, holdout_start)`` and the **common intersection of
bar timestamps across all nine symbols** is taken.  No symbol is dropped.  The
intersection length must equal the fold artifact's ``n_bars_pre_holdout``; if it
does not, the build fails instead of silently shifting the fold geometry.  The
per-symbol raw counts, the intersection and the resulting start/end difference
against the governed lake are written into the manifest.

The sealed holdout ``2025-12-20T00:00:00Z`` is never read.

Outputs:
    kaggle/wave6_9assets/<tf>/dataset/train_val.parquet
    kaggle/wave6_9assets/<tf>/dataset/dataset_manifest.json
    kaggle/wave6_9assets/<tf>/dataset/folds.json
    kaggle/wave6_9assets/<tf>/dataset/dataset-metadata.json
    reports/wave6/ml/data_alignment_<tf>.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "tools"))

from yuka.features import compute_features  # noqa: E402
from yuka.data import load_governed_bars  # noqa: E402
from yuka.ml.labels import forward_log_returns  # noqa: E402
from yuka.ml.rule import load_rule  # noqa: E402
from build_wave5_dataset import (  # noqa: E402
    D1_DECAY,
    FEATURE_CFG,
    FEATURE_COLUMNS,
    GEOMETRY,
    sha256_file,
)
from rolling_splits import validate_rolling_folds, validate_timestamps  # noqa: E402

SYMBOLS = [
    "BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT",
    "DOGEUSDT", "ADAUSDT", "LINKUSDT", "AVAXUSDT",
]
LAKE_DIR = REPO / "data" / "wave5" / "governed"
AUX_DIR = REPO / "data" / "wave5" / "aux"
DATASET_ID = "opclown1/yukacta-wave6-9assets-{tf}-trainval"


def _utc(value: str) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def _iso(ts: pd.Timestamp) -> str:
    return ts.tz_convert("UTC").isoformat().replace("+00:00", "Z")


def load_folds(timeframe: str) -> dict[str, Any]:
    path = REPO / "reports" / "wave5" / f"folds_{timeframe}.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("timeframe") != timeframe:
        raise SystemExit(f"{path}: timeframe mismatch")
    folds = payload.get("folds") or []
    if not folds:
        raise SystemExit(f"{path}: no folds")
    return payload


def build_dataset(
    *,
    timeframe: str,
    symbols: list[str],
    out_dir: Path,
    alignment_out: Path,
) -> dict[str, Any]:
    geo = GEOMETRY[timeframe]
    out_dir.mkdir(parents=True, exist_ok=True)
    alignment_out.parent.mkdir(parents=True, exist_ok=True)

    rule = load_rule()
    hs = _utc(rule.holdout_start_utc.isoformat())
    he = _utc(rule.holdout_end_utc.isoformat())

    payload = load_folds(timeframe)
    folds = payload["folds"]
    window_start = _utc(folds[0]["train_start_ts"])

    per_symbol: dict[str, dict[str, Any]] = {}
    indexes: dict[str, pd.DatetimeIndex] = {}
    bars_by_symbol: dict[str, pd.DataFrame] = {}
    for sym in symbols:
        bars = load_governed_bars(sym, timeframe, lake_dir=str(LAKE_DIR), aux_dir=str(AUX_DIR))
        raw_n = int(len(bars))
        raw_start, raw_end = bars.index.min(), bars.index.max()
        bars = bars.loc[(bars.index >= window_start) & (bars.index < hs)].copy()
        if len(bars) == 0:
            raise SystemExit(f"{sym}: no {timeframe} bars inside the fold window")
        if bars.index.has_duplicates:
            raise SystemExit(f"{sym}: duplicate bar timestamps")
        bars_by_symbol[sym] = bars
        indexes[sym] = bars.index
        per_symbol[sym] = {
            "governed_rows_pre_holdout": raw_n,
            "governed_first_close_utc": _iso(raw_start),
            "governed_last_close_utc": _iso(raw_end),
            "rows_in_fold_window": int(len(bars)),
            "window_first_close_utc": _iso(bars.index.min()),
            "window_last_close_utc": _iso(bars.index.max()),
        }

    common: pd.DatetimeIndex | None = None
    for sym in symbols:
        common = indexes[sym] if common is None else common.intersection(indexes[sym])
    assert common is not None
    common = common.sort_values()

    for sym in symbols:
        missing = len(common.difference(indexes[sym]))
        per_symbol[sym]["bars_missing_vs_intersection"] = int(missing)
        per_symbol[sym]["bars_dropped_by_intersection"] = int(len(indexes[sym]) - len(common))
        if missing:
            raise SystemExit(f"{sym}: {missing} intersection bars missing from its own index")

    expected = int(payload["n_bars_pre_holdout"])
    if len(common) != expected:
        raise SystemExit(
            f"{timeframe}: common intersection has {len(common)} bars but the reused "
            f"Wave 5 fold geometry expects {expected}; refusing to shift the folds"
        )
    if common[0] != window_start:
        raise SystemExit(f"{timeframe}: intersection starts at {common[0]}, expected {window_start}")
    if common[-1] >= hs:
        raise SystemExit(f"{timeframe}: intersection reaches the sealed holdout: {common[-1]}")

    validate_rolling_folds(
        folds, n_bars=len(common), gap_bars=int(payload["gap_bars"]), allow_history_reuse=True
    )
    validate_timestamps(
        folds, common, gap_bars=int(payload["gap_bars"]), holdout_start=hs, holdout_end=he
    )
    for fold in folds:
        if _utc(fold["test_end_ts"]) > hs or _utc(fold["test_start_ts"]) >= hs:
            raise SystemExit(f"fold {fold['fold']} test window intersects the sealed holdout")

    frames: list[pd.DataFrame] = []
    for sym in symbols:
        bars = bars_by_symbol[sym].reindex(common)
        if bars["close"].isna().any():
            raise SystemExit(f"{sym}: missing closes after aligning to the intersection")
        feats = compute_features(bars, FEATURE_CFG)
        df = feats.loc[:, list(FEATURE_COLUMNS)].copy()
        for col in FEATURE_COLUMNS:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
        df["ready"] = feats["ready"].astype(bool).to_numpy()
        for h in (1, 6, geo["horizon"]):
            df[f"ret_h{h}"] = forward_log_returns(
                bars["close"], h, step=timeframe
            ).to_numpy()
        df["close_time"] = common.astype("datetime64[ns, UTC]").astype(str)
        df["symbol"] = sym
        frames.append(df.reset_index(drop=True))

    data = pd.concat(frames, ignore_index=True)
    data = data[
        ["close_time", "symbol"]
        + list(FEATURE_COLUMNS)
        + ["ready", "ret_h1", "ret_h6", f"ret_h{geo['horizon']}"]
    ]
    parquet = out_dir / "train_val.parquet"
    data.to_parquet(parquet, index=False)

    alignment = {
        "schema": "yuka.wave6.data-alignment/1",
        "timeframe": timeframe,
        "lake_dir": str(LAKE_DIR.relative_to(REPO)),
        "aux_dir": str(AUX_DIR.relative_to(REPO)),
        "window_rule": "[folds[0].train_start_ts, holdout_start)",
        "window_start_utc": _iso(common[0]),
        "window_end_utc": _iso(common[-1]),
        "holdout_start_utc": _iso(hs),
        "n_bars_intersection": int(len(common)),
        "n_bars_expected_by_folds": expected,
        "symbols": symbols,
        "per_symbol": per_symbol,
        "note": (
            "The governed lake starts earlier than the reused Wave 5 fold window; "
            "the leading bars are outside every fold block and are excluded so the "
            "Wave 5 fold geometry stays bar-for-bar identical. The last governed "
            "close before the holdout is the end of the window."
        ),
    }
    alignment_out.write_text(json.dumps(alignment, indent=2) + "\n", encoding="utf-8")

    manifest = {
        "schema": "yuka.wave6.dataset-manifest/1",
        "kind": "history",
        "parquet_file": parquet.name,
        "sha256": sha256_file(parquet),
        "rows": int(len(data)),
        "symbols": symbols,
        "timeframe": timeframe,
        "feature_columns": list(FEATURE_COLUMNS),
        "label_columns": ["ret_h1", "ret_h6", f"ret_h{geo['horizon']}"],
        "holdout_start_utc": _iso(hs),
        "holdout_end_utc": _iso(he),
        "history_start_utc": _iso(common[0]),
        "rule_hash": rule.hash,
        "max_close_utc": str(common.max()),
        "n_bars_per_symbol": int(len(common)),
        "geometry": geo,
        "sample_weight": D1_DECAY,
        "folds_source": f"reports/wave5/folds_{timeframe}.json",
        "alignment": {
            "window_start_utc": _iso(common[0]),
            "window_end_utc": _iso(common[-1]),
            "bars_dropped_by_intersection": {
                sym: per_symbol[sym]["bars_dropped_by_intersection"] for sym in symbols
            },
        },
    }
    (out_dir / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    folds_payload = dict(payload)
    folds_payload["schema"] = "yuka.wave6.rolling-folds/1"
    folds_payload["source"] = f"reports/wave5/folds_{timeframe}.json"
    folds_payload["reused_verbatim"] = True
    (out_dir / "folds.json").write_text(
        json.dumps(folds_payload, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "dataset-metadata.json").write_text(
        json.dumps(
            {
                "id": DATASET_ID.format(tf=timeframe),
                "title": f"yukaCTA Wave6 9-asset {timeframe} trainval",
                "licenses": [{"name": "CC0-1.0"}],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return {
        "parquet": str(parquet),
        "rows": int(len(data)),
        "symbols": symbols,
        "timeframe": timeframe,
        "n_bars_per_symbol": int(len(common)),
        "n_folds": len(folds),
        "window_start_utc": _iso(common[0]),
        "window_end_utc": _iso(common[-1]),
        "sha256": manifest["sha256"],
        "alignment_report": str(alignment_out),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--timeframe", choices=sorted(GEOMETRY), required=True)
    ap.add_argument("--symbols", nargs="+", default=SYMBOLS)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--alignment-out", default=None)
    args = ap.parse_args(argv)
    tf = args.timeframe
    out_dir = Path(args.out_dir or REPO / "kaggle" / "wave6_9assets" / tf / "dataset")
    alignment_out = Path(
        args.alignment_out or REPO / "reports" / "wave6" / "ml" / f"data_alignment_{tf}.json"
    )
    info = build_dataset(
        timeframe=tf, symbols=list(args.symbols), out_dir=out_dir, alignment_out=alignment_out
    )
    print(json.dumps(info, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
