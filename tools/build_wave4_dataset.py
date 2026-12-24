#!/usr/bin/env python3
"""Build the Wave 4 4h rolling train/val dataset and fold artifact.

The history is every governed Bybit 4h bar strictly before the frozen holdout
start.  Features are the frozen F0..F55/F57 matrix computed on 4h bars; labels
are forward 4h-bar log returns (24 bars = 4 days).  Folds use
``tools/rolling_splits.py`` with a fixed rolling training window and fresh
purged test windows.  The sealed holdout is never read into the artifact.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "tools"))

from yuka.features import compute_features  # noqa: E402
from yuka.data import load_governed_bars  # noqa: E402
from yuka.ml.labels import forward_log_returns  # noqa: E402
from yuka.ml.rule import load_rule  # noqa: E402
from rolling_splits import annotate_folds, build_rolling_folds, validate_timestamps  # noqa: E402

FEATURE_COLUMNS = tuple(f"f{i}" for i in range(56)) + ("f57",)
HORIZON_BARS = 24
TIMEFRAME = "4h"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _utc(value: str) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--symbols", nargs="+", default=["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT"])
    ap.add_argument("--out-dir", default=str(REPO / "kaggle" / "wave4_4h" / "dataset"))
    ap.add_argument("--folds-out", default=str(REPO / "reports" / "wave4" / "folds_4h.json"))
    ap.add_argument("--train-bars", type=int, default=1620)
    ap.add_argument("--val-bars", type=int, default=270)
    ap.add_argument("--test-bars", type=int, default=720)
    ap.add_argument("--gap-bars", type=int, default=49)
    args = ap.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    folds_out = Path(args.folds_out)
    folds_out.parent.mkdir(parents=True, exist_ok=True)
    rule = load_rule()
    hs, he = _utc(rule.holdout_start_utc.isoformat()), _utc(rule.holdout_end_utc.isoformat())

    cfg = {
        "pid_mode": "marginalize",
        "pid_value": 0,
        "ready_min_bars": 80,
        "seasonal": False,
        "f57_mode": "month_end",
        "f57_value": 0.0,
    }
    frames = []
    common_index = None
    for sym in args.symbols:
        bars = load_governed_bars(sym, TIMEFRAME)
        bars = bars.loc[bars.index < hs].copy()
        if len(bars) == 0:
            raise SystemExit(f"{sym}: no 4h bars before holdout")
        if common_index is None:
            common_index = bars.index
        elif not bars.index.equals(common_index):
            raise SystemExit(f"{sym}: 4h index differs from {args.symbols[0]}")
        feats = compute_features(bars, cfg)
        df = feats.loc[:, list(FEATURE_COLUMNS)].copy()
        for col in FEATURE_COLUMNS:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
        df["ready"] = feats["ready"].astype(bool).to_numpy()
        for h in (1, 6, HORIZON_BARS):
            df[f"ret_h{h}"] = forward_log_returns(
                bars["close"], h, step=TIMEFRAME
            ).to_numpy()
        df["close_time"] = bars.index.astype("datetime64[ns, UTC]").astype(str)
        df["symbol"] = sym
        frames.append(df.reset_index(drop=True))

    data = pd.concat(frames, ignore_index=True)
    data = data[
        ["close_time", "symbol"]
        + list(FEATURE_COLUMNS)
        + ["ready", "ret_h1", "ret_h6", f"ret_h{HORIZON_BARS}"]
    ]
    parquet = out_dir / "train_val.parquet"
    data.to_parquet(parquet, index=False)
    manifest = {
        "schema": "yuka.wave4.dataset-manifest/1",
        "kind": "history",
        "parquet_file": parquet.name,
        "sha256": sha256_file(parquet),
        "rows": int(len(data)),
        "symbols": args.symbols,
        "timeframe": TIMEFRAME,
        "feature_columns": list(FEATURE_COLUMNS),
        "label_columns": ["ret_h1", "ret_h6", f"ret_h{HORIZON_BARS}"],
        "holdout_start_utc": hs.isoformat().replace("+00:00", "Z"),
        "holdout_end_utc": he.isoformat().replace("+00:00", "Z"),
        "rule_hash": rule.hash,
        "max_close_utc": str(common_index.max()),
        "n_bars_per_symbol": int(len(common_index)),
    }
    (out_dir / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    step = pd.Timedelta(TIMEFRAME)
    folds_raw = build_rolling_folds(
        n_bars=len(common_index),
        train_bars=args.train_bars,
        val_bars=args.val_bars,
        test_bars=args.test_bars,
        gap_bars=args.gap_bars,
    )
    validate_timestamps(
        folds_raw, common_index, gap_bars=args.gap_bars, holdout_start=hs, holdout_end=he
    )
    folds = annotate_folds(folds_raw, common_index, step=step)
    folds_payload = {
        "schema": "yuka.wave4.rolling-folds/1",
        "timeframe": TIMEFRAME,
        "n_bars_pre_holdout": int(len(common_index)),
        "train_bars": args.train_bars,
        "val_bars": args.val_bars,
        "test_bars": args.test_bars,
        "gap_bars": args.gap_bars,
        "holdout_start_utc": manifest["holdout_start_utc"],
        "holdout_end_utc": manifest["holdout_end_utc"],
        "folds": folds,
    }
    folds_out.write_text(json.dumps(folds_payload, indent=2) + "\n", encoding="utf-8")
    (out_dir / "folds.json").write_text(json.dumps(folds_payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "parquet": str(parquet),
        "rows": int(len(data)),
        "symbols": args.symbols,
        "n_bars_per_symbol": len(common_index),
        "n_folds": len(folds),
        "first_fold": folds[0],
        "last_fold": folds[-1],
        "sha256": manifest["sha256"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
