#!/usr/bin/env python3
"""Build the Wave 3 physical train/val dataset and fold artifact.

Outputs (default under ``kaggle/trainval_dataset``):
- ``train_val.parquet``: close_time, symbol, f0..f55/f57, ready, ret_h1/h4/h24
- ``dataset_manifest.json``: sha256, rows, holdout bounds, rule hash
- ``folds.json``: timestamp-based walk-forward folds using ``tools/split_guard.py``

The sealed holdout is excluded physically; no row at/after holdout_start is
written. This script only prepares data; it does not fit a model.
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

from yuka.ml.dataset import holdout_bounds, load_history_bars, load_rule  # noqa: E402
from yuka.ml.features import FEATURE_COLUMNS, build_feature_matrix, ready_mask  # noqa: E402
from yuka.ml.labels import DEFAULT_HORIZONS, forward_log_returns  # noqa: E402
import split_guard as sg  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--symbols", nargs="+", default=["BTCUSDT", "ETHUSDT"])
    ap.add_argument("--timeframe", default="1h", choices=["1h"])
    ap.add_argument("--out-dir", default=str(REPO / "kaggle" / "trainval_dataset"))
    ap.add_argument("--train-bars", type=int, default=8760)
    ap.add_argument("--val-bars", type=int, default=1440)
    ap.add_argument("--test-bars", type=int, default=720)
    ap.add_argument("--step-bars", type=int, default=720)
    ap.add_argument("--gap-bars", type=int, default=49)
    args = ap.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rule = load_rule()
    hs, he = holdout_bounds(rule)
    frames = []
    combined_index = None
    for sym in args.symbols:
        bars = load_history_bars(sym, timeframe=args.timeframe)
        if len(bars) and bars.index.max() >= hs:
            raise SystemExit(f"{sym}: history crosses holdout start")
        feats = build_feature_matrix(bars)
        ready = ready_mask(bars)
        df = feats.copy()
        df["ready"] = ready.to_numpy()
        for h in DEFAULT_HORIZONS:
            df[f"ret_h{h}"] = forward_log_returns(
                bars["close"], h, step=args.timeframe
            ).to_numpy()
        df["close_time"] = bars.index.astype("datetime64[ns, UTC]").astype(str)
        df["symbol"] = sym
        frames.append(df.reset_index(drop=True))
        combined_index = bars.index if combined_index is None else combined_index.union(bars.index)
    if not frames:
        raise SystemExit("no symbols")
    data = pd.concat(frames, ignore_index=True)
    data = data[
        ["close_time", "symbol"]
        + [c for c in FEATURE_COLUMNS]
        + ["ready"]
        + [f"ret_h{h}" for h in DEFAULT_HORIZONS]
    ]
    parquet = out_dir / "train_val.parquet"
    data.to_parquet(parquet, index=False)
    manifest = {
        "schema": "yuka.wave3.dataset-manifest/1",
        "kind": "history",
        "parquet_file": parquet.name,
        "sha256": sha256_file(parquet),
        "rows": int(len(data)),
        "symbols": args.symbols,
        "timeframe": args.timeframe,
        "feature_columns": list(FEATURE_COLUMNS),
        "label_columns": [f"ret_h{h}" for h in DEFAULT_HORIZONS],
        "holdout_start_utc": hs.isoformat().replace("+00:00", "Z"),
        "holdout_end_utc": he.isoformat().replace("+00:00", "Z"),
        "rule_hash": rule.hash,
    }
    (out_dir / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # Index grid from one symbol (all symbols share the same governed 1h grid).
    bars0 = load_history_bars(args.symbols[0], timeframe=args.timeframe)
    folds_raw = sg.build_folds(
        n_bars=len(bars0),
        train_bars=args.train_bars,
        val_bars=args.val_bars,
        test_bars=args.test_bars,
        step_bars=args.step_bars,
        gap_bars=args.gap_bars,
    )
    folds = []
    for i, f in enumerate(folds_raw):
        folds.append(
            {
                "fold": i,
                "name": f"fold_{i:02d}",
                "train_start_ts": str(bars0.index[f["train_start"]]),
                "train_end_ts": str(bars0.index[f["train_end"] - 1]),
                "val_start_ts": str(bars0.index[f["val_start"]]),
                "val_end_ts": str(bars0.index[f["val_end"] - 1]),
                "test_start_ts": str(bars0.index[f["test_start"]]),
                "test_end_ts": str(bars0.index[f["test_end"] - 1]),
                "gap_bars": args.gap_bars,
                "train_start": f["train_start"],
                "train_end": f["train_end"],
                "val_start": f["val_start"],
                "val_end": f["val_end"],
                "test_start": f["test_start"],
                "test_end": f["test_end"],
            }
        )
    (out_dir / "folds.json").write_text(
        json.dumps({"gap_bars": args.gap_bars, "folds": folds}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "parquet": str(parquet),
                "rows": int(len(data)),
                "symbols": args.symbols,
                "folds": len(folds),
                "max_close_utc": str(pd.to_datetime(data["close_time"], utc=True).max()),
                "holdout_start_utc": manifest["holdout_start_utc"],
                "sha256": manifest["sha256"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
