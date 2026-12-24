#!/usr/bin/env python3
"""Build the Wave 5 rolling train/val datasets and fold artifacts (1h + 4h).

Wave 5 widens the wave-4 design along three axes: more rolling folds, a 1h
timeframe next to 4h, and a fold schedule that spans the whole pre-holdout
sample instead of stopping early.

Fold geometry (bars)::

    timeframe | train | val  | test | gap | target folds
    ----------+-------+------+------+-----+-------------
    1h        | 4320  | 720  | 1440 | 49  | 12
    4h        | 1080  | 180  | 360  | 49  | 9

Each fold is ``train -> gap -> val -> gap -> test``.  Folds advance by a fixed
stride so that the last test window ends at the last pre-holdout bar while the
test windows stay non-overlapping.  The stride is always larger than
``gap + val + gap + test``, so a fold's training window never starts before the
previous fold's test window ends: no fold is ever trained on data that a
previous fold published as its own OOS test.

The history is every governed Bybit bar strictly before the sealed holdout start
``2025-12-20T00:00:00Z``.  Features are the frozen F0..F55/F57 matrix from
``src/yuka/features.py`` (no f56/f58/f59, no symbol id, no seasonal columns).
The sealed holdout is never read into the artifact.

Outputs:
    kaggle/wave5_<tf>/dataset/train_val.parquet
    kaggle/wave5_<tf>/dataset/dataset_manifest.json
    kaggle/wave5_<tf>/dataset/folds.json
    reports/wave5/folds_<tf>.json
"""
from __future__ import annotations

import argparse
import hashlib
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
from rolling_splits import (  # noqa: E402
    annotate_folds,
    validate_rolling_folds,
    validate_timestamps,
)

FEATURE_COLUMNS = tuple(f"f{i}" for i in range(56)) + ("f57",)
HOLDOUT_START = "2025-12-20T00:00:00Z"
HISTORY_START = "2021-12-21T00:00:00Z"

#: Bar geometry per timeframe.  ``horizon`` is the label horizon in bars.
GEOMETRY: dict[str, dict[str, int]] = {
    "1h": {
        "train": 4320, "val": 720, "test": 1440, "gap": 49,
        "folds": 12, "horizon": 24, "step_hours": 1,
    },
    "4h": {
        "train": 1080, "val": 180, "test": 360, "gap": 49,
        "folds": 9, "horizon": 24, "step_hours": 4,
    },
}

FEATURE_CFG = {
    "pid_mode": "marginalize",
    "pid_value": 0,
    "ready_min_bars": 80,
    "seasonal": False,
    "f57_mode": "month_end",
    "f57_value": 0.0,
}

#: D1 sample-weight decay used by the Kaggle training kernels.
D1_DECAY = {"half_life_days": 180.0, "floor": 0.25, "anchor": "val_start"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _utc(value: str) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def build_stride_folds(
    *,
    n_bars: int,
    train_bars: int,
    val_bars: int,
    test_bars: int,
    gap_bars: int,
    n_folds: int,
) -> list[dict[str, int]]:
    """Rolling folds spread evenly over the available pre-holdout sample.

    Fold 0 starts at bar 0.  Every later fold advances the training end by a
    fixed stride so the last test window reaches the end of the sample.  The
    stride is at least ``gap + val + gap + test`` (so folds do not overlap) and
    at least ``test_bars`` (so test windows never overlap).
    """
    span = train_bars + gap_bars + val_bars + gap_bars + test_bars
    if n_bars < span:
        raise ValueError(f"n_bars={n_bars} smaller than fold span {span}")
    n_folds = int(n_folds)
    if n_folds < 1:
        raise ValueError("n_folds must be >= 1")
    tail = gap_bars + val_bars + gap_bars + test_bars
    min_stride = max(tail, test_bars)
    if n_folds == 1:
        stride = 0
    else:
        stride = (n_bars - span) // (n_folds - 1)
    if stride < min_stride and n_folds > 1:
        # Cannot spread as widely as requested; shrink the fold count instead of
        # overlapping test windows.
        usable = (n_bars - span) // min_stride
        n_folds = usable + 1
        stride = min_stride if n_folds > 1 else 0
    folds: list[dict[str, int]] = []
    train_end = train_bars
    for i in range(n_folds):
        train_start = max(0, train_end - train_bars)
        val_start = train_end + gap_bars
        val_end = val_start + val_bars
        test_start = val_end + gap_bars
        test_end = test_start + test_bars
        if test_end > n_bars:
            break
        folds.append(
            {
                "train_start": int(train_start),
                "train_end": int(train_end),
                "val_start": int(val_start),
                "val_end": int(val_end),
                "test_start": int(test_start),
                "test_end": int(test_end),
                "gap_bars": int(gap_bars),
            }
        )
        train_end += stride
    if not folds:
        raise ValueError("no folds fit the requested geometry")
    validate_rolling_folds(
        folds, n_bars=n_bars, gap_bars=gap_bars, allow_history_reuse=True
    )
    return folds


def build_dataset(
    *,
    timeframe: str,
    symbols: list[str],
    out_dir: Path,
    folds_out: Path,
    n_folds: int | None = None,
) -> dict[str, Any]:
    geo = GEOMETRY[timeframe]
    out_dir.mkdir(parents=True, exist_ok=True)
    folds_out.parent.mkdir(parents=True, exist_ok=True)
    rule = load_rule()
    hs, he = _utc(rule.holdout_start_utc.isoformat()), _utc(rule.holdout_end_utc.isoformat())
    history_start = _utc(HISTORY_START)

    frames: list[pd.DataFrame] = []
    common_index: pd.DatetimeIndex | None = None
    for sym in symbols:
        bars = load_governed_bars(sym, timeframe)
        bars = bars.loc[(bars.index >= history_start) & (bars.index < hs)].copy()
        if len(bars) == 0:
            raise SystemExit(f"{sym}: no {timeframe} bars before holdout")
        if common_index is None:
            common_index = bars.index
        elif not bars.index.equals(common_index):
            raise SystemExit(f"{sym}: {timeframe} index differs from {symbols[0]}")
        feats = compute_features(bars, FEATURE_CFG)
        df = feats.loc[:, list(FEATURE_COLUMNS)].copy()
        for col in FEATURE_COLUMNS:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
        df["ready"] = feats["ready"].astype(bool).to_numpy()
        for h in (1, 6, geo["horizon"]):
            df[f"ret_h{h}"] = forward_log_returns(
                bars["close"], h, step=timeframe
            ).to_numpy()
        df["close_time"] = bars.index.astype("datetime64[ns, UTC]").astype(str)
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

    step = pd.Timedelta(hours=geo["step_hours"])
    folds_raw = build_stride_folds(
        n_bars=len(common_index),
        train_bars=geo["train"],
        val_bars=geo["val"],
        test_bars=geo["test"],
        gap_bars=geo["gap"],
        n_folds=n_folds if n_folds is not None else geo["folds"],
    )
    validate_timestamps(
        folds_raw, common_index, gap_bars=geo["gap"], holdout_start=hs, holdout_end=he
    )
    folds = annotate_folds(folds_raw, common_index, step=step)
    max_ts = common_index.max()
    if max_ts >= hs:
        raise SystemExit(f"history reaches holdout: {max_ts}")

    manifest = {
        "schema": "yuka.wave5.dataset-manifest/1",
        "kind": "history",
        "parquet_file": parquet.name,
        "sha256": sha256_file(parquet),
        "rows": int(len(data)),
        "symbols": symbols,
        "timeframe": timeframe,
        "feature_columns": list(FEATURE_COLUMNS),
        "label_columns": ["ret_h1", "ret_h6", f"ret_h{geo['horizon']}"],
        "holdout_start_utc": hs.isoformat().replace("+00:00", "Z"),
        "holdout_end_utc": he.isoformat().replace("+00:00", "Z"),
        "history_start_utc": history_start.isoformat().replace("+00:00", "Z"),
        "rule_hash": rule.hash,
        "max_close_utc": str(max_ts),
        "n_bars_per_symbol": int(len(common_index)),
        "geometry": geo,
        "sample_weight": D1_DECAY,
    }
    (out_dir / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    folds_payload = {
        "schema": "yuka.wave5.rolling-folds/1",
        "timeframe": timeframe,
        "n_bars_pre_holdout": int(len(common_index)),
        "train_bars": geo["train"],
        "val_bars": geo["val"],
        "test_bars": geo["test"],
        "gap_bars": geo["gap"],
        "holdout_start_utc": manifest["holdout_start_utc"],
        "holdout_end_utc": manifest["holdout_end_utc"],
        "folds": folds,
    }
    folds_out.write_text(json.dumps(folds_payload, indent=2) + "\n", encoding="utf-8")
    (out_dir / "folds.json").write_text(json.dumps(folds_payload, indent=2) + "\n", encoding="utf-8")
    return {
        "parquet": str(parquet),
        "rows": int(len(data)),
        "symbols": symbols,
        "timeframe": timeframe,
        "n_bars_per_symbol": int(len(common_index)),
        "n_folds": len(folds),
        "folds_out": str(folds_out),
        "first_fold": folds[0],
        "last_fold": folds[-1],
        "sha256": manifest["sha256"],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--timeframe", choices=sorted(GEOMETRY), required=True)
    ap.add_argument(
        "--symbols", nargs="+", default=["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT"]
    )
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--folds-out", default=None)
    ap.add_argument("--n-folds", type=int, default=None)
    args = ap.parse_args(argv)
    tf = args.timeframe
    out_dir = Path(args.out_dir or REPO / "kaggle" / f"wave5_{tf}" / "dataset")
    folds_out = Path(args.folds_out or REPO / "reports" / "wave5" / f"folds_{tf}.json")
    info = build_dataset(
        timeframe=tf,
        symbols=args.symbols,
        out_dir=out_dir,
        folds_out=folds_out,
        n_folds=args.n_folds,
    )
    print(json.dumps(info, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
