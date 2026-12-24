#!/usr/bin/env python3
"""Kaggle Wave 6 nine-asset rolling train kernel (single file, no network).

Startup assertions before any fit:
  * dataset parquet SHA-256 and row count match ``dataset_manifest.json``;
  * every close timestamp is strictly before the sealed holdout start;
  * feature schema matches the frozen whitelist (no symbol ID / seasonal);
  * every fold satisfies timestamp ordering, purge gap and holdout exclusion.

``--dry-run`` performs these checks and writes ``dry_run_report.json`` without
importing or fitting LightGBM.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

HOLDOUT_START = "2025-12-20T00:00:00Z"
HOLDOUT_END = "2026-12-20T00:00:00Z"
GAP_BARS = 49
BAR_HOURS = None  # derived from the dataset manifest geometry
RULE_HASH_EXPECTED_FROM_MANIFEST = True
RESULT_SCHEMA = "yuka.wave6.train-result/1"
FEATURE_COLUMNS = [f"f{i}" for i in range(56)] + ["f57"]
FORBIDDEN_FEATURES = {"f56", "f58", "f59", "pid", "fyear", "fmon", "tday", "symbol"}
SEED = 20261222


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _utc(value: str) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        return ts.tz_localize("UTC")
    return ts.tz_convert("UTC")


def load_manifest(dataset_dir: Path, manifest_path: Path | None) -> dict[str, Any]:
    p = manifest_path or (dataset_dir / "dataset_manifest.json")
    if not p.exists():
        parent = dataset_dir.parent
        available = sorted(x.name for x in parent.iterdir()) if parent.exists() else []
        raise SystemExit(f"missing dataset manifest: {p}; input listing: {available}")
    meta = json.loads(p.read_text(encoding="utf-8"))
    for key in ("sha256", "rows", "parquet_file", "holdout_start_utc", "holdout_end_utc"):
        if key not in meta:
            raise SystemExit(f"dataset manifest missing key: {key}")
    if _utc(meta["holdout_start_utc"]) != _utc(HOLDOUT_START):
        raise SystemExit("manifest holdout_start_utc differs from frozen rule")
    if _utc(meta["holdout_end_utc"]) != _utc(HOLDOUT_END):
        raise SystemExit("manifest holdout_end_utc differs from frozen rule")
    global BAR_HOURS
    geometry = meta.get("geometry") or {}
    if geometry.get("step_hours"):
        BAR_HOURS = int(geometry["step_hours"])
    if BAR_HOURS is None:
        raise SystemExit("manifest does not define geometry.step_hours")
    return meta


def validate_dataset(dataset_dir: Path, manifest: dict[str, Any]) -> pd.DataFrame:
    parquet_path = dataset_dir / manifest["parquet_file"]
    if not parquet_path.exists():
        raise SystemExit(f"dataset parquet missing: {parquet_path}")
    actual_sha = sha256_file(parquet_path)
    if actual_sha != manifest["sha256"]:
        raise SystemExit("dataset sha256 mismatch")
    df = pd.read_parquet(parquet_path)
    if len(df) != int(manifest["rows"]):
        raise SystemExit(f"dataset rows {len(df)} != manifest {manifest['rows']}")
    if "close_time" not in df.columns:
        raise SystemExit("dataset missing close_time")
    ts = pd.to_datetime(df["close_time"], utc=True)
    if ts.isna().any():
        raise SystemExit("close_time contains NaT")
    holdout_start = _utc(HOLDOUT_START)
    holdout_end = _utc(HOLDOUT_END)
    if len(ts) and ts.max() >= holdout_start:
        raise SystemExit(
            f"holdout leakage: max timestamp {ts.max()} >= {holdout_start}"
        )
    if len(ts) and bool(((ts >= holdout_start) & (ts < holdout_end)).any()):
        raise SystemExit("dataset contains sealed holdout rows")
    missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing:
        raise SystemExit(f"dataset missing feature columns: {missing[:5]}...")
    # ``symbol`` is allowed as an auxiliary identifier, never as a model feature.
    leaked = {"f56", "f58", "f59"}.intersection(df.columns)
    if leaked:
        raise SystemExit(f"forbidden feature columns present: {sorted(leaked)}")
    for col in FEATURE_COLUMNS:
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise SystemExit(f"feature column {col} is not numeric")
    return df


def load_and_validate_folds(dataset_dir: Path, folds_path: Path | None) -> list[dict[str, Any]]:
    p = folds_path or (dataset_dir / "folds.json")
    if not p.exists():
        raise SystemExit(f"missing folds artifact: {p}")
    payload = json.loads(p.read_text(encoding="utf-8"))
    folds = payload["folds"] if isinstance(payload, dict) else payload
    if not isinstance(folds, list) or not folds:
        raise SystemExit("folds artifact has no folds")
    hs = _utc(HOLDOUT_START)
    prev_test_end = None
    for i, f in enumerate(folds):
        for key in (
            "train_start_ts",
            "train_end_ts",
            "val_start_ts",
            "val_end_ts",
            "test_start_ts",
            "test_end_ts",
        ):
            if key not in f:
                raise SystemExit(f"fold {i} missing {key}")
        bounds = {k: _utc(f[k]) for k in (
            "train_start_ts",
            "train_end_ts",
            "val_start_ts",
            "val_end_ts",
            "test_start_ts",
            "test_end_ts",
        )}
        if not (
            bounds["train_start_ts"] < bounds["train_end_ts"]
            <= bounds["val_start_ts"] < bounds["val_end_ts"]
            <= bounds["test_start_ts"] < bounds["test_end_ts"]
        ):
            raise SystemExit(f"fold {i} blocks not strictly ordered")
        gap = pd.Timedelta(hours=GAP_BARS * BAR_HOURS)
        if bounds["val_start_ts"] - bounds["train_end_ts"] < gap:
            raise SystemExit(f"fold {i} train/val gap < {GAP_BARS} bars")
        if bounds["test_start_ts"] - bounds["val_end_ts"] < gap:
            raise SystemExit(f"fold {i} val/test gap < {GAP_BARS} bars")
        if bounds["test_end_ts"] > hs or bounds["test_start_ts"] >= hs:
            raise SystemExit(f"fold {i} intersects sealed holdout")
        if prev_test_end is not None:
            if bounds["test_start_ts"] < prev_test_end:
                raise SystemExit(f"fold {i} test window overlaps previous test")
        if "gap_bars" in f and int(f["gap_bars"]) != GAP_BARS:
            raise SystemExit(f"fold {i} gap_bars {f['gap_bars']} != {GAP_BARS}")
        prev_test_end = bounds["test_end_ts"]
    return folds


def slice_rows(df: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    ts = pd.to_datetime(df["close_time"], utc=True)
    lo, hi = _utc(start), _utc(end)
    return df.loc[(ts >= lo) & (ts < hi)]


def d1_weights(train_df: pd.DataFrame, val_start: str) -> np.ndarray:
    age_days = np.maximum(
        0.0,
        (_utc(val_start).value - pd.to_datetime(train_df["close_time"], utc=True).astype("int64").to_numpy())
        / (86400.0 * 1_000_000_000),
    )
    raw = np.maximum(0.25, 0.5 ** (age_days / 180.0))
    return raw / raw.mean()


def json_matrix(x: np.ndarray) -> list:
    if not np.isfinite(x).all():
        raise ValueError("golden probe contains non-finite values")
    return x.astype(float).tolist()


def run_dry_run(df: pd.DataFrame, folds: list[dict[str, Any]], manifest: dict[str, Any],
                output_dir: Path) -> dict[str, Any]:
    versions = {
        "python": sys.version.split()[0],
        "pandas": pd.__version__,
        "numpy": np.__version__,
    }
    report = {
        "schema": RESULT_SCHEMA,
        "status": "dry_run",
        "dataset": {
            "sha256": manifest["sha256"],
            "rows": int(manifest["rows"]),
            "parquet_file": manifest["parquet_file"],
        },
        "rule_hash": manifest.get("rule_hash"),
        "holdout_start_utc": HOLDOUT_START,
        "max_close_utc": pd.to_datetime(df["close_time"], utc=True).max().isoformat(),
        "n_folds": len(folds),
        "feature_columns": FEATURE_COLUMNS,
        "versions": versions,
        "checks": {
            "sha256_ok": True,
            "rows_ok": True,
            "holdout_excluded": True,
            "folds_valid": True,
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "dry_run_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return report


def _metrics(y_true: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    n = int(len(y_true))
    if n == 0:
        return {"n": 0}
    out: dict[str, float] = {"n": n}
    if n > 1 and np.std(y_true) > 0 and np.std(pred) > 0:
        out["pearson"] = float(np.corrcoef(y_true, pred)[0, 1])
    out["hit_rate"] = float(np.mean(np.sign(pred) == np.sign(y_true)))
    return out


def run_fit(df: pd.DataFrame, folds: list[dict[str, Any]], manifest: dict[str, Any],
            output_dir: Path, label_col: str) -> dict[str, Any]:
    import lightgbm as lgb

    output_dir.mkdir(parents=True, exist_ok=True)
    versions = {
        "python": sys.version.split()[0],
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "lightgbm": lgb.__version__,
    }
    fold_results: list[dict[str, Any]] = []
    rng = np.random.default_rng(SEED)
    for i, f in enumerate(folds):
        tr = slice_rows(df, f["train_start_ts"], f["train_end_ts"])
        va = slice_rows(df, f["val_start_ts"], f["val_end_ts"])
        te = slice_rows(df, f["test_start_ts"], f["test_end_ts"])
        if "ready" in df.columns:
            tr = tr.loc[tr["ready"].astype(bool)]
            va = va.loc[va["ready"].astype(bool)]
            te = te.loc[te["ready"].astype(bool)]
        if label_col not in df.columns:
            raise SystemExit(f"label column {label_col} missing from dataset")
        tr = tr.loc[tr[label_col].notna()]
        va = va.loc[va[label_col].notna()]
        te = te.loc[te[label_col].notna()]
        if len(tr) == 0 or len(va) == 0 or len(te) == 0:
            raise SystemExit(f"fold {i} has an empty train/val/test split")
        x_tr = tr[FEATURE_COLUMNS].to_numpy(dtype=float)
        y_tr = tr[label_col].to_numpy(dtype=float)
        x_va = va[FEATURE_COLUMNS].to_numpy(dtype=float)
        y_va = va[label_col].to_numpy(dtype=float)
        x_te = te[FEATURE_COLUMNS].to_numpy(dtype=float)
        y_te = te[label_col].to_numpy(dtype=float)
        w = d1_weights(tr, f["val_start_ts"])
        model = lgb.LGBMRegressor(
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=50,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=SEED,
            deterministic=True,
            force_row_wise=True,
            n_jobs=1,
            verbosity=-1,
        )
        model.fit(
            x_tr,
            y_tr,
            sample_weight=w,
            eval_set=[(x_va, y_va)],
            eval_metric="l2",
            callbacks=[lgb.early_stopping(20, verbose=False)],
        )
        model_file = f"model_fold{i}.txt"
        model.booster_.save_model(str(output_dir / model_file))
        pred_va = np.asarray(model.predict(x_va), dtype=float)
        pred_te = np.asarray(model.predict(x_te), dtype=float)
        pred_frames = []
        for split_name, frame, pred in (("val", va, pred_va), ("test", te, pred_te)):
            pred_frames.append(
                pd.DataFrame(
                    {
                        "close_time": pd.to_datetime(frame["close_time"], utc=True).astype(str).to_numpy(),
                        "symbol": frame["symbol"].to_numpy() if "symbol" in frame.columns else "",
                        "fold": i,
                        "split": split_name,
                        "actual": pd.to_numeric(frame[label_col], errors="coerce").to_numpy(dtype=float),
                        "prediction": pred,
                    }
                )
            )
        pred_file = f"predictions_fold{i}.parquet"
        pd.concat(pred_frames, ignore_index=True).to_parquet(output_dir / pred_file, index=False)
        probe = rng.normal(size=(8, len(FEATURE_COLUMNS)))
        probe_pred = np.asarray(model.predict(probe), dtype=float)
        imp = model.booster_.feature_importance(importance_type="gain")
        fold_results.append(
            {
                "fold": i,
                "model_file": model_file,
                "predictions_file": pred_file,
                "feature_names": FEATURE_COLUMNS,
                "metrics": {
                    "val": _metrics(y_va, pred_va),
                    "test": _metrics(y_te, pred_te),
                },
                "feature_importance": {
                    name: float(v) for name, v in zip(FEATURE_COLUMNS, imp)
                },
                "golden": {
                    "features": json_matrix(probe),
                    "predictions": json_matrix(probe_pred.reshape(-1, 1)),
                },
                "n_train": int(len(tr)),
                "n_val": int(len(va)),
                "n_test": int(len(te)),
            }
        )
    result = {
        "schema": RESULT_SCHEMA,
        "status": "ok",
        "label_column": label_col,
        "dataset": {
            "sha256": manifest["sha256"],
            "rows": int(manifest["rows"]),
            "parquet_file": manifest["parquet_file"],
        },
        "rule_hash": manifest.get("rule_hash"),
        "versions": versions,
        "folds": fold_results,
    }
    (output_dir / "results.json").write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return result


def resolve_dataset_dir(path: str | Path) -> Path:
    """Locate the mounted dataset on Kaggle's current /kaggle/input layout."""
    p = Path(path)
    if p.exists():
        return p
    root = Path("/kaggle/input")
    if root.exists():
        matches = sorted(root.rglob("dataset_manifest.json"))
        if matches:
            return matches[0].parent
        for cand in sorted(root.rglob(p.name)):
            if cand.is_dir():
                return cand
    return p


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset-dir", default="/kaggle/input/yukacta-wave6-9assets-4h-trainval")
    ap.add_argument("--output-dir", default="/kaggle/working")
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--folds", default=None)
    ap.add_argument("--label-col", default="ret_h24")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    dataset_dir = resolve_dataset_dir(args.dataset_dir)
    output_dir = Path(args.output_dir)
    manifest = load_manifest(dataset_dir, Path(args.manifest) if args.manifest else None)
    df = validate_dataset(dataset_dir, manifest)
    folds = load_and_validate_folds(dataset_dir, Path(args.folds) if args.folds else None)
    if args.dry_run:
        report = run_dry_run(df, folds, manifest, output_dir)
        print(json.dumps({"status": report["status"], "n_folds": report["n_folds"]}))
        return 0
    result = run_fit(df, folds, manifest, output_dir, args.label_col)
    print(json.dumps({"status": result["status"], "folds": len(result["folds"])}))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except Exception as exc:  # non-zero exit on any validation/fit failure
        print(f"train kernel failed: {exc}", file=sys.stderr)
        raise SystemExit(1)
