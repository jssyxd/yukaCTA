#!/usr/bin/env python3
"""Kaggle CLI wrapper, output validator and trial-ledger bridge.

All authenticated commands use the W1-preflight pattern::

    env -u KAGGLE_API_TOKEN kaggle <command> ...

The stale ``KAGGLE_API_TOKEN`` environment variable overrides
``~/.kaggle/access_token``; stripping it makes the file token effective.  No
token value is ever read, printed or stored by this module.

Local default mode is a dry run: validate metadata templates, run
``kaggle/kernel/train.py --dry-run`` against a tiny synthetic staging dataset,
and never invoke the network or fit LightGBM.  Mutating helpers exist for the
documented smoke/future flow and are not called by the CLI.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

REPO = Path(__file__).resolve().parent.parent
for _p in (REPO / "src", REPO / "tools"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OWNER = "opclown1"
TRAINVAL_DATASET_ID = f"{OWNER}/yukacta-wave3-trainval"
TRAIN_KERNEL_ID = f"{OWNER}/yukacta-wave3-train"
SMOKE_DATASET_ID = f"{OWNER}/yukacta-wave3-smoke"
SMOKE_KERNEL_ID = f"{OWNER}/yukacta-wave3-smoke"
RESULT_SCHEMA = "yuka.wave3.train-result/1"
HOLDOUT_START = "2025-12-20T00:00:00Z"
HOLDOUT_END = "2026-12-20T00:00:00Z"
GOLDEN_TOLERANCE = 1e-6
KAGGLE_BIN = "kaggle"
SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9-]{4,48}[a-z0-9]$")
FORBIDDEN_FEATURES = {"f56", "f58", "f59", "pid", "fyear", "fmon", "tday", "symbol"}


def kaggle_command(args: Sequence[str], *, kaggle_bin: str = KAGGLE_BIN) -> list[str]:
    """Return the argv that strips the stale env token before invoking kaggle."""
    return ["env", "-u", "KAGGLE_API_TOKEN", kaggle_bin, *[str(a) for a in args]]


def run_kaggle(
    args: Sequence[str],
    *,
    dry_run: bool = True,
    kaggle_bin: str = KAGGLE_BIN,
    runner: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    cmd = kaggle_command(args, kaggle_bin=kaggle_bin)
    if dry_run:
        return {
            "command": cmd,
            "dry_run": True,
            "returncode": 0,
            "stdout": "",
            "stderr": "",
        }
    fn = runner or subprocess.run
    proc = fn(cmd, capture_output=True, text=True, check=False)
    return {
        "command": cmd,
        "dry_run": False,
        "returncode": int(proc.returncode),
        "stdout": getattr(proc, "stdout", "") or "",
        "stderr": getattr(proc, "stderr", "") or "",
    }


# --------------------------------------------------------------------------
# metadata validation
# --------------------------------------------------------------------------
def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return data


def _owner_slug(value: str, *, field: str) -> tuple[str, str]:
    if not isinstance(value, str) or "/" not in value:
        raise ValueError(f"{field} must be 'owner/slug'")
    owner, slug = value.split("/", 1)
    if "/" in slug:
        slug, version = slug.split("/", 1)
        if not version.isdigit():
            raise ValueError(f"{field} version must be numeric")
    if owner != OWNER:
        raise ValueError(f"{field} owner must be {OWNER!r}, got {owner!r}")
    if not SLUG_RE.match(slug):
        raise ValueError(f"{field} slug {slug!r} is not a valid Kaggle slug")
    return owner, slug


def validate_dataset_metadata(meta: Mapping[str, Any], *, expected_id: str | None = None) -> None:
    for key in ("id", "title", "licenses"):
        if key not in meta:
            raise ValueError(f"dataset metadata missing {key}")
    owner, slug = _owner_slug(meta["id"], field="id")
    if expected_id and meta["id"] != expected_id:
        raise ValueError(f"dataset id {meta['id']!r} != expected {expected_id!r}")
    title = meta["title"]
    if not isinstance(title, str) or not (6 <= len(title) <= 50):
        raise ValueError("dataset title must be 6-50 characters")
    licenses = meta["licenses"]
    if not isinstance(licenses, list) or len(licenses) != 1:
        raise ValueError("dataset metadata must contain exactly one license")
    item = licenses[0]
    if not isinstance(item, dict) or not isinstance(item.get("name"), str) or not item["name"]:
        raise ValueError("dataset license entry must have a name")


def validate_kernel_metadata(
    meta: Mapping[str, Any],
    *,
    kernel_dir: Path | None = None,
    expected_id: str | None = None,
) -> None:
    for key in (
        "id",
        "title",
        "code_file",
        "language",
        "kernel_type",
        "is_private",
        "enable_internet",
        "enable_gpu",
        "enable_tpu",
        "dataset_sources",
        "competition_sources",
        "kernel_sources",
        "model_sources",
    ):
        if key not in meta:
            raise ValueError(f"kernel metadata missing {key}")
    _owner_slug(meta["id"], field="id")
    if expected_id and meta["id"] != expected_id:
        raise ValueError(f"kernel id {meta['id']!r} != expected {expected_id!r}")
    title = meta["title"]
    if not isinstance(title, str) or len(title) < 5:
        raise ValueError("kernel title must be at least 5 characters")
    if meta["language"] != "python":
        raise ValueError("kernel language must be 'python'")
    if meta["kernel_type"] != "script":
        raise ValueError("kernel_type must be 'script'")
    if meta["is_private"] is not True:
        raise ValueError("kernel must be private")
    if meta["enable_internet"] is not False:
        raise ValueError("enable_internet must be explicitly false")
    if not isinstance(meta["enable_gpu"], bool) or not isinstance(meta["enable_tpu"], bool):
        raise ValueError("enable_gpu/enable_tpu must be boolean")
    code_file = meta["code_file"]
    if not isinstance(code_file, str) or not code_file.endswith(".py"):
        raise ValueError("code_file must be a single .py file")
    if kernel_dir is not None and not (Path(kernel_dir) / code_file).exists():
        raise FileNotFoundError(Path(kernel_dir) / code_file)
    sources = meta["dataset_sources"]
    if not isinstance(sources, list) or not sources:
        raise ValueError("dataset_sources must be a non-empty list")
    for src in sources:
        _owner_slug(src, field="dataset_sources")
    for key in ("competition_sources", "kernel_sources", "model_sources"):
        if meta[key] != []:
            raise ValueError(f"{key} must be an empty list")


def validate_metadata_files(kaggle_dir: str | Path | None = None) -> dict[str, Any]:
    root = Path(kaggle_dir) if kaggle_dir is not None else REPO / "kaggle"
    ds_meta_path = root / "trainval_dataset" / "dataset-metadata.json"
    kernel_dir = root / "kernel"
    k_meta_path = kernel_dir / "kernel-metadata.json"
    ds_meta = _load_json(ds_meta_path)
    k_meta = _load_json(k_meta_path)
    validate_dataset_metadata(ds_meta, expected_id=TRAINVAL_DATASET_ID)
    validate_kernel_metadata(k_meta, kernel_dir=kernel_dir, expected_id=TRAIN_KERNEL_ID)
    if TRAINVAL_DATASET_ID not in k_meta["dataset_sources"]:
        raise ValueError(
            f"kernel dataset_sources must include {TRAINVAL_DATASET_ID!r}"
        )
    return {
        "dataset_metadata": str(ds_meta_path),
        "kernel_metadata": str(k_meta_path),
        "owner": OWNER,
        "enable_internet": k_meta["enable_internet"],
    }


# --------------------------------------------------------------------------
# CLI command wrappers (only executed when dry_run=False)
# --------------------------------------------------------------------------
def dataset_create(dataset_dir: str | Path, *, dry_run: bool = True) -> dict[str, Any]:
    d = Path(dataset_dir)
    validate_dataset_metadata(_load_json(d / "dataset-metadata.json"))
    return run_kaggle(
        ["datasets", "create", "-p", str(d), "-t", "-r", "zip"], dry_run=dry_run
    )


def dataset_version(
    dataset_dir: str | Path, *, message: str, dry_run: bool = True
) -> dict[str, Any]:
    if not message or not message.strip():
        raise ValueError("dataset version message must be non-empty")
    d = Path(dataset_dir)
    validate_dataset_metadata(_load_json(d / "dataset-metadata.json"))
    return run_kaggle(
        ["datasets", "version", "-p", str(d), "-t", "-r", "zip", "-m", message],
        dry_run=dry_run,
    )


def kernel_push(kernel_dir: str | Path, *, dry_run: bool = True) -> dict[str, Any]:
    d = Path(kernel_dir)
    validate_kernel_metadata(_load_json(d / "kernel-metadata.json"), kernel_dir=d)
    return run_kaggle(["kernels", "push", "-p", str(d)], dry_run=dry_run)


def kernel_status(
    slug: str = TRAIN_KERNEL_ID, *, dry_run: bool = True
) -> dict[str, Any]:
    _owner_slug(slug, field="kernel")
    res = run_kaggle(["kernels", "status", slug], dry_run=dry_run)
    res["status"] = "complete" if res["dry_run"] else classify_kernel_status(res["stdout"] + "\n" + res["stderr"])
    return res


def kernel_logs(slug: str = TRAIN_KERNEL_ID, *, dry_run: bool = True) -> dict[str, Any]:
    _owner_slug(slug, field="kernel")
    return run_kaggle(["kernels", "logs", slug], dry_run=dry_run)


def kernel_output(
    slug: str = TRAIN_KERNEL_ID, *, output_dir: str | Path, dry_run: bool = True
) -> dict[str, Any]:
    _owner_slug(slug, field="kernel")
    out = Path(output_dir)
    if not dry_run:
        out.mkdir(parents=True, exist_ok=True)
    return run_kaggle(
        ["kernels", "output", slug, "-p", str(out)], dry_run=dry_run
    )


def classify_kernel_status(text: str) -> str:
    low = (text or "").lower()
    if re.search(r"\bcomplete\b", low):
        return "complete"
    if re.search(r"\b(error|failed|canceled|cancelled)\b", low):
        return "error"
    if re.search(r"\b(running|queued|pending|starting)\b", low):
        return "pending"
    return "unknown"


def wait_for_kernel(
    slug: str = TRAIN_KERNEL_ID,
    *,
    timeout_s: float = 3600.0,
    poll_s: float = 30.0,
    dry_run: bool = False,
    status_fn: Callable[[str], str] | None = None,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Poll status until complete/error/timeout.  Dry run returns immediately."""
    if dry_run:
        return {"status": "complete", "dry_run": True, "elapsed_s": 0.0}
    if timeout_s <= 0 or poll_s <= 0:
        raise ValueError("timeout_s and poll_s must be positive")

    def _status(_slug: str) -> str:
        if status_fn is not None:
            return status_fn(_slug)
        res = kernel_status(slug, dry_run=False)
        if res["returncode"] != 0:
            return "error"
        return res["status"]

    start = clock()
    while True:
        status = _status(slug)
        if status in {"complete", "error"}:
            return {"status": status, "dry_run": False, "elapsed_s": clock() - start}
        if clock() - start >= timeout_s:
            return {"status": "timeout", "dry_run": False, "elapsed_s": clock() - start}
        sleep(poll_s)


# --------------------------------------------------------------------------
# output schema + golden prediction parity
# --------------------------------------------------------------------------
def _load_results(output_dir: str | Path) -> dict[str, Any]:
    path = Path(output_dir) / "results.json"
    if not path.exists():
        raise FileNotFoundError(path)
    return _load_json(path)


def validate_results_schema(results: Mapping[str, Any]) -> None:
    if results.get("schema") != RESULT_SCHEMA:
        raise ValueError(f"unsupported results schema {results.get('schema')!r}")
    if results.get("status") != "ok":
        raise ValueError(f"results status must be 'ok', got {results.get('status')!r}")
    dataset = results.get("dataset")
    if not isinstance(dataset, dict) or not isinstance(dataset.get("sha256"), str) or len(dataset["sha256"]) != 64:
        raise ValueError("results.dataset.sha256 must be a 64-char sha256")
    if not isinstance(dataset.get("rows"), int) or dataset["rows"] <= 0:
        raise ValueError("results.dataset.rows must be positive")
    if not isinstance(results.get("rule_hash"), str) or not results["rule_hash"]:
        raise ValueError("results.rule_hash missing")
    versions = results.get("versions")
    if not isinstance(versions, dict) or "lightgbm" not in versions:
        raise ValueError("results.versions must include lightgbm version")
    folds = results.get("folds")
    if not isinstance(folds, list) or not folds:
        raise ValueError("results.folds must be a non-empty list")
    for i, fold in enumerate(folds):
        for key in ("fold", "model_file", "feature_names", "metrics", "golden"):
            if key not in fold:
                raise ValueError(f"fold {i} missing {key}")
        names = fold["feature_names"]
        if not isinstance(names, list) or not names:
            raise ValueError(f"fold {i} feature_names empty")
        bad = FORBIDDEN_FEATURES.intersection(names)
        if bad:
            raise ValueError(f"fold {i} contains forbidden features: {sorted(bad)}")
        golden = fold["golden"]
        if not isinstance(golden, dict) or "features" not in golden or "predictions" not in golden:
            raise ValueError(f"fold {i} golden block incomplete")
        feats = np.asarray(golden["features"], dtype=float)
        preds = np.asarray(golden["predictions"], dtype=float).reshape(-1)
        if feats.ndim != 2 or feats.shape[1] != len(names):
            raise ValueError(f"fold {i} golden feature width mismatch")
        if preds.shape[0] != feats.shape[0]:
            raise ValueError(f"fold {i} golden prediction length mismatch")
        if not np.isfinite(feats).all() or not np.isfinite(preds).all():
            raise ValueError(f"fold {i} golden values must be finite")
        metrics = fold["metrics"]
        if not isinstance(metrics, dict) or "val" not in metrics or "test" not in metrics:
            raise ValueError(f"fold {i} metrics must include val and test")


def verify_golden_parity(
    results: Mapping[str, Any],
    output_dir: str | Path | None = None,
    *,
    predictor: Callable[[str, np.ndarray], np.ndarray] | None = None,
    tolerance: float = GOLDEN_TOLERANCE,
    check_models: bool = True,
) -> dict[int, float]:
    """Recompute golden predictions and compare within ``tolerance``.

    ``predictor(model_file, features)`` may be injected in tests; otherwise
    the saved LightGBM model is loaded through ``lightgbm.Booster``.
    """
    if tolerance < 0:
        raise ValueError("tolerance must be >= 0")
    max_diffs: dict[int, float] = {}
    out = Path(output_dir) if output_dir is not None else None
    if predictor is None and not check_models:
        return max_diffs
    for i, fold in enumerate(results.get("folds", [])):
        golden = fold["golden"]
        feats = np.asarray(golden["features"], dtype=float)
        recorded = np.asarray(golden["predictions"], dtype=float).reshape(-1)
        model_file = fold["model_file"]
        if predictor is not None:
            predicted = np.asarray(predictor(model_file, feats), dtype=float).reshape(-1)
        else:
            if out is None:
                raise ValueError("output_dir required for model parity check")
            model_path = out / model_file
            if not model_path.exists():
                raise FileNotFoundError(model_path)
            import lightgbm as lgb

            booster = lgb.Booster(model_file=str(model_path))
            if list(booster.feature_name()) != list(fold["feature_names"]):
                raise ValueError(f"fold {i}: model feature order differs from artifact")
            predicted = np.asarray(booster.predict(feats), dtype=float).reshape(-1)
        if predicted.shape != recorded.shape:
            raise ValueError(f"fold {i}: golden prediction shape mismatch")
        diff = float(np.max(np.abs(predicted - recorded))) if predicted.size else 0.0
        if not np.isfinite(diff) or diff > tolerance:
            raise ValueError(
                f"fold {i}: golden prediction parity failed: max|diff|={diff} > {tolerance}"
            )
        max_diffs[int(fold.get("fold", i))] = diff
    return max_diffs


def validate_outputs(
    output_dir: str | Path,
    *,
    tolerance: float = GOLDEN_TOLERANCE,
    predictor: Callable[[str, np.ndarray], np.ndarray] | None = None,
    check_models: bool = True,
) -> dict[str, Any]:
    """Validate downloaded kernel outputs: schema, model load, golden parity."""
    results = _load_results(output_dir)
    validate_results_schema(results)
    diffs = verify_golden_parity(
        results,
        output_dir,
        predictor=predictor,
        tolerance=tolerance,
        check_models=check_models,
    )
    return {"results": results, "golden_max_diffs": diffs}


# --------------------------------------------------------------------------
# trial ledger bridge
# --------------------------------------------------------------------------
def _ledger_helpers():
    from trial_ledger import append_trial, read_trials

    return append_trial, read_trials


def enforce_trial_cap(
    ledger_path: str | Path,
    *,
    cap_total: int | None = None,
    max_new: int | None = None,
    inherited: int | None = None,
) -> int:
    """Fail before a run when the pre-registered trial budget is exhausted."""
    from yuka.ml.rule import load_rule

    inherited_n = load_rule().inherited_trials if inherited is None else int(inherited)
    _, read_trials = _ledger_helpers()
    p = Path(ledger_path)
    existing = len(read_trials(p)[0]) if p.exists() else 0
    if max_new is not None and existing >= int(max_new):
        raise ValueError(
            f"trial cap exceeded: {existing} new trials >= max_new {max_new}"
        )
    if cap_total is not None and inherited_n + existing >= int(cap_total):
        raise ValueError(
            f"trial cap exceeded: inherited {inherited_n} + existing {existing} "
            f">= cap_total {cap_total} (run would add 1)"
        )
    return existing


def append_run_record(
    ledger_path: str | Path,
    *,
    round_id: str,
    symbol: str,
    params: Mapping[str, Any],
    status: str = "ok",
    error: str | None = None,
    kernel_slug: str | None = None,
    kernel_version: str | None = None,
    dataset_hash: str | None = None,
    window_hash: str | None = None,
    role: str | None = None,
    strategy: str | None = None,
    metrics: Mapping[str, Any] | None = None,
    cap_total: int | None = None,
    max_new: int | None = None,
    inherited: int | None = None,
) -> dict[str, Any]:
    """Append one trial row, including failed/timeout kernels (null metrics)."""
    if status not in {"ok", "failed", "timeout", "running"}:
        raise ValueError(f"unsupported status {status!r}")
    existing = enforce_trial_cap(
        ledger_path,
        cap_total=cap_total,
        max_new=max_new,
        inherited=inherited,
    )
    append_trial, _ = _ledger_helpers()
    metrics = metrics or {}
    if status in {"failed", "timeout", "running"}:
        train_sharpe = train_net_sharpe = turnover = coverage = None
        pass_filters = False
    else:
        train_sharpe = metrics.get("train_sharpe")
        train_net_sharpe = metrics.get("train_net_sharpe")
        turnover = metrics.get("turnover_per_bar")
        coverage = metrics.get("coverage")
        pass_filters = bool(metrics.get("pass_filters", False))
    record = append_trial(
        ledger_path,
        round_id=round_id,
        symbol=symbol,
        params=dict(params),
        train_sharpe=train_sharpe,
        train_net_sharpe=train_net_sharpe,
        turnover_per_bar=turnover,
        coverage=coverage,
        pass_filters=pass_filters,
        promoted=False,
        status=status,
        error=error,
        kernel_slug=kernel_slug,
        kernel_version=kernel_version,
        dataset_hash=dataset_hash,
        window_hash=window_hash,
        role=role,
        strategy=strategy,
        extra={"prior_new_trials": existing},
    )
    return record


# --------------------------------------------------------------------------
# local synthetic dry run (no network, no LightGBM fit)
# --------------------------------------------------------------------------
def _write_synthetic_staging(stage_dir: Path, rule_hash: str) -> tuple[Path, Path]:
    from yuka.ml.dataset import sha256_file
    from yuka.ml.rule import load_rule

    rule = load_rule()
    n = 600
    close_times = pd.date_range(
        start="2021-12-21T21:00:00Z", periods=n, freq="1h"
    )
    rng = np.random.default_rng(20261222)
    data: dict[str, Any] = {
        "close_time": close_times,
        "symbol": ["SYNTHUSDT"] * n,
        "ready": [i >= 80 for i in range(n)],
    }
    for i in range(56):
        data[f"f{i}"] = rng.normal(size=n)
    data["f57"] = rng.uniform(0, 30, size=n)
    data["close"] = 100.0 + np.cumsum(rng.normal(0, 0.5, size=n))
    data["oi"] = rng.uniform(1, 2, size=n)
    data["funding"] = np.where(rng.random(n) < 0.125, rng.normal(0, 1e-4, size=n), np.nan)
    data["funding_count"] = (rng.random(n) < 0.125).astype(int)
    data["ret_h24"] = rng.normal(0, 0.01, size=n)
    df = pd.DataFrame(data)
    parquet = stage_dir / "train_val.parquet"
    df.to_parquet(parquet, index=False)

    def bound(idx: int) -> str:
        ts = close_times[idx] if idx < n else close_times[-1] + pd.Timedelta(hours=1)
        return ts.isoformat().replace("+00:00", "Z")

    folds = [
        {
            "fold": 0,
            "train_start": 0,
            "train_end": 120,
            "val_start": 169,
            "val_end": 289,
            "test_start": 338,
            "test_end": 458,
            "gap_bars": rule.gap_bars,
            "train_start_ts": bound(0),
            "train_end_ts": bound(120),
            "val_start_ts": bound(169),
            "val_end_ts": bound(289),
            "test_start_ts": bound(338),
            "test_end_ts": bound(458),
        }
    ]
    manifest = {
        "schema": "yuka.wave3.dataset/1",
        "kind": "history",
        "rule_hash": rule_hash,
        "holdout_start_utc": HOLDOUT_START,
        "holdout_end_utc": HOLDOUT_END,
        "history_start_utc": "2021-12-21T20:00:00Z",
        "symbols": ["SYNTHUSDT"],
        "rows": int(len(df)),
        "columns": list(df.columns),
        "min_close_utc": bound(0),
        "max_close_utc": bound(n - 1),
        "parquet_file": parquet.name,
        "sha256": sha256_file(parquet),
        "synthetic_smoke": True,
    }
    manifest_path = stage_dir / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    folds_path = stage_dir / "folds.json"
    folds_path.write_text(
        json.dumps({"rule_hash": rule_hash, "gap_bars": rule.gap_bars, "folds": folds}, indent=2) + "\n"
    )
    return manifest_path, folds_path


def local_dry_run(
    kaggle_dir: str | Path | None = None,
    *,
    work_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Validate templates and run the kernel's ``--dry-run`` on synthetic data."""
    from yuka.ml.rule import load_rule

    meta_report = validate_metadata_files(kaggle_dir)
    root = Path(kaggle_dir) if kaggle_dir is not None else REPO / "kaggle"
    train_py = root / "kernel" / "train.py"
    if not train_py.exists():
        raise FileNotFoundError(train_py)
    rule = load_rule()

    tmp_ctx = None
    if work_dir is None:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="yukacta_kaggle_dry_")
        base = Path(tmp_ctx.name)
    else:
        base = Path(work_dir)
        base.mkdir(parents=True, exist_ok=True)
    try:
        stage = base / "dataset"
        out = base / "output"
        stage.mkdir(parents=True, exist_ok=True)
        _write_synthetic_staging(stage, rule.hash)
        proc = subprocess.run(
            [
                sys.executable,
                str(train_py),
                "--dataset-dir",
                str(stage),
                "--output-dir",
                str(out),
                "--dry-run",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"kernel dry-run failed ({proc.returncode}): {proc.stderr.strip()}"
            )
        report_path = out / "dry_run_report.json"
        if not report_path.exists():
            raise RuntimeError("kernel dry-run did not write dry_run_report.json")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if report.get("status") != "dry_run" or report.get("rule_hash") != rule.hash:
            raise RuntimeError("kernel dry-run report failed validation")
        return {
            "status": "dry_run_ok",
            "metadata": meta_report,
            "kernel_report": report,
            "command": str(train_py),
            "synthetic_solo": True,
        }
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true", help="validate templates and run local synthetic dry run")
    ap.add_argument("--kaggle-dir", default=None)
    ap.add_argument("--work-dir", default=None)
    args = ap.parse_args(argv)
    try:
        report = local_dry_run(args.kaggle_dir, work_dir=args.work_dir)
    except Exception as exc:
        print(f"kaggle dry-run failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
