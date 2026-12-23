"""Tests for tools/kaggle_run.py templates, dry-run, validation and ledger."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
for _p in (REPO / "src", REPO / "tools"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

import kaggle_run as kr  # noqa: E402


def _schema_result(feature_names=("f0", "f1"), preds=((0.1,), (0.2,))):
    return {
        "schema": kr.RESULT_SCHEMA,
        "status": "ok",
        "dataset": {"sha256": "a" * 64, "rows": 10, "parquet_file": "train_val.parquet"},
        "rule_hash": "b" * 64,
        "versions": {"lightgbm": "4.7.0", "pandas": "2.3.3", "numpy": "2.4.6"},
        "folds": [
            {
                "fold": 0,
                "model_file": "model_fold0.txt",
                "feature_names": list(feature_names),
                "metrics": {"val": {"n": 2}, "test": {"n": 2}},
                "golden": {
                    "features": [[0.0, 1.0], [1.0, 0.0]],
                    "predictions": [list(p) for p in preds],
                },
            }
        ],
    }


def test_templates_validate() -> None:
    report = kr.validate_metadata_files()
    assert report["owner"] == "opclown1"
    assert report["enable_internet"] is False
    meta = kr.validate_metadata_files()
    assert kr.TRAIN_KERNEL_ID.startswith("opclown1/")


def test_metadata_validation_rejects_drift(tmp_path: Path) -> None:
    root = tmp_path / "kaggle"
    shutil.copytree(REPO / "kaggle", root)
    kp = root / "kernel" / "kernel-metadata.json"
    meta = json.loads(kp.read_text())
    meta["enable_internet"] = True
    with pytest.raises(ValueError, match="enable_internet"):
        kr.validate_kernel_metadata(meta, kernel_dir=root / "kernel")
    meta["enable_internet"] = False
    meta["id"] = "jssyxd/yukacta-wave3-train"
    with pytest.raises(ValueError, match="owner"):
        kr.validate_kernel_metadata(meta, kernel_dir=root / "kernel")
    dp = root / "trainval_dataset" / "dataset-metadata.json"
    dmeta = json.loads(dp.read_text())
    dmeta["licenses"] = [{"name": "CC0-1.0"}, {"name": "MIT"}]
    with pytest.raises(ValueError, match="exactly one license"):
        kr.validate_dataset_metadata(dmeta)


def test_command_strips_stale_token_env() -> None:
    cmd = kr.kaggle_command(["datasets", "list", "--mine"])
    assert cmd[:4] == ["env", "-u", "KAGGLE_API_TOKEN", "kaggle"]
    assert "KAGGLE_API_TOKEN=" not in " ".join(cmd)
    calls = []
    res = kr.run_kaggle(
        ["kernels", "status", kr.TRAIN_KERNEL_ID],
        dry_run=False,
        runner=lambda c, **kw: calls.append(c) or type(
            "P", (), {"returncode": 0, "stdout": 'has status "complete"', "stderr": ""}
        )(),
    )
    assert calls and calls[0][:4] == ["env", "-u", "KAGGLE_API_TOKEN", "kaggle"]
    assert res["returncode"] == 0
    dry_calls = []
    dry = kr.run_kaggle(["kernels", "push"], dry_run=True, runner=lambda *a, **k: dry_calls.append(a))
    assert dry["dry_run"] is True and not dry_calls


def test_status_and_wait_timeout() -> None:
    assert kr.classify_kernel_status('has status "complete"') == "complete"
    assert kr.classify_kernel_status("KernelWorkerStatus.ERROR") == "error"
    assert kr.classify_kernel_status("running") == "pending"
    seq = iter(["pending", "complete"])
    now = {"t": 0.0}

    def clock():
        return now["t"]

    def sleep(dt):
        now["t"] += dt

    out = kr.wait_for_kernel(
        "opclown1/yukacta-wave3-train",
        timeout_s=100,
        poll_s=10,
        status_fn=lambda slug: next(seq),
        clock=clock,
        sleep=sleep,
    )
    assert out["status"] == "complete"
    assert out["elapsed_s"] == 10.0

    now["t"] = 0.0
    timeout = kr.wait_for_kernel(
        "opclown1/yukacta-wave3-train",
        timeout_s=20,
        poll_s=10,
        status_fn=lambda slug: "pending",
        clock=clock,
        sleep=sleep,
    )
    assert timeout["status"] == "timeout"


def test_results_schema_and_golden_parity() -> None:
    res = _schema_result()
    kr.validate_results_schema(res)
    bad = _schema_result(feature_names=("f0", "f56"))
    with pytest.raises(ValueError, match="forbidden"):
        kr.validate_results_schema(bad)
    with pytest.raises(ValueError, match="schema"):
        kr.validate_results_schema({**res, "schema": "wrong"})

    def good_predictor(model_file, feats):
        return np.array([0.1, 0.2])

    diffs = kr.verify_golden_parity(res, predictor=good_predictor, tolerance=1e-6)
    assert diffs == {0: pytest.approx(0.0)}

    def bad_predictor(model_file, feats):
        return np.array([0.1, 0.5])

    with pytest.raises(ValueError, match="golden prediction parity"):
        kr.verify_golden_parity(res, predictor=bad_predictor, tolerance=1e-6)


def test_ledger_failed_timeout_and_cap(tmp_path: Path) -> None:
    ledger = tmp_path / "round1.jsonl"
    ok = kr.append_run_record(
        ledger,
        round_id="r1",
        symbol="BTCUSDT",
        params={"h": 24},
        status="ok",
        metrics={"train_net_sharpe": 1.1, "train_sharpe": 1.4},
        kernel_slug=kr.TRAIN_KERNEL_ID,
        kernel_version="2",
        dataset_hash="d" * 64,
        window_hash="w" * 64,
        role="primary",
        strategy="baseline",
    )
    failed = kr.append_run_record(
        ledger,
        round_id="r1",
        symbol="BTCUSDT",
        params={"h": 4},
        status="failed",
        error="kernel error",
        kernel_slug=kr.TRAIN_KERNEL_ID,
        kernel_version="3",
    )
    timeout = kr.append_run_record(
        ledger,
        round_id="r1",
        symbol="BTCUSDT",
        params={"h": 1},
        status="timeout",
        error="timeout",
        kernel_slug=kr.TRAIN_KERNEL_ID,
        kernel_version="4",
    )
    assert ok["status"] == "ok" and ok["train_net_sharpe"] == pytest.approx(1.1)
    assert failed["status"] == "failed" and failed["train_net_sharpe"] is None
    assert timeout["status"] == "timeout" and timeout["train_net_sharpe"] is None
    from trial_ledger import summarize

    summary = summarize(ledger)
    assert summary["n_trials"] == 3
    assert summary["n_failed_runs"] == 2
    with pytest.raises(ValueError, match="case-sensitive|cap"):
        # max_new cap reached (3 existing >= 3)
        kr.enforce_trial_cap(ledger, max_new=3)
    with pytest.raises(ValueError, match="cap"):
        kr.enforce_trial_cap(ledger, inherited=363, cap_total=366)


def test_local_dry_run_and_holdout_rejection(tmp_path: Path) -> None:
    out = kr.local_dry_run(work_dir=tmp_path / "dry")
    assert out["status"] == "dry_run_ok"
    assert out["kernel_report"]["checks"]["holdout_excluded"] is True
    assert out["kernel_report"]["schema"] == kr.RESULT_SCHEMA

    # Negative: injecting a holdout row (even with updated hash) must fail train.py.
    stage = tmp_path / "tampered"
    stage.mkdir()
    from yuka.ml.rule import load_rule

    kr._write_synthetic_staging(stage, load_rule().hash)
    pq = stage / "train_val.parquet"
    df = pd.read_parquet(pq)
    extra = df.iloc[[-1]].copy()
    extra["close_time"] = pd.Timestamp("2025-12-20T00:00:00Z")
    df2 = pd.concat([df, extra], ignore_index=True)
    df2.to_parquet(pq, index=False)
    manifest = json.loads((stage / "dataset_manifest.json").read_text())
    manifest["rows"] = int(len(df2))
    from yuka.ml.dataset import sha256_file

    manifest["sha256"] = sha256_file(pq)
    (stage / "dataset_manifest.json").write_text(json.dumps(manifest))
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO / "kaggle" / "kernel" / "train.py"),
            "--dataset-dir",
            str(stage),
            "--output-dir",
            str(tmp_path / "tampered_out"),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "holdout" in proc.stderr.lower()
