#!/usr/bin/env python
"""Self-contained checks for :mod:`tools.trial_ledger`.

Run directly::

    python tools/test_trial_ledger.py

Plain asserts only - no pytest needed.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))

import trial_ledger as tl  # noqa: E402

FAILURES: list[str] = []


def _check(cond: bool, msg: str) -> None:
    if not cond:
        FAILURES.append(msg)
        print(f"  FAIL: {msg}")


def test_append_and_summarize() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "r.jsonl"
        for i in range(5):
            tl.append_trial(
                p,
                round_id="r",
                symbol="BTCUSDT",
                params={"k": i, "theta": 0.0, "hold": 1},
                train_sharpe=0.5 + i,
                train_net_sharpe=-1.0 + i,
                turnover_per_bar=0.01 * (i + 1),
                coverage=0.9,
                pass_filters=(i == 4),
                promoted=False,
            )
        tl.append_promotion(p, round_id="r", trial_id="r-0004", reason="rule")

        s = tl.summarize(p)
        _check(s["rows_in_file"] == 6, f"rows_in_file should be 6, got {s['rows_in_file']}")
        _check(s["n_trials"] == 5, f"n_trials should be 5, got {s['n_trials']}")
        _check(s["n_promotion_rows"] == 1, "one promotion row expected")
        _check(s["corrupt_lines"] == 0, "no corrupt lines expected")
        _check(len(s["trial_sharpes"]) == 5, "5 trial sharpes expected")
        _check(abs(s["trial_sharpe_mean"] - 1.0) < 1e-12, f"mean should be 1.0, got {s['trial_sharpe_mean']}")
        _check(s["best_trial"]["trial_id"] == "r-0004", "best trial must be the last one")
        _check(s["best_trial"]["promoted"] is True, "promotion must be applied on read")
        _check(s["promoted"] == ["r-0004"], f"promoted list wrong: {s['promoted']}")
        _check(s["n_passing_filters"] == 1, "one candidate should pass filters")
        print("  test_append_and_summarize ok")


def test_ids_are_unique_and_ordered() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "r.jsonl"
        ids = []
        for i in range(4):
            rec = tl.append_trial(
                p,
                round_id="r",
                symbol="BTCUSDT",
                params={"k": i},
                train_sharpe=0.0,
                train_net_sharpe=0.0,
                turnover_per_bar=0.0,
                coverage=1.0,
                pass_filters=False,
            )
            ids.append(rec["trial_id"])
        _check(ids == ["r-0000", "r-0001", "r-0002", "r-0003"], f"ids wrong: {ids}")
        print("  test_ids_are_unique_and_ordered ok")


def test_non_finite_becomes_null() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "r.jsonl"
        tl.append_trial(
            p,
            round_id="r",
            symbol="BTCUSDT",
            params={"k": 0},
            train_sharpe=float("nan"),
            train_net_sharpe=float("-inf"),
            turnover_per_bar=0.0,
            coverage=1.0,
            pass_filters=False,
        )
        rows, corrupt = tl.read_rows(p)
        _check(corrupt == 0, "NaN must be written as null, not as invalid JSON")
        _check(rows[0]["train_sharpe"] is None, "NaN must become null")
        _check(rows[0]["train_net_sharpe"] is None, "-inf must become null")
        s = tl.summarize(p)
        _check(s["n_trials"] == 1, "the row still counts as a trial")
        _check(s["best_trial"] is None, "no finite sharpe -> no best trial")
        print("  test_non_finite_becomes_null ok")


def test_torn_line_is_reported_not_fatal() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "r.jsonl"
        tl.append_trial(
            p, round_id="r", symbol="BTCUSDT", params={"k": 0},
            train_sharpe=0.1, train_net_sharpe=0.1,
            turnover_per_bar=0.0, coverage=1.0, pass_filters=False,
        )
        with open(p, "a", encoding="utf-8") as fh:
            fh.write('{"record_type": "trial", "trial_id": "r-0001", "tra')
        s = tl.summarize(p)
        _check(s["n_trials"] == 1, "the good row must still be read")
        _check(s["corrupt_lines"] == 1, f"the torn line must be counted, got {s['corrupt_lines']}")
        print("  test_torn_line_is_reported_not_fatal ok")


def test_required_fields_present() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "r.jsonl"
        rec = tl.append_trial(
            p, round_id="r", symbol="BTCUSDT", params={"k": 0},
            train_sharpe=0.1, train_net_sharpe=0.1,
            turnover_per_bar=0.0, coverage=1.0, pass_filters=True,
        )
        for f in tl.TRIAL_FIELDS:
            _check(f in rec, f"missing required ledger field {f}")
        print("  test_required_fields_present ok")


def test_failed_kaggle_run_is_counted() -> None:
    """A failed/timeout run has no metrics but still consumes the trial budget."""
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "r.jsonl"
        tl.append_trial(
            p,
            round_id="r",
            symbol="BTCUSDT",
            params={"model": "lgbm", "fold": 0},
            status="failed",
            error="kernel timeout",
            kernel_slug="jssyxd/yuka-lgbm-wf",
            kernel_version="1",
        )
        s = tl.summarize(p)
        _check(s["n_trials"] == 1, f"failed run must count as trial, got {s['n_trials']}")
        _check(s["n_failed_runs"] == 1, f"failed run must be reported, got {s['n_failed_runs']}")
        _check(s["best_trial"] is None, "failed run has no Sharpe and cannot be best")
        rows, corrupt = tl.read_rows(p)
        _check(corrupt == 0 and rows[0]["status"] == "failed", "status must round-trip")
        _check(rows[0].get("kernel_slug") == "jssyxd/yuka-lgbm-wf", "kernel provenance must round-trip")
        print("  test_failed_kaggle_run_is_counted ok")


def main() -> int:
    for fn in (
        test_append_and_summarize,
        test_ids_are_unique_and_ordered,
        test_non_finite_becomes_null,
        test_torn_line_is_reported_not_fatal,
        test_required_fields_present,
        test_failed_kaggle_run_is_counted,
    ):
        print(fn.__name__)
        fn()
    if FAILURES:
        print(f"\n{len(FAILURES)} failure(s)")
        return 1
    print("\nall trial_ledger tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
