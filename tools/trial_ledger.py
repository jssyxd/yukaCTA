#!/usr/bin/env python
"""Append-only trial ledger for the Credal deflated-Sharpe correction.

The reviewer's deflation needs two things that nothing used to record: the
**true search size** and the **dispersion of the trial Sharpes**.  This module
is the record of both.

File format
-----------
JSON Lines, one JSON object per line, append-only, never rewritten.

Every *trial* row carries::

    {"record_type": "trial", "trial_id", "ts", "symbol", "params",
     "train_sharpe", "train_net_sharpe", "turnover_per_bar", "coverage",
     "pass_filters", "promoted", ...}

``promoted`` is ``true`` **only** for a trial that passed the pre-registered
selection rule (``spec/selection_rule.md``).

Because the file is strictly append-only, promotion cannot be written back into
the trial row that was appended while the search was still running.  The
incumbent is therefore recorded by appending one extra row::

    {"record_type": "promotion", "trial_id": "<incumbent>", "ts": ...,
     "round_id": ..., "reason": ...}

Readers treat ``record_type`` ``"trial"`` (or a missing ``record_type``) as a
trial and apply promotion rows on top.  ``n_trials`` is the number of **trial**
rows, never the number of file lines; the summary prints both so the arithmetic
is checkable.

Crash safety
------------
Each append opens the file in append mode, writes exactly one line, flushes and
``os.fsync``s.  A crash can therefore lose at most the trial currently being
evaluated, and can never corrupt an earlier row.  A torn final line is reported
as ``corrupt_lines`` rather than silently dropped.

Usage
-----
::

    python tools/trial_ledger.py --summary spec/trials/w2-btc.jsonl
    python tools/trial_ledger.py --summary spec/trials/w2-btc.jsonl --json out.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

REPO = Path(__file__).resolve().parent.parent
DEFAULT_LEDGER_DIR = REPO / "spec" / "trials"

TRIAL_FIELDS = (
    "trial_id",
    "ts",
    "symbol",
    "params",
    "train_sharpe",
    "train_net_sharpe",
    "turnover_per_bar",
    "coverage",
    "pass_filters",
    "promoted",
)


def ledger_path(round_id: str, directory: str | Path | None = None) -> Path:
    """Default ledger location: ``spec/trials/<round_id>.jsonl``."""
    base = Path(directory) if directory else DEFAULT_LEDGER_DIR
    return base / f"{round_id}.jsonl"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def append_record(path: str | Path, record: Dict[str, Any]) -> None:
    """Append one JSON object as a single line, crash-safely."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, sort_keys=True, allow_nan=False)
    with open(p, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def append_trial(
    path: str | Path,
    *,
    round_id: str,
    symbol: str,
    params: Dict[str, Any],
    train_sharpe: Optional[float] = None,
    train_net_sharpe: Optional[float] = None,
    turnover_per_bar: Optional[float] = None,
    coverage: Optional[float] = None,
    pass_filters: bool = False,
    promoted: bool = False,
    status: str = "ok",
    error: Optional[str] = None,
    kernel_slug: Optional[str] = None,
    kernel_version: Optional[str] = None,
    dataset_hash: Optional[str] = None,
    window_hash: Optional[str] = None,
    role: Optional[str] = None,
    strategy: Optional[str] = None,
    ts: Optional[str] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Append one trial row and return it.

    ``trial_id`` is assigned here as ``<round_id>-<0000>`` from the current
    number of trial rows already in the file, so ids are unique, ordered and
    stable across crashes.

    Metrics are optional so failed/timeout Kaggle runs (``status="failed"``)
    are still counted in the trial ledger, as the trial budget requires.
    """
    p = Path(path)
    n_existing = len(read_trials(p)[0]) if p.exists() else 0
    record: Dict[str, Any] = {
        "record_type": "trial",
        "trial_id": f"{round_id}-{n_existing:04d}",
        "round_id": round_id,
        "ts": ts or _now(),
        "symbol": symbol,
        "params": params,
        "train_sharpe": _num(train_sharpe),
        "train_net_sharpe": _num(train_net_sharpe),
        "turnover_per_bar": _num(turnover_per_bar),
        "coverage": _num(coverage),
        "pass_filters": bool(pass_filters),
        "promoted": bool(promoted),
        "status": status,
    }
    for key, value in (
        ("error", error),
        ("kernel_slug", kernel_slug),
        ("kernel_version", kernel_version),
        ("dataset_hash", dataset_hash),
        ("window_hash", window_hash),
        ("role", role),
        ("strategy", strategy),
    ):
        if value is not None:
            record[key] = value
    if extra:
        record.update(extra)
    append_record(p, record)
    return record


def append_promotion(
    path: str | Path,
    *,
    round_id: str,
    trial_id: str,
    reason: str,
    ts: Optional[str] = None,
) -> Dict[str, Any]:
    """Append the promotion row naming the incumbent."""
    record = {
        "record_type": "promotion",
        "round_id": round_id,
        "trial_id": trial_id,
        "ts": ts or _now(),
        "reason": reason,
    }
    append_record(path, record)
    return record


def _num(x: Any) -> Optional[float]:
    """JSON has no NaN/Inf - non-finite values become ``null``."""
    if x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def read_rows(path: str | Path) -> tuple[List[Dict[str, Any]], int]:
    """Read every parseable line. Returns ``(rows, n_corrupt_lines)``."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"no ledger at {p}")
    rows: List[Dict[str, Any]] = []
    corrupt = 0
    with open(p, "r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                corrupt += 1
    return rows, corrupt


def read_trials(path: str | Path) -> tuple[List[Dict[str, Any]], int]:
    """Trial rows with promotions applied. Returns ``(trials, n_corrupt_lines)``."""
    rows, corrupt = read_rows(path)
    trials: List[Dict[str, Any]] = []
    promotions: List[str] = []
    for r in rows:
        kind = r.get("record_type", "trial")
        if kind == "trial":
            trials.append(r)
        elif kind == "promotion":
            promotions.append(r.get("trial_id"))
    if promotions:
        promoted = set(promotions)
        for t in trials:
            t["promoted"] = t.get("trial_id") in promoted
    return trials, corrupt


def summarize(path: str | Path) -> Dict[str, Any]:
    """Everything ``tools/review_round.py`` needs, plus the audit arithmetic."""
    trials, corrupt = read_trials(path)
    rows, _ = read_rows(path)
    n_promotion = sum(1 for r in rows if r.get("record_type") == "promotion")

    net = [t["train_net_sharpe"] for t in trials if t.get("train_net_sharpe") is not None]
    gross = [t["train_sharpe"] for t in trials if t.get("train_sharpe") is not None]

    def _mean_sd(xs: Sequence[float]) -> tuple[Optional[float], Optional[float]]:
        if not xs:
            return None, None
        m = sum(xs) / len(xs)
        if len(xs) < 2:
            return m, 0.0
        var = sum((x - m) ** 2 for x in xs) / (len(xs) - 1)
        return m, math.sqrt(var)

    net_mean, net_sd = _mean_sd(net)
    gross_mean, gross_sd = _mean_sd(gross)

    best = None
    if net:
        b = max(
            (t for t in trials if t.get("train_net_sharpe") is not None),
            key=lambda t: t["train_net_sharpe"],
        )
        best = {
            "trial_id": b["trial_id"],
            "params": b.get("params"),
            "train_net_sharpe": b["train_net_sharpe"],
            "train_sharpe": b.get("train_sharpe"),
            "turnover_per_bar": b.get("turnover_per_bar"),
            "coverage": b.get("coverage"),
            "pass_filters": b.get("pass_filters"),
            "promoted": b.get("promoted"),
        }

    promoted = [t["trial_id"] for t in trials if t.get("promoted")]
    eligible = [t["trial_id"] for t in trials if t.get("pass_filters")]
    statuses: Dict[str, int] = {}
    for t in trials:
        st = str(t.get("status", "ok"))
        statuses[st] = statuses.get(st, 0) + 1

    return {
        "ledger": str(path),
        "rows_in_file": len(rows),
        "n_trials": len(trials),
        "n_failed_runs": statuses.get("failed", 0) + statuses.get("timeout", 0),
        "status_counts": statuses,
        "n_promotion_rows": n_promotion,
        "corrupt_lines": corrupt,
        "trial_sharpes": net,
        "trial_sharpes_gross": gross,
        "trial_sharpe_mean": net_mean,
        "trial_sharpe_sd": net_sd,
        "trial_sharpe_gross_mean": gross_mean,
        "trial_sharpe_gross_sd": gross_sd,
        "n_passing_filters": len(eligible),
        "promoted": promoted,
        "best_trial": best,
    }


def _fmt(x: Optional[float]) -> str:
    return "n/a" if x is None else f"{x:+.4f}"


def print_summary(s: Dict[str, Any]) -> None:
    print(f"trial ledger: {s['ledger']}")
    print(f"  rows in file        : {s['rows_in_file']}")
    print(f"  trial records       : {s['n_trials']}   <- n_trials")
    print(f"  failed/timeout runs : {s['n_failed_runs']}  {s['status_counts']}")
    print(f"  promotion records   : {s['n_promotion_rows']}")
    if s["corrupt_lines"]:
        print(f"  CORRUPT LINES       : {s['corrupt_lines']}  (unparseable, not counted)")
    print(f"  passing filters     : {s['n_passing_filters']}")
    print(f"  promoted            : {s['promoted'] or '(none)'}")
    print(
        f"  trial net Sharpe    : mean {_fmt(s['trial_sharpe_mean'])}  "
        f"sd {_fmt(s['trial_sharpe_sd'])}  (n={len(s['trial_sharpes'])})"
    )
    print(
        f"  trial gross Sharpe  : mean {_fmt(s['trial_sharpe_gross_mean'])}  "
        f"sd {_fmt(s['trial_sharpe_gross_sd'])}  (n={len(s['trial_sharpes_gross'])})"
    )
    b = s["best_trial"]
    if b:
        print(
            f"  best trial          : {b['trial_id']}  net {_fmt(b['train_net_sharpe'])}  "
            f"gross {_fmt(b['train_sharpe'])}  turnover {_fmt(b['turnover_per_bar'])}  "
            f"coverage {_fmt(b['coverage'])}  pass_filters={b['pass_filters']}  "
            f"promoted={b['promoted']}"
        )
        print(f"                        params={json.dumps(b['params'], sort_keys=True)}")
    else:
        print("  best trial          : (none - no finite train net Sharpe)")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Append-only trial ledger.")
    ap.add_argument("--summary", metavar="LEDGER.jsonl", help="summarise a ledger")
    ap.add_argument("--json", default=None, help="write the summary JSON here")
    ap.add_argument(
        "--round-id",
        default=None,
        help="with --path-only, print the default ledger path for this round",
    )
    ap.add_argument(
        "--path-only",
        action="store_true",
        help="print the default ledger path and exit",
    )
    args = ap.parse_args(argv)

    if args.path_only:
        if not args.round_id:
            print("error: --path-only needs --round-id", file=sys.stderr)
            return 2
        print(ledger_path(args.round_id))
        return 0

    if not args.summary:
        ap.print_help()
        return 2

    try:
        s = summarize(args.summary)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print_summary(s)
    if args.json:
        out = Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(s, indent=1), encoding="utf-8")
        print(f"summary written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
