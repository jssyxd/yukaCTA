#!/usr/bin/env python
"""Mechanical look-ahead prover for the yukaCTA feature layer and signal head.

Method
------
Recompute the feature frame on a **truncated** bar series and check that every
feature up to the truncation point is **bit-identical** to the feature computed
on the full series.  If a feature at bar ``t`` differs between the two runs, that
feature read data from after ``t`` and must be rejected.

The comparison uses :func:`numpy.array_equal` (with ``equal_nan=True`` so that a
NaN appearing or disappearing is also flagged) — **not** ``allclose``.  A
tolerance would let a slow leak through.

The same test is applied to the published signal head
(``yuka.signal_builder.build_signal``): ``side`` / ``conf`` / ``score`` /
``tssum`` / ``tmsum`` on the truncated series must match the full-series values
up to the cut.

Usage
-----
::

    python tools/lookahead_guard.py --symbol BTCUSDT --cut 40000
    python tools/lookahead_guard.py --symbol BTCUSDT --cut 20000 --cut 40000
    python tools/lookahead_guard.py --symbol BTCUSDT --cut 40000 --json out.json

Exit codes
----------
``0``  every feature and every signal column is causal at every cut
``1``  at least one feature or signal column is **not** causal (look-ahead)
``2``  usage / data error
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from yuka.data import DEFAULT_LAKE_DIR, load_bars, load_governed_bars  # noqa: E402
from yuka.features import compute_features  # noqa: E402
from yuka.signal_builder import build_signal  # noqa: E402

DEFAULT_SPEC = REPO / "spec" / "yuka_model.json"


def _default_data_dir() -> str:
    """Find the dataset root.

    Explicit ``--data-dir`` always wins.  Otherwise: ``$YUKA_DATA_DIR``, then
    ``<repo>/data``, then the nearest ancestor ``data/`` directory that actually
    holds instrument parquet files.  The last step matters because this tool is
    normally run from a **git worktree**, where ``<repo>/data`` is gitignored and
    therefore absent while the real dataset sits in the main checkout.
    """
    env = os.environ.get("YUKA_DATA_DIR")
    if env:
        return env
    candidates = [REPO / "data"] + [p / "data" for p in REPO.parents]
    for cand in candidates:
        if cand.is_dir() and any(
            (d / "1h.parquet").exists()
            for d in cand.iterdir()
            if d.is_dir() and d.name not in ("crosscheck", "_raw")
        ):
            return str(cand)
    return str(REPO / "data")


DEFAULT_DATA_DIR = _default_data_dir()
DEFAULT_LAKE_DIR = os.environ.get("YUKA_LAKE_DIR") or DEFAULT_LAKE_DIR

#: columns of the signal frame that carry published model output.
SIGNAL_COLUMNS = ("side", "conf", "score", "tssum", "tmsum")


def _values(frame: pd.DataFrame, col: str) -> np.ndarray:
    """Column as a float64 array (NaN-preserving, dtype-independent)."""
    return np.asarray(frame[col].to_numpy(), dtype=np.float64)


def compare_frames(
    full: pd.DataFrame,
    trunc: pd.DataFrame,
    columns: Sequence[str],
) -> List[Dict[str, Any]]:
    """Compare ``full.iloc[:len(trunc)]`` with ``trunc`` column by column.

    Returns one record per column with ``causal`` (bool), ``n_diff`` and
    ``first_diff_bar`` (positional index of the first mismatch, or ``None``).
    """
    n = len(trunc)
    if n > len(full):
        raise ValueError(f"truncated frame ({n}) longer than full frame ({len(full)})")
    out: List[Dict[str, Any]] = []
    for col in columns:
        a = _values(full, col)[:n]
        b = _values(trunc, col)
        equal = np.array_equal(a, b, equal_nan=True)
        if equal:
            n_diff, first = 0, None
        else:
            mask = ~((a == b) | (np.isnan(a) & np.isnan(b)))
            n_diff = int(mask.sum())
            first = int(np.argmax(mask)) if n_diff else None
        out.append(
            {
                "column": col,
                "causal": bool(equal),
                "n_diff": n_diff,
                "first_diff_bar": first,
                "first_diff_time": (
                    str(trunc.index[first]) if first is not None else None
                ),
            }
        )
    return out


def guard(
    bars: pd.DataFrame,
    cuts: Sequence[int],
    spec_path: str,
    cfg: Dict[str, Any] | None = None,
    check_signal: bool = True,
) -> Dict[str, Any]:
    """Run the look-ahead guard for one or more cut indices.

    Returns a JSON-serialisable report with a top-level ``verdict`` of
    ``"causal"`` or ``"look_ahead_detected"``.
    """
    cfg = dict(cfg or {})
    full_feats = compute_features(bars, cfg)
    feature_cols = [c for c in full_feats.columns if c not in ("ready",)]

    full_sig = None
    if check_signal:
        full_sig = build_signal(bars, spec_path, cfg)
        sig_cols = [c for c in SIGNAL_COLUMNS if c in full_sig.columns]
    else:
        sig_cols = []

    results: List[Dict[str, Any]] = []
    for cut in cuts:
        if cut <= 0 or cut > len(bars):
            raise ValueError(f"cut {cut} out of range (1..{len(bars)})")
        sub = bars.iloc[:cut]
        trunc_feats = compute_features(sub, cfg)
        feat_report = compare_frames(full_feats, trunc_feats, feature_cols)
        entry: Dict[str, Any] = {
            "cut": int(cut),
            "cut_time": str(sub.index[-1]),
            "n_bars_compared": int(cut),
            "features": feat_report,
            "features_total": len(feat_report),
            "features_causal": sum(1 for r in feat_report if r["causal"]),
            "signal": [],
        }
        if check_signal and full_sig is not None:
            trunc_sig = build_signal(sub, spec_path, cfg)
            sig_report = compare_frames(full_sig, trunc_sig, sig_cols)
            entry["signal"] = sig_report
            entry["signal_total"] = len(sig_report)
            entry["signal_causal"] = sum(1 for r in sig_report if r["causal"])
        results.append(entry)

    bad_features = [
        (r["cut"], f["column"], f["first_diff_bar"], f["n_diff"])
        for r in results
        for f in r["features"]
        if not f["causal"]
    ]
    bad_signal = [
        (r["cut"], f["column"], f["first_diff_bar"], f["n_diff"])
        for r in results
        for f in r["signal"]
        if not f["causal"]
    ]
    causal = not bad_features and not bad_signal
    return {
        "n_bars_full": int(len(bars)),
        "first_bar": str(bars.index[0]),
        "last_bar": str(bars.index[-1]),
        "spec_path": str(spec_path),
        "cfg": cfg,
        "cuts": results,
        "violating_features": [
            {"cut": c, "column": col, "first_diff_bar": b, "n_diff": n}
            for c, col, b, n in bad_features
        ],
        "violating_signal": [
            {"cut": c, "column": col, "first_diff_bar": b, "n_diff": n}
            for c, col, b, n in bad_signal
        ],
        "verdict": "causal" if causal else "look_ahead_detected",
    }


def _print(report: Dict[str, Any], symbol: str, verbose: bool) -> None:
    print(
        f"look-ahead guard — {symbol}  "
        f"({report['n_bars_full']} bars, {report['first_bar']} -> {report['last_bar']})"
    )
    for entry in report["cuts"]:
        print(
            f"\n== cut at bar {entry['cut']} (bar close {entry['cut_time']}); "
            f"comparing {entry['n_bars_compared']} overlapping rows"
        )
        print(f"   features: {entry['features_causal']}/{entry['features_total']} causal")
        if verbose:
            for f in entry["features"]:
                flag = "ok  " if f["causal"] else "LEAK"
                extra = (
                    ""
                    if f["causal"]
                    else f"   first diff at bar {f['first_diff_bar']} "
                    f"({f['first_diff_time']}), {f['n_diff']} differing bars"
                )
                print(f"     [{flag}] {f['column']}{extra}")
        else:
            for f in entry["features"]:
                if not f["causal"]:
                    print(
                        f"     [LEAK] {f['column']}   first diff at bar "
                        f"{f['first_diff_bar']} ({f['first_diff_time']}), "
                        f"{f['n_diff']} differing bars"
                    )
        if entry["signal"]:
            print(
                f"   signal:   {entry['signal_causal']}/{entry['signal_total']} causal"
            )
            for f in entry["signal"]:
                flag = "ok  " if f["causal"] else "LEAK"
                extra = (
                    ""
                    if f["causal"]
                    else f"   first diff at bar {f['first_diff_bar']} "
                    f"({f['first_diff_time']}), {f['n_diff']} differing bars"
                )
                print(f"     [{flag}] {f['column']}{extra}")
        else:
            print("   signal:   (skipped)")

    print()
    if report["verdict"] == "causal":
        total = sum(e["features_total"] + e.get("signal_total", 0) for e in report["cuts"])
        print(
            f"VERDICT: CAUSAL — all {total} feature/signal columns are bit-identical "
            f"up to every cut ({len(report['cuts'])} cut(s))."
        )
    else:
        print("VERDICT: LOOK-AHEAD DETECTED")
        for v in report["violating_features"]:
            print(
                f"  feature {v['column']} @ cut {v['cut']}: first diff at bar "
                f"{v['first_diff_bar']} ({v['n_diff']} bars)"
            )
        for v in report["violating_signal"]:
            print(
                f"  signal  {v['column']} @ cut {v['cut']}: first diff at bar "
                f"{v['first_diff_bar']} ({v['n_diff']} bars)"
            )
        print("  These columns read the future and must be rejected.")


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Prove (mechanically) that the feature layer and signal head "
        "do not read the future."
    )
    ap.add_argument("--symbol", default="BTCUSDT")
    ap.add_argument(
        "--cut",
        type=int,
        action="append",
        dest="cuts",
        help="bar index to truncate at (repeatable; default 20000 40000 55000)",
    )
    ap.add_argument(
        "--source",
        choices=["governed", "legacy"],
        default="governed",
        help="governed = Bybit governed lake (default); legacy = old data/ cache",
    )
    ap.add_argument("--lake-dir", default=DEFAULT_LAKE_DIR)
    ap.add_argument("--data-dir", default=None,
                    help="legacy dataset root (only with --source legacy)")
    ap.add_argument("--spec", default=str(DEFAULT_SPEC))
    ap.add_argument("--pid-mode", default="marginalize")
    ap.add_argument("--skip-signal", action="store_true", help="features only")
    ap.add_argument("--json", default=None, help="write the full report here")
    ap.add_argument("--verbose", action="store_true", help="print every feature")
    args = ap.parse_args(argv)

    try:
        if args.source == "governed":
            bars = load_governed_bars(args.symbol, lake_dir=args.lake_dir)
        else:
            bars = load_bars(args.symbol, data_dir=args.data_dir or DEFAULT_DATA_DIR)
    except Exception as exc:  # pragma: no cover - environment failure
        print(f"error: cannot load bars for {args.symbol}: {exc}", file=sys.stderr)
        return 2
    if not len(bars):
        print(f"error: no bars for {args.symbol}", file=sys.stderr)
        return 2
    n = len(bars)
    cuts = args.cuts or sorted({max(1, n // 4), max(1, n // 2), max(1, (3 * n) // 4), max(1, n - 1)})

    cfg = {"pid_mode": args.pid_mode}
    try:
        report = guard(
            bars,
            cuts,
            args.spec,
            cfg,
            check_signal=not args.skip_signal,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    report["symbol"] = args.symbol
    _print(report, args.symbol, args.verbose)
    if args.json:
        out = Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=1), encoding="utf-8")
        print(f"report written to {out}")
    return 0 if report["verdict"] == "causal" else 1


if __name__ == "__main__":
    raise SystemExit(main())
