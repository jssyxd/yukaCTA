#!/usr/bin/env python3
"""Monthly-cluster bootstrap lower confidence bound for pooled OOS returns.

Bar-level bootstrap on overlapping/serially correlated trade returns understates
uncertainty.  This module resamples **calendar months** with replacement: each
month is one cluster of every bar return that falls inside it.  A bootstrap
replicate draws ``n_clusters`` months with replacement, concatenates the
returns of the drawn months (so a drawn month contributes all of its bars, and
a twice-drawn month contributes them twice) and computes the replicate's mean
and annualised Sharpe.  The 5th percentile of the replicate distribution is
the one-sided 95% lower confidence bound.

The number of clusters is reported.  Fewer than ``MIN_CLUSTERS`` clusters makes
the bound unreliable: the result is labelled ``underpowered``.

Usage::

    python tools/wave5_lcb.py --returns r.json --timestamps t.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

DEFAULT_ITERATIONS = 2000
DEFAULT_SEED = 20261224
MIN_CLUSTERS = 6
LOWER_PCT = 5.0
UPPER_PCT = 95.0


def _utc_index(timestamps: Sequence[Any]) -> pd.DatetimeIndex:
    ts = pd.DatetimeIndex(pd.to_datetime(list(timestamps), utc=True))
    if ts.hasnans:
        raise ValueError("timestamps contain NaT")
    return ts


def monthly_clusters(
    returns: Sequence[float], timestamps: Sequence[Any]
) -> dict[str, np.ndarray]:
    """Group bar returns into calendar-month clusters (UTC)."""
    rets = np.asarray(list(returns), dtype=float)
    ts = _utc_index(timestamps)
    if len(rets) != len(ts):
        raise ValueError(f"returns {len(rets)} != timestamps {len(ts)}")
    keys = ts.strftime("%Y-%m")
    clusters: dict[str, list[int]] = {}
    for i, key in enumerate(keys):
        clusters.setdefault(str(key), []).append(i)
    return {k: np.asarray(v, dtype=int) for k, v in sorted(clusters.items())}


def _sharpe(values: np.ndarray, periods_per_year: float) -> float:
    if len(values) < 2:
        return float("nan")
    sd = float(np.std(values, ddof=1))
    if not math.isfinite(sd) or sd <= 0.0:
        return float("nan")
    return float(np.mean(values) / sd * math.sqrt(periods_per_year))


def monthly_cluster_bootstrap(
    returns: Sequence[float],
    timestamps: Sequence[Any],
    *,
    periods_per_year: float,
    n_iter: int = DEFAULT_ITERATIONS,
    seed: int = DEFAULT_SEED,
    min_clusters: int = MIN_CLUSTERS,
) -> dict[str, Any]:
    """Bootstrap pooled OOS returns by calendar month and return the LCB."""
    rets = np.asarray(list(returns), dtype=float)
    if len(rets) == 0:
        return {
            "n_returns": 0,
            "n_clusters": 0,
            "underpowered": True,
            "reason": "no returns",
            "n_iter": int(n_iter),
            "seed": int(seed),
        }
    clusters = monthly_clusters(rets, timestamps)
    keys = list(clusters)
    n_clusters = len(keys)
    point_mean = float(np.mean(rets))
    point_sharpe = _sharpe(rets, periods_per_year)
    if n_clusters < 2:
        return {
            "n_returns": int(len(rets)),
            "n_clusters": int(n_clusters),
            "months": keys,
            "point_mean_return_per_bar": point_mean,
            "point_sharpe": point_sharpe if math.isfinite(point_sharpe) else None,
            "lcb_mean_return_per_bar": None,
            "lcb_sharpe": None,
            "ucb_sharpe": None,
            "underpowered": True,
            "reason": f"only {n_clusters} monthly cluster(s)",
            "n_iter": int(n_iter),
            "seed": int(seed),
            "periods_per_year": float(periods_per_year),
        }
    rng = np.random.default_rng(int(seed))
    n = int(n_iter)
    idx = rng.integers(0, n_clusters, size=(n, n_clusters))
    means = np.empty(n, dtype=float)
    sharpes = np.empty(n, dtype=float)
    for b in range(n):
        picks = idx[b]
        vals = np.concatenate([rets[clusters[keys[j]]] for j in picks])
        means[b] = float(np.mean(vals))
        sharpes[b] = _sharpe(vals, periods_per_year)
    finite_sh = sharpes[np.isfinite(sharpes)]
    lcb_sharpe = float(np.percentile(finite_sh, LOWER_PCT)) if len(finite_sh) else None
    ucb_sharpe = float(np.percentile(finite_sh, UPPER_PCT)) if len(finite_sh) else None
    lcb_mean = float(np.percentile(means, LOWER_PCT))
    ucb_mean = float(np.percentile(means, UPPER_PCT))
    p_mean = float(np.mean(means))
    p_sharpe = float(np.mean(finite_sh)) if len(finite_sh) else None
    return {
        "n_returns": int(len(rets)),
        "n_clusters": int(n_clusters),
        "months": keys,
        "point_mean_return_per_bar": point_mean,
        "point_sharpe": point_sharpe if math.isfinite(point_sharpe) else None,
        "bootstrap_mean_return_per_bar": p_mean,
        "bootstrap_mean_sharpe": p_sharpe,
        "lcb_mean_return_per_bar": lcb_mean,
        "ucb_mean_return_per_bar": ucb_mean,
        "lcb_sharpe": lcb_sharpe,
        "ucb_sharpe": ucb_sharpe,
        "p_mean_sharpe_le_zero": float(np.mean(finite_sh <= 0.0)) if len(finite_sh) else None,
        "underpowered": bool(n_clusters < int(min_clusters)),
        "min_clusters": int(min_clusters),
        "n_iter": n,
        "seed": int(seed),
        "periods_per_year": float(periods_per_year),
        "method": "monthly-cluster bootstrap (calendar months, resampled with replacement)",
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--returns", required=True, help="JSON list of per-bar returns")
    ap.add_argument("--timestamps", required=True, help="JSON list of ISO timestamps")
    ap.add_argument("--periods-per-year", type=float, default=8760.0)
    ap.add_argument("--iterations", type=int, default=DEFAULT_ITERATIONS)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = ap.parse_args(argv)
    returns = json.loads(Path(args.returns).read_text(encoding="utf-8"))
    timestamps = json.loads(Path(args.timestamps).read_text(encoding="utf-8"))
    out = monthly_cluster_bootstrap(
        returns, timestamps,
        periods_per_year=args.periods_per_year,
        n_iter=args.iterations,
        seed=args.seed,
    )
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
