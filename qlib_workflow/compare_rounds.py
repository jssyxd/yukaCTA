#!/usr/bin/env python3
"""Compare two or more qlib round summary JSONs side by side.

This is the artefact RD-Agent / AlphaGPT consume: every optimisation round writes
``<out>/<exp_name>.json`` with the same metric keys, and this tool prints the
metric values plus the delta against the first (baseline) round and against the
best round per metric.

Usage
-----
    python qlib_workflow/compare_rounds.py \
        qlib_workflow/summaries/round0.json qlib_workflow/summaries/round1.json

    # with an explicit baseline and a metric subset
    python qlib_workflow/compare_rounds.py --baseline round0.json \
        --metrics net_sharpe,max_drawdown,total_return rounds/*.json

Exit code 0 always (it is a report, not a gate); use ``--fail-on-regression``
to make it exit 1 when a round is worse than the baseline on ``net_sharpe``.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Optional

# metric key -> (label, format, "higher is better" / "lower is better")
METRICS = [
    ("net_sharpe", "net Sharpe", "{:+.4f}", "higher"),
    ("gross_sharpe", "gross Sharpe", "{:+.4f}", "higher"),
    ("total_return", "total return", "{:+.4%}", "higher"),
    ("gross_total_return", "gross total return", "{:+.4%}", "higher"),
    ("cagr", "CAGR", "{:+.4%}", "higher"),
    ("max_drawdown", "max drawdown", "{:+.4%}", "higher"),
    ("sortino", "Sortino", "{:+.4f}", "higher"),
    ("profit_factor", "profit factor", "{:.3f}", "higher"),
    ("hit_rate", "hit rate", "{:.4f}", "higher"),
    ("exposure", "exposure", "{:.4f}", "higher"),
    ("turnover", "turnover (total)", "{:.4f}", "lower"),
    ("turnover_per_bar", "turnover / bar", "{:.6f}", "lower"),
    ("n_trades", "trades", "{:d}", "lower"),
    ("ts_ic", "time-series IC", "{:+.5f}", "higher"),
    ("sub_window_profit_fraction", "sub-window win frac", "{:.3f}", "higher"),
]

COST_KEYS = [("fee_bps", "fee (bps)", "{:.2f}"), ("slippage_bps", "slippage (bps)", "{:.2f}")]


def load(path: str) -> dict:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(path)
    with p.open() as f:
        return json.load(f)


def fmt(value, spec: str) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return "n/a"
    try:
        return spec.format(value)
    except (TypeError, ValueError):
        return str(value)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("summaries", nargs="+", help="round summary JSON files")
    ap.add_argument("--baseline", default="", help="which file is the baseline (default: the first)")
    ap.add_argument("--metrics", default="", help="comma separated subset of metric keys")
    ap.add_argument("--json", action="store_true", help="also print the comparison as JSON")
    ap.add_argument("--fail-on-regression", action="store_true",
                    help="exit 1 if any round has a lower net_sharpe than the baseline")
    args = ap.parse_args(argv)

    rounds = [(Path(p).stem, load(p)) for p in args.summaries]
    if len(rounds) < 2:
        print("need at least two round summaries to compare", file=__import__("sys").stderr)
        return 2

    baseline_idx = 0
    if args.baseline:
        for i, (name, _) in enumerate(rounds):
            if name == Path(args.baseline).stem or str(args.baseline).endswith(name):
                baseline_idx = i
                break

    metric_list = METRICS
    if args.metrics:
        wanted = [m.strip() for m in args.metrics.split(",") if m.strip()]
        metric_list = [m for m in METRICS if m[0] in wanted] or [(k, k, "{}", "higher") for k in wanted]

    base_metrics: Dict[str, object] = rounds[baseline_idx][1].get("metrics", {})

    name_w = max(len(n) for n, _ in rounds) + 2
    header = "metric".ljust(26) + "".join(n.rjust(name_w) for n, _ in rounds)
    print(f"baseline: {rounds[baseline_idx][0]}")
    print(header)
    print("-" * len(header))

    # configuration row (costs) so a diff is never read without its assumptions
    for key, label, spec in COST_KEYS:
        vals = [r.get("costs", {}).get(key) for _, r in rounds]
        print(label.ljust(26) + "".join(fmt(v, spec).rjust(name_w) for v in vals))

    deltas = {}
    for key, label, spec, direction in metric_list:
        vals = []
        for _, r in rounds:
            v = r.get("metrics", {}).get(key)
            vals.append(v)
        base = base_metrics.get(key)
        cells = []
        for i, v in enumerate(vals):
            cell = fmt(v, spec)
            if i == baseline_idx:
                cells.append(cell)
                continue
            if v is not None and base is not None and not (
                isinstance(v, float) and math.isnan(v)
            ) and not (isinstance(base, float) and math.isnan(base)):
                d = float(v) - float(base)
                better = (d > 0) if direction == "higher" else (d < 0)
                mark = "+" if better else "-"
                cell = f"{cell} ({mark}{abs(d):.4g})"
            cells.append(cell)
        deltas[key] = [
            None if v is None or (isinstance(v, float) and math.isnan(v)) else float(v) for v in vals
        ]
        print(label.ljust(26) + "".join(c.rjust(name_w) for c in cells))

    # best round per metric
    print()
    print("best round per metric:")
    for key, label, spec, direction in metric_list:
        vals = deltas.get(key, [])
        best_i, best_v = None, None
        for i, v in enumerate(vals):
            if v is None:
                continue
            if best_v is None or (v > best_v if direction == "higher" else v < best_v):
                best_i, best_v = i, v
        if best_i is not None:
            print(f"  {label:26s} {rounds[best_i][0]}  {fmt(best_v, spec)}")

    # cost sensitivity table (if present)
    print()
    print("cost sensitivity (net Sharpe by cost multiple):")
    for name, r in rounds:
        sens = r.get("costs", {}).get("cost_sensitivity", {})
        if sens:
            cells = " ".join(f"x{k}={fmt(v, '{:+.3f}')}" for k, v in sorted(sens.items()))
            print(f"  {name:26s} {cells}")

    if args.json:
        print()
        print(json.dumps(
            {
                "baseline": rounds[baseline_idx][0],
                "rounds": [n for n, _ in rounds],
                "metrics": deltas,
            },
            indent=2,
            default=str,
        ))

    if args.fail_on_regression:
        base = deltas.get("net_sharpe", [None] * len(rounds))[baseline_idx]
        if base is not None:
            for i, (name, _) in enumerate(rounds):
                v = deltas.get("net_sharpe", [None] * len(rounds))[i]
                if v is not None and v < base:
                    print(f"REGRESSION: {name} net_sharpe {v:.4f} < baseline {base:.4f}", file=__import__("sys").stderr)
                    return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
