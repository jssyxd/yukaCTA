#!/usr/bin/env python3
"""Regression tests for timeframe-aware annualisation and 4h reconciliation."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from yuka.metrics import periods_per_year_for_timeframe  # noqa: E402
from yuka.nautilus.ledger import run_share_ledger  # noqa: E402
from yuka.nautilus.costs import CostModel  # noqa: E402


def test_annualization_by_timeframe():
    assert periods_per_year_for_timeframe("1h") == 8760
    assert periods_per_year_for_timeframe("4h") == 2190
    assert periods_per_year_for_timeframe("1d") == 365


def test_share_ledger_uses_supplied_periods_per_year():
    idx = pd.date_range("2024-01-01", periods=8, freq="4h", tz="UTC")
    frame = pd.DataFrame(
        {
            "open": np.linspace(100, 107, 8),
            "high": np.linspace(101, 108, 8),
            "low": np.linspace(99, 106, 8),
            "close": np.linspace(100, 107, 8),
            "volume": np.ones(8),
            "ts_event_ms": (idx.asi8 // 1_000_000) - 4 * 3600 * 1000,
            "ts_init_ms": idx.asi8 // 1_000_000,
        },
        index=idx,
    )
    target = pd.Series([1, 1, -1, -1, 0, 0, 1, 1], index=idx, dtype=float)
    fund = pd.DataFrame({"funding_ms": [int(idx[0].value // 1_000_000)], "funding": [0.0001]})
    a = run_share_ledger(frame, target, funding_events=fund, cost_model=CostModel(), periods_per_year=2190)
    b = run_share_ledger(frame, target, funding_events=fund, cost_model=CostModel(), periods_per_year=8760)
    assert "net_returns" in a and len(a["net_returns"]) == 8
    # Same return series, different annualisation; 8760/2190 = 4 -> sqrt(4)=2x Sharpe.
    ratio = b["metrics"]["sharpe"] / a["metrics"]["sharpe"]
    assert abs(ratio - 2.0) < 1e-9, ratio


def main() -> int:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"all {len(tests)} timeframe tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
