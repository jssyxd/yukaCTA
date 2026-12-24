"""Wave 5 Nautilus execution/reconciliation checks (pre-holdout only).

Run directly::

    python src/yuka/test_wave5_nautilus.py

Plain asserts, no pytest.  Covers:
1. Wave 5 1h/4h governed bar timing, visibility and holdout boundary;
2. slice-boundary mark-to-market (last bar not dropped/leaked, position MTM);
3. Nautilus vs share-ledger reconciliation on Wave 5 BTCUSDT/XRPUSDT slices.
"""

from __future__ import annotations

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.dirname(_HERE)
sys.path = [p for p in sys.path if os.path.abspath(p or os.getcwd()) != _HERE]
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from yuka.data import load_governed_bars  # noqa: E402
from yuka.nautilus.bars import visible_frame, wrangle_frame  # noqa: E402
from yuka.nautilus.costs import CostModel  # noqa: E402
from yuka.nautilus.ledger import run_share_ledger  # noqa: E402
from yuka.nautilus.runner import _count_order_fills, run_slice  # noqa: E402
from yuka.nautilus.strategy import run_nautilus_backtest, runtime_info  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
LAKE = str(REPO / "data" / "wave5" / "governed")
AUX = str(REPO / "data" / "wave5" / "aux")
HOLDOUT_START_MS = 1766188800000


def make_wrangled_frame(n: int = 5, step_ms: int = 3_600_000) -> pd.DataFrame:
    close_ms = np.arange(1, n + 1, dtype="int64") * step_ms + 1_700_000_000_000
    close_ms = (close_ms // step_ms) * step_ms
    open_ms = close_ms - step_ms
    close = np.array([100.0 + 2.0 * k for k in range(n)], dtype="float64")
    open_ = np.concatenate([[100.0], close[:-1]])
    high = np.maximum(open_, close) + 1.0
    low = np.minimum(open_, close) - 1.0
    idx = pd.DatetimeIndex(
        pd.to_datetime(close_ms, unit="ms", utc=True), name="close_time"
    )
    return pd.DataFrame(
        {
            "ts_event_ms": open_ms,
            "ts_init_ms": close_ms,
            "ts_event_ns": open_ms * 1_000_000,
            "ts_init_ns": close_ms * 1_000_000,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": np.full(n, 1e9),
        },
        index=idx,
    )


def test_wave5_timing_visibility_and_holdout_boundary() -> None:
    for symbol in ("BTCUSDT", "XRPUSDT"):
        for tf, step in (("1h", 3_600_000), ("4h", 14_400_000)):
            frame = wrangle_frame(
                symbol, tf,
                start="2025-09-01T00:00:00Z",
                end="2025-09-08T00:00:00Z",
                lake_dir=LAKE, aux_dir=AUX,
            )
            assert len(frame) > 5
            closes = frame["ts_init_ms"].to_numpy(dtype="int64")
            opens = frame["ts_event_ms"].to_numpy(dtype="int64")
            assert np.all(closes - opens == step), (symbol, tf)
            assert np.all(opens % step == 0)
            assert np.all(closes == (frame.index.asi8 // 1_000_000))
            # Row t cannot see t+1.
            mid = len(frame) // 2
            vis = visible_frame(frame, int(closes[mid]))
            assert len(vis) == mid + 1
            assert int(vis["ts_init_ms"].max()) == int(closes[mid])
            # A still-future last bar is not visible before its close.
            assert int(closes.max()) <= int(pd.Timestamp.now(tz="UTC").value // 1_000_000)
            # Half-open [start, end) on bar-close timestamps.
            assert frame.index[0] >= pd.Timestamp("2025-09-01T00:00:00Z")
            assert frame.index[-1] < pd.Timestamp("2025-09-08T00:00:00Z")

    # Holdout boundary: the last pre-holdout 1h bar opens 23:00 and closes at
    # 2025-12-20T00:00:00Z.  load_governed_bars (inclusive) must include it and
    # never include any bar opening at/after holdout start.
    g = load_governed_bars(
        "BTCUSDT", "1h",
        start="2025-12-19T15:00:00Z",
        end="2025-12-20T00:00:00Z",
        lake_dir=LAKE, aux_dir=AUX,
    )
    assert len(g) >= 1
    assert g.index[-1] == pd.Timestamp("2025-12-20T00:00:00Z")
    open_ms = (g.index.asi8 // 1_000_000) - 3_600_000
    assert int(open_ms.max()) < HOLDOUT_START_MS
    assert int(open_ms.max()) == int(pd.Timestamp("2025-12-19T23:00:00Z").value // 1_000_000)
    # Funding/OI coverage is attached from Wave 5 aux files.
    assert g["oi"].notna().any()
    assert g["funding"].notna().any()


def test_split_fill_order_count_dedup() -> None:
    fills = pd.DataFrame(
        {
            "client_order_id": ["O-1", "O-1", "O-2", "O-3", "O-3", ""],
            "notional": [100.0, 20.0, 50.0, 30.0, 10.0, 5.0],
        }
    )
    assert _count_order_fills(fills) == 4  # 3 distinct ids + 1 empty-id fill
    assert _count_order_fills(fills.iloc[:5]) == 3
    assert _count_order_fills(pd.DataFrame()) == 0


def test_slice_boundary_mark_to_market() -> None:
    frame = make_wrangled_frame(5, 3_600_000)
    last_close = float(frame["close"].iloc[-1])
    prev_close = float(frame["close"].iloc[-2])
    assert last_close > prev_close
    target = pd.Series([0.0, 1.0, 1.0, 1.0, 1.0], index=frame.index)
    events = pd.DataFrame(
        {"funding_ms": [int(frame["ts_init_ms"].iloc[2])], "funding": [0.0001]}
    )
    ledger = run_share_ledger(
        frame, target, funding_events=events, cost_model=CostModel(),
        starting_balance=100000.0,
    )
    last = ledger["records"].iloc[-1]
    assert int(last["ts_init_ms"]) == int(frame["ts_init_ms"].iloc[-1])
    assert float(last["position_qty"]) > 0.0
    expected_eq = float(last["balance_usdt"]) + float(last["unrealized_pnl_usdt"])
    assert abs(float(last["equity_usdt"]) - expected_eq) < 1e-6
    # The last bar's mark-to-market gain over the previous bar is present.
    prev = ledger["records"].iloc[-2]
    qty = float(prev["position_qty"])
    gain_expected = qty * (last_close - prev_close)
    gain_actual = float(last["equity_usdt"]) - float(prev["equity_usdt"])
    assert abs(gain_actual - gain_expected) < 1e-6, (gain_actual, gain_expected)
    # No trade is executed on the last bar (no next open in the slice).
    assert len(ledger["fills"]) == 1
    assert int(ledger["fills"]["ts_event_ms"].iloc[-1]) < int(frame["ts_init_ms"].iloc[-1])

    if runtime_info().get("available"):
        naut = run_nautilus_backtest(
            frame, target, symbol="BTCUSDT", timeframe="1h",
            cost_model=CostModel(), funding_events=events,
            starting_balance=100000.0,
        )
        rec = naut["records"]
        assert len(rec) == len(frame)
        assert int(rec["ts_init_ms"].iloc[-1]) == int(frame["ts_init_ms"].iloc[-1])
        assert len(naut["fills"]) == 1
        assert abs(float(rec["equity_usdt"].iloc[-1]) - float(last["equity_usdt"])) < 1e-4
        assert abs(float(rec["position_fraction"].iloc[-1]) - float(last["position_fraction"])) < 1e-6

        # A target change on the last bar must not execute/leak.
        target2 = pd.Series([0.0, 1.0, 1.0, 1.0, 0.0], index=frame.index)
        naut2 = run_nautilus_backtest(
            frame, target2, symbol="BTCUSDT", timeframe="1h",
            cost_model=CostModel(), funding_events=events,
            starting_balance=100000.0,
        )
        ledger2 = run_share_ledger(
            frame, target2, funding_events=events, cost_model=CostModel(),
            starting_balance=100000.0,
        )
        assert len(naut2["fills"]) == len(ledger2["fills"]) == 1
        assert float(naut2["records"]["position_qty"].iloc[-1]) > 0.0


def test_wave5_nautilus_parity_slices() -> None:
    if not runtime_info().get("available"):
        print(f"  (skip Nautilus parity: {runtime_info().get('error')})")
        return
    for symbol in ("BTCUSDT", "XRPUSDT"):
        for tf in ("4h", "1h"):
            result = run_slice(
                symbol, tf,
                start="2025-09-01T00:00:00Z",
                end="2025-09-08T00:00:00Z",
                fold_name="wave5_test",
                lake_dir=LAKE, aux_dir=AUX,
                path="rule", lookback=24, sizing="full", max_leverage=1.0,
                cost_model=CostModel(),
                include_cost_ladder=False, include_nautilus=True,
            )
            assert result["n_bars"] > 5
            assert result["nautilus"]["available"] is True
            recon = result["reconciliation"]
            assert recon["unit_tape"]["passed"] is True, (symbol, tf, recon["unit_tape"])
            assert recon["full_strategy"]["passed"] is True, (symbol, tf, recon["full_strategy"])
            assert recon["passed"] is True
            assert result["nautilus"]["metrics"]["bars_seen"] == result["n_bars"]
            assert result["nautilus"]["metrics"]["n_trades"] == result["reference_ledger"]["n_trades"]
            # No holdout timestamp can appear.
            assert result["window_end_utc"] < "2025-12-20 00:00:00+00:00"


def main() -> int:
    tests = [
        test_wave5_timing_visibility_and_holdout_boundary,
        test_split_fill_order_count_dedup,
        test_slice_boundary_mark_to_market,
        test_wave5_nautilus_parity_slices,
    ]
    failed = 0
    for fn in tests:
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL {fn.__name__}: {type(exc).__name__}: {exc}")
    if failed:
        print(f"\n{failed}/{len(tests)} test(s) failed")
        return 1
    print(f"\nall {len(tests)} Wave 5 Nautilus tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
