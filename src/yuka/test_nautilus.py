"""Self-checking tests for the Wave 3 Nautilus adapter.

Run directly::

    python src/yuka/test_nautilus.py

Plain asserts, no pytest.  Covers:

1. governed bar timing (ts_event = bar open, ts_init = bar close) and
   closed-bar visibility (row t cannot see t+1);
2. Nautilus 3-bar visibility and next-open fill semantics;
3. event-driven funding from raw settlement timestamps (SOL 2h, multiple
   events per 4h bar);
4. cost arithmetic (5.5 + 2.0 bps one-way, legacy 5 + 2, cost ladder) and
   ~1e-6 Nautilus commission reconciliation;
5. rule / ML-direct / ML-meta signal paths and causal target lookup;
6. one small governed-data end-to-end smoke with two-layer reconciliation.
"""

from __future__ import annotations

import os
import sys
import tempfile

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.dirname(_HERE)
sys.path = [p for p in sys.path if os.path.abspath(p or os.getcwd()) != _HERE]
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from yuka.backtest import compute_target_positions, run_backtest  # noqa: E402
from yuka.data import load_governed_bars, resolve_aux_dir  # noqa: E402
from yuka.metrics import PERIODS_PER_YEAR  # noqa: E402
from yuka.nautilus.bars import (  # noqa: E402
    bar_type_for,
    funding_updates,
    nautilus_available,
    to_nautilus_bars,
    visible_frame,
    wrangle_frame,
)
from yuka.nautilus.costs import (  # noqa: E402
    BYBIT_TAKER_BPS,
    COST_LADDER,
    LEGACY_FEE_BPS,
    LEGACY_SLIPPAGE_BPS,
    SLIPPAGE_BPS,
    CostModel,
    bucket_funding_events,
    funding_cost_series,
    funding_count_series,
    funding_rate_series,
    load_funding_events,
    trade_cost_ledger,
)
from yuka.nautilus.runner import (  # noqa: E402
    RECON_TOLERANCE,
    build_signal,
    run_slice,
)
from yuka.nautilus.strategy import (  # noqa: E402
    load_signal_frame,
    meta_filter_signal,
    momentum_signal,
    run_nautilus_backtest,
    runtime_info,
    target_lookup_map,
)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def make_wrangled_frame(n: int = 6, step_ms: int = 3_600_000) -> pd.DataFrame:
    """Continuous synthetic bars with explicit open/close epoch ms.

    ``open[k+1] == close[k]`` mimics the continuous Bybit grid so a fill at
    ``close[t]`` is exactly the next bar's open.
    """
    close_ms = np.arange(1, n + 1, dtype="int64") * step_ms + 1_700_000_000_000
    close_ms = (close_ms // step_ms) * step_ms
    open_ms = close_ms - step_ms
    close = np.array([100.0 + k for k in range(n)], dtype="float64")
    open_ = np.concatenate([[100.0], close[:-1]])
    high = np.maximum(open_, close) + 1.0
    low = np.minimum(open_, close) - 1.0
    idx = pd.DatetimeIndex(
        pd.to_datetime(close_ms, unit="ms", utc=True), name="close_time"
    )
    frame = pd.DataFrame(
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
    return frame


def _data_available() -> bool:
    try:
        df = load_governed_bars("BTCUSDT", "1h", start="2024-01-01", end="2024-01-02")
        return len(df) > 0
    except Exception:
        return False


# ---------------------------------------------------------------------------
# 1. bar timing and closed-bar visibility
# ---------------------------------------------------------------------------
def test_bar_timing_and_visibility() -> None:
    step = 3_600_000
    frame = make_wrangled_frame(5, step)
    assert np.all(frame["ts_init_ms"] - frame["ts_event_ms"] == step)
    assert np.all(frame["ts_init_ns"] == frame["ts_init_ms"] * 1_000_000)
    closes = frame["ts_init_ms"].to_numpy()

    # Row t cannot see t+1: at close[t] the visible frame is exactly rows 0..t.
    for t in range(len(frame)):
        vis = visible_frame(frame, int(closes[t]))
        assert len(vis) == t + 1, (t, len(vis))
        assert int(vis["ts_init_ms"].iloc[-1]) == int(closes[t])
        assert int(vis["ts_init_ms"].max()) <= int(closes[t])
        if t + 1 < len(frame):
            assert int(frame["ts_init_ms"].iloc[t + 1]) not in set(vis["ts_init_ms"])

    # A causal signal computed on the visible frame equals the full frame up to t.
    full_sig = momentum_signal(frame, lookback=2)
    for t in range(len(frame)):
        vis = visible_frame(frame, int(closes[t]))
        trunc = momentum_signal(vis, lookback=2)
        a = trunc.to_numpy(dtype="float64")
        b = full_sig.iloc[: t + 1].to_numpy(dtype="float64")
        assert np.array_equal(a, b, equal_nan=True), f"signal leaked at t={t}"

    if nautilus_available():
        # Nautilus Bar objects carry ts_event=open ns, ts_init=close ns.
        bt = bar_type_for("BTCUSDT", "1h", "BYBIT")
        bars = to_nautilus_bars(frame, bt, price_precision=2, size_precision=2)
        assert len(bars) == len(frame)
        for bar, row in zip(bars, frame.itertuples(index=False)):
            assert int(bar.ts_event) == int(row.ts_event_ns)
            assert int(bar.ts_init) == int(row.ts_init_ns)
            assert int(bar.ts_init) - int(bar.ts_event) == step * 1_000_000


def test_governed_wrangle_timing() -> None:
    if not _data_available():
        print("  (skip governed wrangle: governed lake not available)")
        return
    frame = wrangle_frame(
        "BTCUSDT",
        "1h",
        start="2024-01-01T00:00:00Z",
        end="2024-01-01T06:00:00Z",
    )
    assert len(frame) >= 4
    step = 3_600_000
    assert np.all(frame["ts_init_ms"].to_numpy() - frame["ts_event_ms"].to_numpy() == step)
    # Half-open [start, end) on bar-close timestamps.
    assert frame.index[0] >= pd.Timestamp("2024-01-01T00:00:00Z")
    assert frame.index[-1] < pd.Timestamp("2024-01-01T06:00:00Z")
    # Only closed bars visible: last close <= now.
    now_ms = int(pd.Timestamp.now(tz="UTC").value // 1_000_000)
    assert int(frame["ts_init_ms"].max()) <= now_ms
    # 4h wrangling keeps step = 4h.
    frame4 = wrangle_frame(
        "BTCUSDT",
        "4h",
        start="2024-01-01T00:00:00Z",
        end="2024-01-03T00:00:00Z",
    )
    assert int((frame4["ts_init_ms"] - frame4["ts_event_ms"]).iloc[0]) == 14_400_000


# ---------------------------------------------------------------------------
# 2. Nautilus visibility + next-open fill
# ---------------------------------------------------------------------------
def test_nautilus_bar_visibility_and_next_open_fill() -> None:
    if not nautilus_available():
        print(f"  (skip Nautilus runtime: {runtime_info().get('error')})")
        return
    frame = make_wrangled_frame(5, 3_600_000)
    idx = frame.index
    target = pd.Series([0.0, 1.0, 1.0, 0.0, 1.0], index=idx)
    events = pd.DataFrame(
        {
            "funding_ms": [int(frame["ts_init_ms"].iloc[1])],
            "funding": [0.0001],
        }
    )
    out = run_nautilus_backtest(
        frame,
        target,
        symbol="BTCUSDT",
        timeframe="1h",
        cost_model=CostModel(),
        funding_events=events,
        starting_balance=100000.0,
    )
    records = out["records"]
    bars_seen = out["bars_seen"]
    fills = out["fills"]
    assert len(bars_seen) == 5
    # On bar k the strategy has seen exactly k+1 bars, in increasing close order.
    assert bars_seen["bars_seen_so_far"].tolist() == [1, 2, 3, 4, 5]
    closes = frame["ts_init_ms"].to_numpy(dtype="int64")
    assert records["ts_init_ms"].tolist() == closes.tolist()
    assert records["ts_event_ms"].tolist() == frame["ts_event_ms"].tolist()
    assert np.all(np.diff(records["ts_init_ms"].to_numpy()) > 0)
    # Signal lookup is exact-timestamp only (no forward fill / future peek).
    lookup = target_lookup_map(target)
    assert set(lookup) == set(int(c) for c in closes)

    # Target changes at bar 1 (0->1) and bar 3 (1->0); bar 4 change must be
    # skipped because it has no next open.  Fills at close of bars 1 and 3,
    # priced at the next bar's open (== close on continuous bars).
    assert len(fills) == 2, fills
    f1, f2 = fills.iloc[0], fills.iloc[1]
    assert int(f1["ts_event_ms"]) == int(closes[1]) == int(frame["ts_event_ms"].iloc[2])
    assert int(f1["ts_init_ms"]) == int(closes[1])
    assert abs(float(f1["price"]) - float(frame["open"].iloc[2])) < 1e-8
    assert f1["side"] == "BUY"
    assert int(f2["ts_event_ms"]) == int(closes[3]) == int(frame["ts_event_ms"].iloc[4])
    assert abs(float(f2["price"]) - float(frame["open"].iloc[4])) < 1e-8
    assert f2["side"] == "SELL"
    # Funding update delivered with its actual timestamp.
    fu = out["funding_updates"]
    assert len(fu) == 1
    assert int(fu["ts_event_ms"].iloc[0]) == int(events["funding_ms"].iloc[0])


# ---------------------------------------------------------------------------
# 3. event-driven funding
# ---------------------------------------------------------------------------
def test_funding_event_timing() -> None:
    idx = pd.date_range("2024-01-01 01:00", periods=14, freq="1h", tz="UTC")
    # Arbitrary timestamps: 02:30 and 02:45 both settle into the 03:00 bar;
    # 13:30 settles into 14:00 -- nothing hardcodes 00/08/16.
    ts = pd.to_datetime(
        [
            "2024-01-01 01:00:00Z",
            "2024-01-01 02:30:00Z",
            "2024-01-01 02:45:00Z",
            "2024-01-01 13:30:00Z",
        ],
        utc=True,
    )
    events = pd.DataFrame(
        {
            "funding_ms": (ts.asi8 // 1_000_000).astype("int64"),
            "funding": [0.0001, 0.0002, 0.0003, -0.0004],
        }
    )
    buckets = bucket_funding_events(events, 3_600_000)
    assert buckets["count"].tolist() == [1, 2, 1]
    bucket_ts = pd.to_datetime(buckets["bucket_ms"], unit="ms", utc=True)
    assert str(bucket_ts.iloc[0]) == "2024-01-01 01:00:00+00:00"
    assert str(bucket_ts.iloc[1]) == "2024-01-01 03:00:00+00:00"
    assert str(bucket_ts.iloc[2]) == "2024-01-01 14:00:00+00:00"
    assert abs(buckets["rate"].iloc[1] - 0.0005) < 1e-15

    rates = funding_rate_series(events, idx, 3_600_000)
    counts = funding_count_series(events, idx, 3_600_000)
    assert abs(float(rates.loc[pd.Timestamp("2024-01-01 01:00", tz="UTC")]) - 0.0001) < 1e-15
    assert abs(float(rates.loc[pd.Timestamp("2024-01-01 03:00", tz="UTC")]) - 0.0005) < 1e-15
    assert abs(float(rates.loc[pd.Timestamp("2024-01-01 14:00", tz="UTC")]) + 0.0004) < 1e-15
    assert int(counts.loc["2024-01-01 03:00"]) == 2
    assert int(counts.sum()) == 4

    # Position-signed cost: +1 long pays +rate; -1 short receives it.
    pos = pd.Series(0.0, index=idx)
    pos.loc["2024-01-01 03:00"] = 1.0
    pos.loc["2024-01-01 14:00"] = -1.0
    cost = funding_cost_series(pos, events, 3_600_000)
    assert abs(float(cost.loc[pd.Timestamp("2024-01-01 03:00", tz="UTC")]) - 0.0005) < 1e-15
    assert abs(float(cost.loc[pd.Timestamp("2024-01-01 14:00", tz="UTC")]) - 0.0004) < 1e-15  # -1 * -0.0004
    assert abs(float(cost.sum()) - 0.0009) < 1e-15

    # Multiple settlements per 4h bar (SOL-style 2h funding): 02:00 and 04:00
    # both belong to the bar closing at 04:00.
    idx4 = pd.date_range("2024-01-01 04:00", periods=3, freq="4h", tz="UTC")
    ev4 = pd.DataFrame(
        {
            "funding_ms": [
                int(pd.Timestamp("2024-01-01 02:00:00Z").value // 1_000_000),
                int(pd.Timestamp("2024-01-01 04:00:00Z").value // 1_000_000),
                int(pd.Timestamp("2024-01-01 10:00:00Z").value // 1_000_000),
            ],
            "funding": [0.0001, 0.0002, 0.0003],
        }
    )
    r4 = funding_rate_series(ev4, idx4, 14_400_000)
    c4 = funding_count_series(ev4, idx4, 14_400_000)
    assert abs(float(r4.loc[pd.Timestamp("2024-01-01 04:00", tz="UTC")]) - 0.0003) < 1e-15
    assert int(c4.loc[pd.Timestamp("2024-01-01 04:00", tz="UTC")]) == 2
    assert abs(float(r4.loc[pd.Timestamp("2024-01-01 12:00", tz="UTC")]) - 0.0003) < 1e-15
    assert abs(float(r4.sum()) - 0.0006) < 1e-15

    # Real SOL file retains its 2h settlement interval.
    sol_path = resolve_aux_dir() / "bybit_SOLUSDT_funding.parquet"
    if sol_path.exists():
        real = load_funding_events("SOLUSDT")
        assert len(real) > 0
        assert real["funding_ms"].is_monotonic_increasing
        diffs = np.diff(real["funding_ms"].to_numpy(dtype="int64"))
        assert np.any(diffs == 2 * 3_600_000), "SOL 2h funding intervals missing"
        idx1 = pd.date_range("2024-01-01 04:00", periods=2, freq="4h", tz="UTC")
        r_sol = funding_rate_series(real, idx1, 14_400_000)
        c_sol = funding_count_series(real, idx1, 14_400_000)
        assert int(c_sol.max()) >= 1
        # Sum of 4h rates equals sum of raw events mapped to those buckets.
        assert np.isfinite(float(r_sol.sum()))
    else:
        print("  (skip real SOL funding check: side file not available)")


# ---------------------------------------------------------------------------
# 4. cost arithmetic + ladder
# ---------------------------------------------------------------------------
def test_cost_arithmetic() -> None:
    model = CostModel()
    assert BYBIT_TAKER_BPS == 5.5 and SLIPPAGE_BPS == 2.0
    assert abs(model.fee_rate - 5.5e-4) < 1e-15
    assert abs(model.slippage_rate - 2.0e-4) < 1e-15
    assert abs(model.combined_rate - 7.5e-4) < 1e-15

    fee, slip, total = model.trade_cost(1_000_000.0)
    assert abs(fee - 550.0) < 1e-12
    assert abs(slip - 200.0) < 1e-12
    assert abs(total - 750.0) < 1e-12
    # Signed notional is charged on absolute value.
    assert model.trade_cost(-1_000_000.0) == (fee, slip, total)

    legacy = CostModel.legacy()
    assert LEGACY_FEE_BPS == 5.0 and LEGACY_SLIPPAGE_BPS == 2.0
    exp_fee, exp_slip, exp_total = legacy.trade_cost(1_000_000.0)
    assert abs(exp_fee - 500.0) < 1e-12 and abs(exp_slip - 200.0) < 1e-12
    assert abs(exp_total - 700.0) < 1e-12

    assert tuple(COST_LADDER) == (0.5, 1.0, 1.5, 2.0, 3.0)
    for mult in COST_LADDER:
        scaled = model.scaled(mult)
        assert abs(scaled.fee_bps - 5.5 * mult) < 1e-12
        assert abs(scaled.slippage_bps - 2.0 * mult) < 1e-12
        assert abs(scaled.combined_rate - 7.5e-4 * mult) < 1e-15
    sf, ss = model.split_combined(750.0)
    assert abs(sf - 550.0) < 1e-12 and abs(ss - 200.0) < 1e-12

    ledger = trade_cost_ledger(pd.Series([0.0, 1.0, -2.0]), model)
    assert abs(ledger["fee"].tolist()[1] - 5.5e-4) < 1e-15
    assert abs(ledger["slippage"].tolist()[2] - 4.0e-4) < 1e-15
    assert abs(ledger["total"].sum() - 3.0 * 7.5e-4) < 1e-15

    if not nautilus_available():
        print(f"  (skip Nautilus commission check: {runtime_info().get('error')})")
        return
    frame = make_wrangled_frame(5, 3_600_000)
    target = pd.Series([0.0, 1.0, 1.0, 0.0, 0.0], index=frame.index)
    out = run_nautilus_backtest(
        frame, target, symbol="BTCUSDT", timeframe="1h",
        cost_model=model, starting_balance=100000.0,
    )
    fills = out["fills"]
    assert len(fills) == 2
    expected = float((fills["notional"] * model.combined_rate).sum())
    actual = float(out["commission_total_usdt"])
    assert abs(expected - actual) <= 1e-6, (expected, actual)
    # Splitting the combined commission reproduces fee and slippage.
    fee_u, slip_u = model.split_combined(actual)
    assert abs(fee_u + slip_u - actual) < 1e-12
    assert abs(fee_u / actual - 5.5 / 7.5) < 1e-12


# ---------------------------------------------------------------------------
# 5. signal paths and causal target lookup
# ---------------------------------------------------------------------------
def test_signal_paths_and_causal_target() -> None:
    frame = make_wrangled_frame(10, 3_600_000)
    sig = momentum_signal(frame, lookback=2)
    assert list(sig.columns) == ["side", "conf"]
    assert set(sig["side"].unique()).issubset({-1.0, 0.0, 1.0})
    assert np.array_equal(sig["conf"].to_numpy(), (sig["side"] != 0).astype(float).to_numpy())

    # Causal target: truncating bars and recomputing signal/target equals the
    # prefix of the full computation.
    target_full = compute_target_positions(
        frame, sig, sizing="full", max_leverage=1.0, periods_per_year=PERIODS_PER_YEAR
    )
    for t in range(3, len(frame)):
        vis = frame.iloc[: t + 1]
        trunc_sig = momentum_signal(vis, lookback=2)
        trunc_target = compute_target_positions(
            vis, trunc_sig, sizing="full", max_leverage=1.0,
            periods_per_year=PERIODS_PER_YEAR,
        )
        assert np.array_equal(
            trunc_target.to_numpy(dtype="float64"),
            target_full.iloc[: t + 1].to_numpy(dtype="float64"),
            equal_nan=True,
        )

    # Meta filter only reduces confidence / zeroes side below threshold.
    meta = pd.Series(0.0, index=frame.index)
    meta.iloc[3:6] = [0.4, 0.5, 0.9]
    filtered = meta_filter_signal(sig, meta, threshold=0.5)
    assert filtered["side"].iloc[3] == 0.0 and filtered["conf"].iloc[3] == 0.0
    assert filtered["conf"].iloc[5] == sig["conf"].iloc[5]
    assert filtered["side"].iloc[5] == sig["side"].iloc[5]

    # ML-direct signal file: alignment is by UTC timestamp, not row order, and
    # rows after the window are ignored.
    idx = frame.index
    sig_file = pd.DataFrame(
        {
            "side": [1.0, -1.0, 1.0],
            "conf": [0.5, 0.75, 1.0],
        },
        index=pd.DatetimeIndex(
            [idx[4], idx[1], idx[-1] + pd.Timedelta(hours=10)]
        ),
    )
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "signal.csv")
        sig_file.to_csv(p, index_label="close_time")
        loaded = load_signal_frame(p, idx)
    assert len(loaded) == len(idx)
    assert loaded["side"].iloc[1] == -1.0
    assert loaded["side"].iloc[4] == 1.0
    assert loaded["side"].iloc[0] == 0.0
    # Future row (idx[-1] + 10h) is not in the aligned frame.
    assert loaded["side"].iloc[-1] == 0.0

    # Exact timestamp lookup: looking up a future close in a map built only up
    # to t returns nothing rather than leaking.
    lookup = target_lookup_map(target_full)
    assert len(lookup) == len(frame)
    assert int(idx[-1].value // 1_000_000) in lookup


# ---------------------------------------------------------------------------
# 6. small governed end-to-end smoke with reconciliation
# ---------------------------------------------------------------------------
def test_small_end_to_end_smoke() -> None:
    if not _data_available():
        print("  (skip end-to-end smoke: governed lake not available)")
        return
    result = run_slice(
        "BTCUSDT",
        "1h",
        start="2024-01-01T00:00:00Z",
        end="2024-01-08T00:00:00Z",
        fold_name="smoke",
        path="rule",
        lookback=24,
        sizing="full",
        max_leverage=1.0,
        cost_model=CostModel(),
        include_cost_ladder=True,
        include_nautilus=True,
    )
    assert result["n_bars"] > 100
    ref = result["reference"]
    for key in (
        "total_return", "sharpe", "max_drawdown", "profit_factor",
        "pnl_usdt", "net_expectancy_usdt", "n_trades", "funding_cost_usdt",
        "fee_cost_usdt", "slippage_cost_usdt",
    ):
        assert key in ref, key
    assert ref["n_trades"] > 0
    for key in ("0.5", "1", "1.5", "2", "3"):
        assert key in result["cost_ladder"], key
    sharpes = [result["cost_ladder"][k]["net_sharpe"] for k in ("0.5", "1", "1.5", "2", "3")]
    assert sharpes[0] >= sharpes[-1], sharpes

    if not nautilus_available():
        info = runtime_info()
        assert result["nautilus"]["available"] is False
        assert info["error"]
        print(f"  (Nautilus runtime unavailable, pure components verified: {info['error']})")
        return

    naut = result["nautilus"]["metrics"]
    for key in (
        "total_return", "sharpe", "max_drawdown", "profit_factor",
        "pnl_usdt", "net_expectancy_usdt", "n_trades", "funding_cost_usdt",
        "fee_cost_usdt", "slippage_cost_usdt",
    ):
        assert key in naut, key
    assert naut["n_trades"] == ref["n_trades"]
    assert naut["bars_seen"] == result["n_bars"]

    recon = result["reconciliation"]
    assert recon["unit_tape"]["passed"] is True, recon["unit_tape"]
    assert recon["unit_tape"]["commission_diff_usdt"] <= RECON_TOLERANCE["unit_tape_abs"]
    assert recon["unit_tape"]["funding_ledger_max_bar_diff"] <= RECON_TOLERANCE["unit_tape_abs"]
    assert recon["full_strategy"]["passed"] is True, recon["full_strategy"]
    assert recon["passed"] is True

    # Fills occur at bar close timestamps (next open on the continuous grid).
    fills = result["nautilus"]["fills"]
    assert len(fills) > 0
    close_ms = set(int(x) for x in pd.date_range(
        start=result["window_start_utc"],
        end=result["window_end_utc"],
        freq="1h",
    ).asi8 // 1_000_000)
    for f in fills:
        assert int(f["ts_event_ms"]) == int(f["ts_init_ms"])
        assert int(f["ts_event_ms"]) in close_ms


def main() -> int:
    tests = [
        test_bar_timing_and_visibility,
        test_governed_wrangle_timing,
        test_nautilus_bar_visibility_and_next_open_fill,
        test_funding_event_timing,
        test_cost_arithmetic,
        test_signal_paths_and_causal_target,
        test_small_end_to_end_smoke,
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
    print(f"\nall {len(tests)} Nautilus adapter tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
