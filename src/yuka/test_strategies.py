"""Self-checking tests for the Wave 3 TradingView strategy ports.

Run directly (no pytest needed)::

    python src/yuka/test_strategies.py

Synthetic bars only.  Covers long/short transitions, next-open fills,
gap-through stops, 4h close-time visibility/alignment, and the no-look-ahead
property (truncating future bars leaves every prefix column unchanged).
"""

from __future__ import annotations

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.dirname(_HERE)
sys.path = [p for p in sys.path if os.path.abspath(p or os.getcwd()) != _HERE]
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from yuka.strategies import (  # noqa: E402
    REGISTRY,
    btc_volume_breakout,
    feature_frame,
    list_strategies,
    run_strategy,
)
from yuka.strategies import (  # noqa: E402
    bitcoin_momentum,
    btc_mean_reversion,
    market_regime,
    smart_trend,
    stair_reversal,
)
from yuka.strategies.common import ema, htf_resample  # noqa: E402


# --------------------------------------------------------------------------
# fixtures
# --------------------------------------------------------------------------


def _mk_bars(o, c, h=None, l=None, v=None, freq="60min", start="2022-01-01"):
    n = len(c)
    o = np.asarray(o, dtype=float)
    c = np.asarray(c, dtype=float)
    h = np.asarray(h, dtype=float) if h is not None else np.maximum(o, c) + 0.2
    l = np.asarray(l, dtype=float) if l is not None else np.minimum(o, c) - 0.2
    v = np.asarray(v, dtype=float) if v is not None else np.full(n, 100.0)
    step = pd.Timedelta(freq)
    idx = pd.date_range(start, periods=n, freq=freq, tz="UTC") + step
    return pd.DataFrame(
        {"open": o, "high": h, "low": l, "close": c, "volume": v}, index=idx
    )


def _fixture_bitcoin() -> pd.DataFrame:
    n = 26 * 7 * 24
    i = np.arange(n)
    c = 100.0 + 0.002 * i + np.sin(i / 200.0) * 0.5
    c[-200:] = c[-200] * 0.8
    o = np.concatenate(([c[0]], c[:-1]))
    h = np.maximum(o, c) + 0.2
    l = np.minimum(o, c) - 0.2
    return _mk_bars(o, c, h, l, start="2021-01-01")


def _fixture_meanrev() -> pd.DataFrame:
    c = np.concatenate(
        [
            np.full(25, 100.0),
            np.linspace(99.0, 90.0, 8),
            np.linspace(90.0, 105.0, 14),
            np.linspace(105.0, 125.0, 8),
            np.linspace(125.0, 108.0, 14),
            np.linspace(108.0, 105.0, 20),
        ]
    )
    o = np.concatenate(([c[0]], c[:-1]))
    return _mk_bars(o, c, np.maximum(o, c) + 0.3, np.minimum(o, c) - 0.3)


def _fixture_4h() -> pd.DataFrame:
    n = 1320
    o = np.empty(n)
    c = np.empty(n)
    h = np.empty(n)
    l = np.empty(n)
    v = np.full(n, 100.0)
    price = 20000.0
    events = {
        1270: ("red", 50.0, 1000.0),
        1275: ("gap_up", 560.0, 100.0),
        1295: ("green", 50.0, 1000.0),
        1300: ("crash", 200.0, 100.0),
    }
    for i in range(n):
        if i == 0:
            o[i] = price
            c[i] = price * 0.9998
        elif i in events:
            kind, amt, vol = events[i]
            o[i] = price
            if kind == "red":
                c[i] = price - amt
                v[i] = vol
            elif kind == "gap_up":
                o[i] = price + amt
                c[i] = o[i] - 1.0
            elif kind == "green":
                c[i] = price + amt
                v[i] = vol
            else:  # crash
                c[i] = price - amt
        else:
            o[i] = price
            c[i] = price * (1.0 - 0.0002 + 0.0005 * np.sin(i / 3.0))
        h[i] = max(o[i], c[i]) + (2.0 if i == 1275 else 1.0)
        l[i] = min(o[i], c[i]) - 1.0
        price = c[i]
    return _mk_bars(o, c, h, l, v, freq="4h", start="2022-01-01")


def _fixture_regime() -> pd.DataFrame:
    n = 500
    i = np.arange(n)
    c = np.where(
        i < 250,
        100.0 + 0.01 * i + 0.2 * np.sin(i / 7.0),
        102.5 + 0.08 * (i - 250) + 0.1 * np.sin(i / 3.0),
    )
    o = np.concatenate(([c[0]], c[:-1]))
    spread = 0.15 + np.where(i < 250, 0.05, 0.4)
    return _mk_bars(o, c, np.maximum(o, c) + spread, np.minimum(o, c) - spread)


def _fixture_smart() -> pd.DataFrame:
    n = 300
    ii = np.arange(n)
    c = (100.0 + 0.01 * ii).astype(float)
    c[200:] = 100.0
    c[220] = 90.0
    c[221] = 90.5
    c[225] = 130.0
    c[230] = 131.0
    c[260] = 100.0
    o = np.concatenate(([c[0]], c[:-1]))
    return _mk_bars(o, c, np.maximum(o, c) + 0.5, np.minimum(o, c) - 0.5)


def _fixture_stair() -> pd.DataFrame:
    n = 320
    ii = np.arange(n)
    c = np.full(n, 100.0) + 0.05 * np.sin(ii / 3.0)
    o = c.copy()
    h = c + 0.5
    l = c - 0.5
    i0 = 215
    o[i0] = c[i0 - 1]
    c[i0] = 103.0
    h[i0] = 103.2
    l[i0] = o[i0] - 0.2
    for k in range(1, 5):
        c[i0 + k] = 103.0 + 0.02 * k
        o[i0 + k] = c[i0 + k - 1]
        h[i0 + k] = c[i0 + k] + 0.2
        l[i0 + k] = c[i0 + k] - 0.2
    j = i0 + 5
    c[j : j + 20] = 103.1
    o[j : j + 20] = 103.1
    h[j : j + 20] = 103.3
    l[j : j + 20] = 102.9
    jt = j + 20
    o[jt] = c[jt - 1]
    c[jt] = 101.0
    h[jt] = o[jt] + 0.2
    l[jt] = 100.8
    o[jt + 1 :] = np.concatenate(([c[jt]], c[jt + 1 : -1]))
    h[jt + 1 :] = np.maximum(o[jt + 1 :], c[jt + 1 :]) + 0.2
    l[jt + 1 :] = np.minimum(o[jt + 1 :], c[jt + 1 :]) - 0.2
    return _mk_bars(o, c, h, l, np.full(n, 100.0), freq="1h")


def _expand_4h_to_1h(b4: pd.DataFrame) -> pd.DataFrame:
    out_o, out_h, out_l, out_c, out_v, idx = [], [], [], [], [], []
    for ts, row in b4.iterrows():
        start = ts - pd.Timedelta(hours=4)
        op = float(row["open"])
        cl = float(row["close"])
        vals = [op, op + (cl - op) / 3.0, op + 2.0 * (cl - op) / 3.0, cl]
        opens = [op, vals[0], vals[1], vals[2]]
        for k in range(4):
            out_o.append(opens[k])
            out_c.append(vals[k])
            if k in (0, 3):
                out_h.append(float(row["high"]))
                out_l.append(float(row["low"]))
            else:
                out_h.append(max(opens[k], vals[k]) + 0.1)
                out_l.append(min(opens[k], vals[k]) - 0.1)
            out_v.append(float(row["volume"]) / 4.0)
            idx.append(start + pd.Timedelta(hours=k + 1))
    return pd.DataFrame(
        {
            "open": out_o,
            "high": out_h,
            "low": out_l,
            "close": out_c,
            "volume": out_v,
        },
        index=pd.DatetimeIndex(idx),
    )


def _assert_prefix_equal(full: pd.DataFrame, prefix: pd.DataFrame, label: str) -> None:
    assert len(prefix) == len(full), f"{label}: length mismatch"
    for col in full.columns:
        a = full[col].iloc[: len(prefix)].to_numpy()
        b = prefix[col].to_numpy()
        if a.dtype.kind in "biu" or b.dtype.kind in "biu":
            ok = np.array_equal(a, b)
        else:
            ok = np.array_equal(a.astype(float), b.astype(float), equal_nan=True)
        assert ok, f"{label}: prefix changed for column {col}"


# --------------------------------------------------------------------------
# tests
# --------------------------------------------------------------------------


def test_registry_and_defaults() -> None:
    assert len(REGISTRY) == 9
    assert len(list_strategies("fetched")) == 6
    assert len(list_strategies("unavailable")) == 3
    for slug in list_strategies("unavailable"):
        assert REGISTRY[slug]["module"] is None
        try:
            run_strategy(slug, _fixture_meanrev())
        except ValueError:
            pass
        else:
            raise AssertionError(f"{slug} should be unavailable")

    assert bitcoin_momentum.DEFAULTS["ema_length"] == 20
    assert bitcoin_momentum.DEFAULTS["atr_length"] == 5
    assert bitcoin_momentum.DEFAULTS["trail_lookback"] == 7
    assert bitcoin_momentum.DEFAULTS["trail_mult"] == 0.2

    assert btc_volume_breakout.DEFAULTS["atr_len"] == 24
    assert btc_volume_breakout.DEFAULTS["big_mult"] == 1.5
    assert btc_volume_breakout.DEFAULTS["vol_len"] == 24
    assert btc_volume_breakout.DEFAULTS["vol_mult"] == 2.0
    assert btc_volume_breakout.DEFAULTS["stop_mult"] == 2.0
    assert btc_volume_breakout.DEFAULTS["trail_mult"] == 3.0
    assert btc_volume_breakout.DEFAULTS["ema_len_d"] == 200
    assert btc_volume_breakout.DEFAULTS["risk_pct"] == 2.5
    assert btc_volume_breakout.DEFAULTS["max_lev"] == 5.0

    assert btc_mean_reversion.DEFAULTS["rsi_len"] == 14
    assert btc_mean_reversion.DEFAULTS["bb_len"] == 20
    assert btc_mean_reversion.DEFAULTS["bb_mult"] == 2.0
    assert btc_mean_reversion.DEFAULTS["use_shorts"] is True

    assert market_regime.DEFAULTS["fast_len"] == 12
    assert market_regime.DEFAULTS["slow_len"] == 34
    assert market_regime.DEFAULTS["eff_len"] == 14
    assert market_regime.DEFAULTS["atr_len"] == 14
    assert market_regime.DEFAULTS["hist_len"] == 200
    assert market_regime.DEFAULTS["x_eff"] == 62.0
    assert market_regime.DEFAULTS["x_gap"] == 60.0
    assert market_regime.DEFAULTS["x_vol"] == 45.0
    assert market_regime.DEFAULTS["stop_atr"] == 3.0
    assert market_regime.DEFAULTS["trail_atr"] == 4.0

    assert smart_trend.SENSITIVITY["Balanced"] == (3.391, 3.891)
    assert smart_trend.DEFAULTS["mem_mult"] == 1.2
    assert smart_trend.DEFAULTS["mem_decay"] == 0.85
    assert smart_trend.DEFAULTS["min_stop"] == 0.5

    assert stair_reversal.DEFAULTS["look_bars"] == 20
    assert stair_reversal.DEFAULTS["atr_len"] == 14
    assert stair_reversal.DEFAULTS["rung_atr"] == 0.75
    assert stair_reversal.DEFAULTS["pace_rungs"] == 2
    assert stair_reversal.DEFAULTS["tire_mult"] == 2.0
    assert stair_reversal.DEFAULTS["tire_min"] == 3
    assert stair_reversal.DEFAULTS["idle_bars"] == 40
    assert stair_reversal.DEFAULTS["max_rungs"] == 30
    assert stair_reversal.DEFAULTS["stop_atr"] == 3.0


def test_bitcoin_momentum_long_lifecycle() -> None:
    bars = _fixture_bitcoin()
    out = run_strategy(bitcoin_momentum.SLUG, bars)
    assert out["position"].max() == 1
    assert out["position"].min() == 0  # long only
    assert int((out["fill_action"] == 1).sum()) >= 1
    assert int((out["fill_action"] == 2).sum()) >= 1
    # Entry fills at the next bar open after entry_condition.
    sig_idx = np.where(out["entry_condition"].to_numpy())[0]
    first_entry = int(np.where(out["fill_action"].to_numpy() == 1)[0][0])
    assert sig_idx[0] + 1 == first_entry
    assert np.isclose(out["fill_price"].iloc[first_entry], bars["open"].iloc[first_entry])
    # Stop is only present while long.
    assert np.isnan(out["stop"].iloc[0])
    assert not np.isnan(out["stop"].iloc[first_entry])
    # Weekly EMA becomes available only after 20 completed weeks.
    valid = np.where(~np.isnan(out["htf_ema"].to_numpy()))[0]
    assert len(valid) > 0
    assert valid[0] >= 19 * 7 * 24


def test_mean_reversion_long_short_transitions() -> None:
    bars = _fixture_meanrev()
    out = run_strategy(btc_mean_reversion.SLUG, bars)
    acts = out["fill_action"].to_numpy()
    pos = out["position"].to_numpy()
    assert int((acts == 1).sum()) >= 1  # long entry
    assert int((acts == 2).sum()) >= 1  # long exit
    assert int((acts == -1).sum()) >= 1  # short entry
    assert int((acts == -2).sum()) >= 1  # short exit
    assert set(np.unique(pos)) == {-1, 0, 1}
    # Signals fill at next open, never on the signal bar itself.
    first_long_sig = int(np.where(out["long_condition"].to_numpy())[0][0])
    first_long_fill = int(np.where(acts == 1)[0][0])
    assert first_long_sig + 1 == first_long_fill
    assert np.isclose(out["fill_price"].iloc[first_long_fill], bars["open"].iloc[first_long_fill])
    first_short_sig = int(np.where(out["short_condition"].to_numpy())[0][0])
    first_short_fill = int(np.where(acts == -1)[0][0])
    assert first_short_sig + 1 == first_short_fill
    assert np.isclose(out["fill_price"].iloc[first_short_fill], bars["open"].iloc[first_short_fill])


def test_4h_volume_breakout_entries_and_gap_stops() -> None:
    bars = _fixture_4h()
    out = run_strategy(btc_volume_breakout.SLUG, bars)
    assert list(bars.index[np.where(out["short_signal"].to_numpy())[0]]) == [
        bars.index[1270]
    ]
    assert list(bars.index[np.where(out["long_signal"].to_numpy())[0]]) == [
        bars.index[1295]
    ]
    pos = out["position"].to_numpy()
    acts = out["fill_action"].to_numpy()
    assert set(np.unique(pos)) == {-1, 0, 1}
    # Short fills next 4h open; long fills next 4h open.
    assert acts[1271] == -1 and pos[1271] == -1
    assert np.isclose(out["fill_price"].iloc[1271], bars["open"].iloc[1271])
    short_entry_idx = 1271
    # Stop never wider than the initial stop for a short (min(initStop, ...)).
    init_stop = bars["close"].iloc[1270] + 2.0 * out["atr"].iloc[1270]
    while short_entry_idx < 1275:
        assert out["stop"].iloc[short_entry_idx] <= init_stop + 1e-9
        short_entry_idx += 1

    stop_idxs = np.where(out["stop_hit"].to_numpy() != 0)[0]
    assert len(stop_idxs) == 2
    # Gap up through short stop at 1275: fills at the bar open.
    gap_i = int(stop_idxs[0])
    assert gap_i == 1275
    assert out["stop_hit"].iloc[gap_i] == -1
    assert out["stop_fill_price"].iloc[gap_i] > out["stop"].iloc[gap_i - 1]
    assert np.isclose(out["stop_fill_price"].iloc[gap_i], bars["open"].iloc[gap_i])
    assert pos[gap_i] == 0

    # Long entry at 1295 signal -> 1296 fill.
    assert acts[1296] == 1 and pos[1296] == 1
    assert np.isclose(out["fill_price"].iloc[1296], bars["open"].iloc[1296])
    # Later long stop fills at the stop price (no gap through the stop).
    long_stop_i = int(stop_idxs[1])
    assert out["stop_hit"].iloc[long_stop_i] == 1
    assert np.isclose(
        out["stop_fill_price"].iloc[long_stop_i], out["stop"].iloc[long_stop_i - 1]
    )
    assert out["stop_fill_price"].iloc[long_stop_i] != bars["open"].iloc[long_stop_i]
    assert pos[long_stop_i] == 0
    # Long trailing stop ratchets up from the initial stop.
    assert out["stop"].iloc[1296] >= bars["close"].iloc[1295] - 2.0 * out["atr"].iloc[1295] - 1e-9


def test_4h_visibility_and_alignment_on_1h() -> None:
    b4 = _fixture_4h()
    b1 = _expand_4h_to_1h(b4)
    res = htf_resample(b1, "4h")
    assert len(res) == len(b4)
    for col in ("open", "high", "low", "close", "volume"):
        assert np.allclose(res[col].to_numpy(), b4[col].to_numpy())

    r4 = btc_volume_breakout.run(b4)
    r1 = btc_volume_breakout.run_on_1h(b1)
    # Signal events land only on the 1h row that closes at the 4h close.
    for col in ("signal", "long_signal", "short_signal"):
        idx4 = set(b4.index[r4[col].to_numpy()])
        idx1 = set(b1.index[r1[col].to_numpy()])
        assert idx4 == idx1
    ts = b4.index[1270]
    assert r1["short_signal"].loc[ts]
    loc = int(b1.index.get_loc(ts))
    # Inside the 4h bucket the 1h rows still see the previous completed 4h
    # values; the new 4h bar's values appear only at its close row.
    for k in range(1, 4):
        assert np.isclose(r1["body_x"].iloc[loc - k], r4["body_x"].iloc[1269])
        assert np.isclose(r1["atr"].iloc[loc - k], r4["atr"].iloc[1269])
        assert not bool(r1["short_signal"].iloc[loc - k])
    assert np.isclose(r1["body_x"].iloc[loc], r4["body_x"].iloc[1270])
    assert np.isclose(r1["atr"].iloc[loc], r4["atr"].iloc[1270])
    assert r1["atr"].iloc[loc] != r1["atr"].iloc[loc - 1]

    # Daily short filter uses the last completed daily bar (day D-1 for day D).
    daily = htf_resample(b4, "1D")
    daily_cond = daily["close"].to_numpy() < ema(daily["close"].to_numpy(), 200)
    day_idx = daily.index.get_loc(bars_day_close := ts.floor("D") + pd.Timedelta(days=1))
    # ts is 2022-07-31 20:00; its 4h bar opens 16:00 on 2022-07-31; last
    # completed daily close is 2022-08-01 00:00 (daily bar of Jul 31).
    assert bars_day_close == pd.Timestamp("2022-08-01 00:00", tz="UTC")
    assert bool(r4["daily_bear"].iloc[1270]) == bool(daily_cond[day_idx])

    # Truncating inside the signal 4h bucket hides the unfinished 4h bar.
    cut = loc  # rows 0..loc-1 end 1h before the 4h close
    r_part = btc_volume_breakout.run_on_1h(b1.iloc[:cut])
    assert int(r_part["short_signal"].sum()) == 0
    assert np.isclose(r_part["body_x"].iloc[-1], r4["body_x"].iloc[1269])
    _assert_prefix_equal(r1.iloc[:cut], r_part, "4h-on-1h mid-bucket prefix")


def test_market_regime_long_lifecycle() -> None:
    bars = _fixture_regime()
    out = run_strategy(market_regime.SLUG, bars)
    regs = set(out["regime"].dropna().unique().tolist())
    assert regs.issubset({-3.0, -2.0, 0.0, 1.0, 2.0, 3.0})
    assert int(out["up_signal"].sum()) >= 1
    assert out["position"].max() == 1
    assert out["position"].min() == 0  # default Long only
    acts = out["fill_action"].to_numpy()
    assert int((acts == 1).sum()) >= 1
    assert int((acts == 2).sum()) >= 1
    first_up = int(np.where(out["up_signal"].to_numpy())[0][0])
    first_entry = int(np.where(acts == 1)[0][0])
    assert first_up + 1 == first_entry
    assert np.isclose(out["fill_price"].iloc[first_entry], bars["open"].iloc[first_entry])
    assert np.isclose(out["stop"].iloc[first_entry], out["stop"].iloc[first_entry])


def test_smart_trend_flip_transitions() -> None:
    bars = _fixture_smart()
    out = run_strategy(smart_trend.SLUG, bars)
    flips = out["flip_now"].to_numpy()
    ups = np.where(flips == 1)[0]
    downs = np.where(flips == -1)[0]
    assert len(ups) >= 1 and len(downs) >= 1
    acts = out["fill_action"].to_numpy()
    # First up flip after WARM enters long at the next open, later down flip exits.
    first_up = int(ups[0])
    assert acts[first_up + 1] == 1
    assert out["position"].iloc[first_up + 1] == 1
    assert np.isclose(out["fill_price"].iloc[first_up + 1], bars["open"].iloc[first_up + 1])
    exit_fills = np.where(acts == 2)[0]
    assert len(exit_fills) >= 1
    assert int(exit_fills[0]) > first_up + 1
    # Fixed stop at the invalidation level (or min stop) from the signal close.
    entry_i = first_up + 1
    expected_stop = bars["close"].iloc[first_up] - max(
        bars["close"].iloc[first_up] - out["line_lvl"].iloc[first_up],
        0.5 * out["atr"].iloc[first_up],
    )
    assert np.isclose(out["stop"].iloc[entry_i], expected_stop)

    # Built-in Long & Short option exercises the short side transitions too.
    out_both = run_strategy(smart_trend.SLUG, bars, {"dir_opt": "Long & Short"})
    assert out_both["position"].min() == -1
    assert int((out_both["fill_action"] == -1).sum()) >= 1


def test_stair_reversal_ladder_turn() -> None:
    bars = _fixture_stair()
    out = run_strategy(stair_reversal.SLUG, bars)
    starts = np.where(out["started"].to_numpy() == 1)[0]
    turns = np.where(out["turned"].to_numpy() == -1)[0]
    assert len(starts) >= 1 and starts[0] == 215
    assert len(turns) >= 1 and turns[0] == 240
    acts = out["fill_action"].to_numpy()
    entry_i = int(starts[0] + 1)
    assert acts[entry_i] == 1
    assert out["position"].iloc[entry_i] == 1
    assert np.isclose(out["fill_price"].iloc[entry_i], bars["open"].iloc[entry_i])
    # TURN closes the long at the next open.
    exit_i = int(turns[0] + 1)
    assert acts[exit_i] == 2
    assert out["position"].iloc[exit_i] == 0
    assert np.isclose(out["fill_price"].iloc[exit_i], bars["open"].iloc[exit_i])
    # Fixed 3 ATR stop from the signal close.
    expected_stop = bars["close"].iloc[starts[0]] - 3.0 * out["atr"].iloc[starts[0]]
    assert np.isclose(out["stop"].iloc[entry_i], expected_stop)


def test_no_lookahead_prefix_invariance() -> None:
    cases = [
        (bitcoin_momentum.SLUG, _fixture_bitcoin(), [1500, 4318]),
        (btc_mean_reversion.SLUG, _fixture_meanrev(), [50, 92]),
        (btc_volume_breakout.SLUG, _fixture_4h(), [700, 1310]),
        (market_regime.SLUG, _fixture_regime(), [250, 492]),
        (smart_trend.SLUG, _fixture_smart(), [150, 292]),
        (stair_reversal.SLUG, _fixture_stair(), [160, 312]),
    ]
    for slug, bars, cuts in cases:
        full = run_strategy(slug, bars)
        assert not any("symbol" in c.lower() for c in full.columns)
        for cut in cuts:
            part = run_strategy(slug, bars.iloc[:cut])
            _assert_prefix_equal(
                full.iloc[:cut], part, f"{slug} cut={cut}"
            )

    # Feature matrix API: prefixed columns, no symbol ID, causal prefix.
    b1 = _expand_4h_to_1h(_fixture_4h()).iloc[:600]
    ff = feature_frame(b1)
    assert len(ff) == len(b1)
    assert not any("symbol" in c.lower() for c in ff.columns)
    assert any(c.endswith("__long_signal") for c in ff.columns)
    ff_cut = feature_frame(b1.iloc[:450])
    _assert_prefix_equal(ff.iloc[:450], ff_cut, "feature_frame prefix")


def main() -> int:
    tests = [
        test_registry_and_defaults,
        test_bitcoin_momentum_long_lifecycle,
        test_mean_reversion_long_short_transitions,
        test_4h_volume_breakout_entries_and_gap_stops,
        test_4h_visibility_and_alignment_on_1h,
        test_market_regime_long_lifecycle,
        test_smart_trend_flip_transitions,
        test_stair_reversal_ladder_turn,
        test_no_lookahead_prefix_invariance,
    ]
    for fn in tests:
        fn()
        print(f"ok  {fn.__name__}")
    print(f"PASS {len(tests)} strategy-port tests")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
