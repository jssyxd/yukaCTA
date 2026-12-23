"""Self-checking tests for the yukaCTA crypto port.

Run directly (no pytest needed)::

    python src/yuka/test_features.py

The tests use **synthetic data only** — no network, no dependency on the
data worker's output, and no dependency on ``spec/yuka_model.json``
(the real spec is only used by the optional timing check at the bottom,
which is skipped when the file is absent).
"""

from __future__ import annotations

import json
import os
import sys
import tempfile

# --------------------------------------------------------------------------
# sys.path juggling -- MUST happen before numpy/pandas are imported.
# When this file is run as a script, sys.path[0] is ``src/yuka`` and the
# module ``yuka/signal.py`` would shadow the standard library's ``signal``
# module (which pandas imports transitively).  Drop the script directory and
# import the package as ``yuka.*`` instead.
# --------------------------------------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.dirname(_HERE)
sys.path = [p for p in sys.path if os.path.abspath(p or os.getcwd()) != _HERE]
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from yuka.features import (  # noqa: E402
    _daily_frame,
    _extract,
    _shift_daily,
    barscount,
    barslast,
    compute_features,
    hhv,
    intpart,
    llv,
    ma,
    ref,
    roll_sum,
    std,
    tdx_floor,
    tdx_max,
    tdx_min,
    tdx_mod,
    valuewhen,
)
from yuka.signal_builder import assemble_head, build_signal  # noqa: E402
from yuka.trees import evaluate_trees  # noqa: E402

FEATURE_COLS = [f"f{i}" for i in range(60)]


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------


def _bars(closes, highs=None, lows=None, opens=None, volumes=None, ois=None, start="2024-01-01"):
    """Build a bar frame from a list of closes (one bar per hour)."""
    n = len(closes)
    idx = pd.date_range(start, periods=n, freq="60min", tz="UTC")
    closes = np.asarray(closes, dtype=float)
    opens = np.asarray(opens if opens is not None else closes, dtype=float)
    highs = np.asarray(highs if highs is not None else closes + 1.0, dtype=float)
    lows = np.asarray(lows if lows is not None else closes - 1.0, dtype=float)
    volumes = np.asarray(volumes if volumes is not None else np.full(n, 100.0), dtype=float)
    data = {
        "open": opens,
        "high": highs,
        "low": lows,
        "close": closes,
        "volume": volumes,
    }
    if ois is not None:
        data["oi"] = np.asarray(ois, dtype=float)
    return pd.DataFrame(data, index=idx)


# --------------------------------------------------------------------------
# 1. TDX operator semantics
# --------------------------------------------------------------------------


def test_ref_semantics():
    x = np.array([1.0, 2.0, 3.0, 4.0])
    assert np.allclose(ref(x, 0), x)
    assert np.allclose(ref(x, 1), [np.nan, 1, 2, 3], equal_nan=True)
    assert np.allclose(ref(x, 2), [np.nan, np.nan, 1, 2], equal_nan=True)
    assert np.allclose(ref(x, 9), [np.nan] * 4, equal_nan=True)


def test_ma_skips_nulls_and_needs_n_valid_values():
    x = np.array([1.0, np.nan, 3.0, 4.0])
    got = ma(x, 2)
    # TDX MA: mean of the last N *non-null* values; N valid values required.
    assert np.isnan(got[0]) and np.isnan(got[1])
    assert got[2] == 2.0  # (1 + 3) / 2
    assert got[3] == 3.5  # (3 + 4) / 2
    # pandas' rolling(2).mean() would give NaN at index 2 -> the port is
    # deliberately different.
    pandas_roll = pd.Series(x).rolling(2).mean().to_numpy()
    assert np.isnan(pandas_roll[2])


def test_std_is_sample_std():
    x = np.array([1.0, 2.0, 3.0, 4.0])
    got = std(x, 4)
    expected = np.sqrt(((1 - 2.5) ** 2 + (2 - 2.5) ** 2 + (3 - 2.5) ** 2 + (4 - 2.5) ** 2) / 3)
    assert abs(got[-1] - expected) < 1e-12
    assert np.isnan(std(x, 5)[-1])  # only 4 valid values -> NaN


def test_sum_hhv_llv_partial_windows():
    x = np.array([1.0, np.nan, 3.0, 4.0])
    # SUM(X,N) sums the last N *bars*; NULL bars contribute nothing.
    # (The window is NOT extended to collect N valid points -- that is the
    # MA/STD rule, not the SUM rule.)
    assert np.allclose(roll_sum(x, 2), [1, 1, 3, 7], equal_nan=True)
    assert np.allclose(hhv(x, 2), [1, 1, 3, 4], equal_nan=True)
    assert np.allclose(llv(x, 2), [1, 1, 3, 3], equal_nan=True)


def test_valuewhen_and_barslast():
    x = np.array([10.0, 20.0, 30.0])
    assert np.allclose(valuewhen([True, False, True], x), [10, 10, 30], equal_nan=True)
    assert np.allclose(valuewhen([False, False, True], x), [np.nan, np.nan, 30], equal_nan=True)
    assert np.allclose(valuewhen([False, False, False], x), [np.nan] * 3, equal_nan=True)
    # VALUEWHEN returns the value *at* the last true bar (even if that value
    # is NULL -- then the result is NULL as well).
    assert np.allclose(valuewhen([True, False, True], [1.0, np.nan, 3.0]), [1.0, 1.0, 3.0])
    assert np.allclose(valuewhen([False, True], [1.0, np.nan]), [np.nan, np.nan], equal_nan=True)

    assert np.allclose(barslast([False, True, False, False]), [np.nan, 0, 1, 2], equal_nan=True)
    assert np.allclose(barslast([False, False, False]), [np.nan] * 3, equal_nan=True)


def test_barscount_intpart_mod_floor():
    assert np.allclose(barscount([np.nan, 1.0, 2.0]), [np.nan, 1, 2], equal_nan=True)
    assert np.allclose(intpart([-1.7, 1.7, 2.0]), [-1.0, 1.0, 2.0])
    assert tdx_mod(-1.0, 8.0) == 7.0
    assert tdx_mod(9.0, 8.0) == 1.0
    assert tdx_floor(-1.2) == -2.0
    # NaN propagates through MAX/MIN (documented decision)
    assert np.isnan(tdx_max(np.nan, 1.0))
    assert np.isnan(tdx_min(1.0, np.nan))


# --------------------------------------------------------------------------
# 2. Feature layer
# --------------------------------------------------------------------------


def test_feature_frame_contract():
    bars = _bars(np.linspace(100, 110, 200))
    feats = compute_features(bars)
    assert list(feats.index) == list(bars.index)
    for col in FEATURE_COLS:
        assert col in feats.columns
        assert feats[col].dtype == np.float64
    for col in ("pid", "fyear", "fmon", "tday", "ready"):
        assert col in feats.columns
    assert feats["ready"].dtype == bool


def test_f0_hand_computed():
    """F0 = (C-REF(C,1)) / MA(TR,14), clipped, scaled x10000, truncated.

    Construction: every bar has H-L = 2 and the previous close inside
    [99,101], so TR = 2 on every bar after the first and MA(TR,14) = 2.0
    exactly once 14 valid TR values exist (bar index 14).

        bar 13 close = 100.0, bar 14 close = 100.4
        HR0 = (100.4 - 100.0) / 2.0 = 0.2
        F0  = INTPART(0.2 * 10000 + 0.5) = 2000
    """
    closes = [100.0] * 14 + [100.4]
    bars = _bars(closes, highs=[101.0] * 15, lows=[99.0] * 15, opens=[100.0] * 15)
    feats = compute_features(bars)
    assert np.isnan(feats["f0"].iloc[13])  # MA(TR,14) not yet defined
    assert feats["f0"].iloc[14] == 2000.0
    assert feats["f0"].iloc[:14].isna().all()


def test_f0_hand_computed_negative():
    """Symmetric rounding: the negative branch is -INTPART(-HR*1e4+0.5)."""
    closes = [100.0] * 14 + [99.6]
    bars = _bars(closes, highs=[101.0] * 15, lows=[99.0] * 15, opens=[100.0] * 15)
    feats = compute_features(bars)
    # HR = (99.6 - 100.0)/2 = -0.2 -> F0 = -2000
    assert feats["f0"].iloc[14] == -2000.0


def test_scaling_is_intpart_of_plus_half():
    """F0..F27 are INTPART(HR*10000+0.5): truncate toward zero after +0.5."""
    bars = _bars(np.linspace(100, 101, 30), highs=[102.0] * 30, lows=[99.0] * 30)
    feats = compute_features(bars)
    raw = feats["f0"].to_numpy()
    # every value is an integer on a 1e-4 grid
    finite = raw[np.isfinite(raw)]
    assert np.all(finite == np.round(finite))
    assert np.all(np.abs(finite) <= 200000.0)  # +-20 * 1e4


def test_f28_f29_f31_are_nan_without_open_interest():
    bars = _bars(np.linspace(100, 110, 100))
    feats = compute_features(bars)
    for col in ("f28", "f29", "f31", "f50", "f51"):
        assert feats[col].isna().all(), f"{col} must be NaN when 'oi' is missing"


def test_f28_with_open_interest():
    n = 60
    ois = np.linspace(1000.0, 2000.0, n)
    bars = _bars(np.linspace(100, 110, n), ois=ois)
    feats = compute_features(bars)
    # F28 = OPI/MAX(REF(OPI,4),1)-1 ; REF(OPI,4) is NaN for the first 4 bars
    assert feats["f28"].iloc[:4].isna().all()
    expect = ois[10] / max(ois[6], 1.0) - 1.0
    assert abs(feats["f28"].iloc[10] - expect) < 1e-12


def test_daily_series_alignment():
    """DCk = close of the day k+1 before the current day (TDX DCk == dc[k-1])."""
    days = 5
    per_day = 24
    daily_close = [100.0, 101.0, 102.0, 103.0, 104.0]
    closes = []
    for d in range(days):
        closes.extend([daily_close[d]] * per_day)
    bars = _bars(closes, highs=[c + 0.5 for c in closes], lows=[c - 0.5 for c in closes])
    arrays = _extract(bars)
    daily, day = _daily_frame(arrays, bars.index)
    assert len(daily) == days
    assert list(daily["close"]) == daily_close
    day_row = (
        pd.Series(np.arange(len(daily), dtype=np.float64), index=daily.index)
        .reindex(day)
        .to_numpy(dtype=np.float64)
        .astype(np.int64)
    )
    dc0 = _shift_daily(daily["close"].to_numpy(dtype=np.float64), day_row, 0)
    dc1 = _shift_daily(daily["close"].to_numpy(dtype=np.float64), day_row, 1)
    # bars of day 2 (index 2) -> dc0 = close of day 1, dc1 = close of day 0
    assert dc0[2 * per_day] == 101.0
    assert dc1[2 * per_day] == 100.0
    # the first day has no previous day -> NaN
    assert np.isnan(dc0[0])


def test_f46_pv_needs_20_completed_days():
    days = 21
    per_day = 24
    rng = np.random.default_rng(7)
    closes = []
    price = 100.0
    for _ in range(days):
        for _ in range(per_day):
            price *= 1.0 + rng.normal(0, 0.002)
            closes.append(price)
    bars = _bars(closes, highs=[c * 1.001 for c in closes], lows=[c * 0.999 for c in closes])
    feats = compute_features(bars)
    pv = feats["f46"]
    # PV needs 21 daily closes (DC0..DC20) -> NaN before that
    assert pv.iloc[: 21 * per_day].isna().all()
    assert pv.iloc[21 * per_day :].notna().all()
    assert (pv.dropna() >= 0.001).all()  # floored at 0.001


def test_ready_gate():
    bars = _bars(np.linspace(100, 110, 200))
    feats = compute_features(bars)
    ready = feats["ready"].to_numpy()
    assert not ready[:79].any()
    assert ready[79:].all()
    # PID >= 0 gate: a negative pid value blocks the signal entirely
    feats2 = compute_features(bars, cfg={"pid_value": -1})
    assert not feats2["ready"].any()
    # marginalize mode must not block the READY gate
    feats3 = compute_features(bars, cfg={"pid_mode": "marginalize"})
    assert feats3["ready"].iloc[79:].all()


def test_pid_and_seasonal_cfg():
    bars = _bars(np.linspace(100, 110, 50), start="2024-03-05")
    fixed = compute_features(bars, cfg={"pid_mode": "fixed", "pid_value": 7})
    assert (fixed["f56"] == 7.0).all()
    marg = compute_features(bars, cfg={"pid_mode": "marginalize"})
    assert marg["f56"].isna().all()
    no_season = compute_features(bars, cfg={"seasonal": False})
    assert no_season["f58"].isna().all() and no_season["f59"].isna().all()
    # March (month 3) -> sin = 1.0, cos = 0.0 (source literals)
    assert fixed["f58"].iloc[0] == 1.0
    assert abs(fixed["f59"].iloc[0]) < 1e-12


def test_f57_modes():
    bars = _bars(np.linspace(100, 110, 50), start="2024-03-05")
    month_end = compute_features(bars, cfg={"f57_mode": "month_end"})
    # 2024-03-05 -> 31 March -> 26 days
    assert month_end["f57"].iloc[0] == 26.0
    month_start = compute_features(bars, cfg={"f57_mode": "month_start"})
    # 2024-03-05 -> 2024-04-01 -> 27 days
    assert month_start["f57"].iloc[0] == 27.0
    fixed = compute_features(bars, cfg={"f57_mode": "fixed", "f57_value": 5.0})
    assert (fixed["f57"] == 5.0).all()


def test_input_validation():
    bars = _bars(np.linspace(100, 110, 10))
    try:
        compute_features(bars.drop(columns=["close"]))
    except ValueError as exc:
        assert "close" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("missing column must raise")
    try:
        compute_features(bars, cfg={"pid_mode": "nonsense"})
    except ValueError:
        pass
    else:  # pragma: no cover
        raise AssertionError("bad pid_mode must raise")


# --------------------------------------------------------------------------
# 3. Tree evaluator
# --------------------------------------------------------------------------


def _spec_trees():
    """One TS tree and one TM tree whose behaviour is known by hand."""
    return {
        "meta": {"n_trees": 2},
        "trees": [
            {
                "id": "TS0",
                "node": {
                    "type": "cond",
                    "feature": "F0",
                    "op": "<=",
                    "threshold": 0.0,
                    "null_branch": "right",
                    "left": {"type": "leaf", "value": 1.0},
                    "right": {
                        "type": "in_set",
                        "feature": "F56",
                        "values": [7],
                        "null_branch": "right",
                        "left": {"type": "leaf", "value": -1.0},
                        "right": {"type": "leaf", "value": 0.5},
                    },
                },
            },
            {"id": "TM0", "node": {"type": "leaf", "value": 0.25}},
        ],
    }


def test_evaluate_trees_by_hand():
    idx = pd.date_range("2024-01-01", periods=3, freq="60min", tz="UTC")
    feats = pd.DataFrame(
        {
            "f0": [1.0, -1.0, np.nan],
            "f1": [np.nan] * 3,
            "f56": [7.0, 7.0, np.nan],
        },
        index=idx,
    )
    out = evaluate_trees(_spec_trees(), feats)
    assert list(out.columns) == ["tssum", "tmsum"]
    assert list(out.index) == list(idx)
    # bar 0: F0=1 > 0 -> else branch -> F56 in {7} -> -1.0
    # bar 1: F0=-1 <= 0 -> then branch -> 1.0
    # bar 2: F0 NULL -> null_branch 'right' -> F56 NULL -> null_branch 'right' -> 0.5
    assert out["tssum"].tolist() == [-1.0, 1.0, 0.5]
    assert out["tmsum"].tolist() == [0.25, 0.25, 0.25]


def test_evaluate_trees_marginalize():
    """With pid_mode='marginalize' the F56 subtree collapses to its leaf mean."""
    idx = pd.date_range("2024-01-01", periods=2, freq="60min", tz="UTC")
    feats = pd.DataFrame({"f0": [1.0, 1.0], "f56": [np.nan, np.nan]}, index=idx)
    fixed = evaluate_trees(_spec_trees(), feats)
    # F56 is NULL and null_branch is 'right' -> 0.5
    assert fixed["tssum"].tolist() == [0.5, 0.5]
    marg = evaluate_trees(_spec_trees(), feats, {"pid_mode": "marginalize"})
    # the F56 node is replaced by mean(-1.0, 0.5) = -0.25
    assert marg["tssum"].tolist() == [-0.25, -0.25]


def test_evaluate_trees_missing_feature_column():
    idx = pd.date_range("2024-01-01", periods=2, freq="60min", tz="UTC")
    feats = pd.DataFrame({"f0": [1.0, 1.0]}, index=idx)  # no f56 column
    out = evaluate_trees(_spec_trees(), feats)
    # missing column == missing value -> null_branch 'right' -> 0.5
    assert out["tssum"].tolist() == [0.5, 0.5]


def _reference_eval_node(node, feats):
    """Naive scalar reference evaluator (independent of yuka.trees)."""
    if node["type"] == "leaf":
        return node["value"]
    value = feats.get(node["feature"])
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return _reference_eval_node(node["left"] if node["null_branch"] == "left" else node["right"], feats)
    if node["type"] == "cond":
        op = node["op"]
        thr = node["threshold"]
        hit = {
            "<=": value <= thr,
            "<": value < thr,
            ">=": value >= thr,
            ">": value > thr,
            "=": value == thr,
            "<>": value != thr,
        }[op]
    else:  # in_set
        hit = any(value == v for v in node["values"])
    return _reference_eval_node(node["left"] if hit else node["right"], feats)


def test_evaluate_trees_matches_scalar_reference():
    """The vectorised evaluator must agree with a naive scalar reference."""
    spec = _spec_trees()
    idx = pd.date_range("2024-01-01", periods=40, freq="60min", tz="UTC")
    rng = np.random.default_rng(99)
    feats = pd.DataFrame(index=idx)
    for i in range(60):
        col = rng.normal(0, 1, len(idx))
        col[rng.random(len(idx)) < 0.2] = np.nan
        feats[f"f{i}"] = col
    # F56: exact ids, non-integers, out-of-range values and NULLs
    f56 = rng.choice([0, 1, 7, 13, 24], len(idx)).astype(float)
    mask = rng.random(len(idx)) < 0.4
    f56[mask] = rng.choice([7.5, -1.0, 999.0, np.nan], mask.sum())
    feats["f56"] = f56

    out = evaluate_trees(spec, feats)
    for tree in spec["trees"]:
        col = "tssum" if tree["id"].startswith("TS") else "tmsum"
        for bar in range(len(idx)):
            vals = {
                f"F{i}": (None if np.isnan(feats[f"f{i}"].iloc[bar]) else float(feats[f"f{i}"].iloc[bar]))
                for i in range(60)
            }
            expected = _reference_eval_node(tree["node"], vals)
            got = out[col].iloc[bar]
            # the spec has one TS and one TM tree, so the sum equals the value
            assert abs(got - expected) < 1e-12, (tree["id"], bar, got, expected)


# --------------------------------------------------------------------------
# 4. Signal assembly (lag + READY gate)
# --------------------------------------------------------------------------


def test_assemble_head_lag_and_gate():
    tssum = np.array([1.0, -1.0, 2.0])
    tmsum = np.array([0.0, 0.0, 0.0])
    ready = np.array([False, True, True])
    side, conf, score = assemble_head(tssum, tmsum, ready)
    assert side.dtype == np.int8
    # RSIDE = +1/-1 from TSSUM, RCONF = exp(0) = 1
    # REF(...,1): bar 0 has no previous bar -> NaN
    assert np.isnan(score[0]) and np.isnan(conf[0]) and side[0] == 0
    # bar 1 publishes bar 0's values: side +1, conf 1, score +1
    assert side[1] == 1 and conf[1] == 1.0 and score[1] == 1.0
    # bar 2 publishes bar 1's values: side -1, conf 1, score -1
    assert side[2] == -1 and conf[2] == 1.0 and score[2] == -1.0


def test_assemble_head_conf_clipping():
    tssum = np.array([1.0])
    tmsum = np.array([100.0])
    side, conf, score = assemble_head(tssum, tmsum, np.array([True]))
    # bar 0 has no previous bar -> NaN; check bar 1 with two bars
    tssum = np.array([1.0, 1.0])
    tmsum = np.array([100.0, 100.0])
    side, conf, score = assemble_head(tssum, tmsum, np.array([True, True]))
    assert abs(conf[1] - np.exp(8.0)) < 1e-12  # MAX(-8, MIN(8, TMSUM))
    assert abs(score[1] - np.exp(8.0)) < 1e-12


def test_build_signal_end_to_end():
    spec = _spec_trees()
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "spec.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(spec, fh)
        n = 200
        bars = _bars(np.linspace(100, 110, n))
        sig = build_signal(bars, path, cfg={"ready_min_bars": 80})
        for col in FEATURE_COLS + ["tssum", "tmsum", "side", "conf", "score", "ready"]:
            assert col in sig.columns
        assert sig["side"].dtype == np.int8
        # READY gate: the first 80 bars are not ready
        assert not sig["ready"].iloc[:79].any()
        assert sig["ready"].iloc[79:].all()
        assert sig["score"].iloc[:79].isna().all()
        assert (sig["side"].iloc[:79] == 0).all()
        # the published score is the *previous* bar's raw value
        ready = sig["ready"].to_numpy()
        tssum = sig["tssum"].to_numpy()
        tmsum = sig["tmsum"].to_numpy()
        for i in range(1, n):
            if not ready[i]:
                continue
            raw_prev = (1.0 if tssum[i - 1] >= 0 else -1.0) * np.exp(
                min(max(tmsum[i - 1], -8.0), 8.0)
            )
            assert abs(sig["score"].iloc[i] - raw_prev) < 1e-12
            expected_side = 1 if tssum[i - 1] >= 0 else -1
            assert sig["side"].iloc[i] == expected_side


# --------------------------------------------------------------------------
# 5. Optional real-spec smoke test (skipped when the spec is absent)
# --------------------------------------------------------------------------


def _maybe_real_spec():
    candidates = [
        os.environ.get("YUKA_SPEC_PATH", ""),
        os.path.join(os.path.dirname(_SRC), "spec", "yuka_model.json"),
        "/home/da/桌面/iflow/yukaCTA/spec/yuka_model.json",
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return None


def test_real_spec_smoke():
    path = _maybe_real_spec()
    if path is None:
        print("  (skipped: spec/yuka_model.json not available)")
        return
    from yuka.trees import load_spec

    spec = load_spec(path)
    assert len(spec["trees"]) == 1366
    idx = pd.date_range("2024-01-01", periods=200, freq="60min", tz="UTC")
    rng = np.random.default_rng(11)
    feats = pd.DataFrame(
        {f"f{i}": rng.normal(0, 1, len(idx)) for i in range(60)}, index=idx
    )
    out = evaluate_trees(spec, feats)
    assert out["tssum"].notna().all() and out["tmsum"].notna().all()
    assert np.isfinite(out["tssum"].to_numpy()).all()


# --------------------------------------------------------------------------
# runner
# --------------------------------------------------------------------------


def main() -> int:
    tests = sorted(
        (name, obj)
        for name, obj in globals().items()
        if name.startswith("test_") and callable(obj)
    )
    failures = []
    for name, fn in tests:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            failures.append((name, exc))
            print(f"FAIL {name}: {type(exc).__name__}: {exc}")
        else:
            print(f"PASS {name}")
    print(f"\n{len(tests) - len(failures)}/{len(tests)} tests passed")
    if failures:
        print("failed: " + ", ".join(name for name, _ in failures))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
