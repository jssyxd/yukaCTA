"""Self-checking tests for the yukaCTA validation harness.

Run them directly::

    python src/yuka/test_backtest.py

No pytest needed: every check is a plain ``assert`` and the module runs all
``test_*`` functions when executed as a script.  A non-zero exit code means a
check failed.

What is verified here (the properties the rest of the project relies on):

1. metrics arithmetic (hand-computed values),
2. **no look-ahead**: a signal that knows the outcome of the bar it is
   traded on must not make money, while the same-bar-execution variant does
   (that is what gives the test its power),
3. fee/slippage accounting on a hand-computed example,
4. purge / embargo window boundaries of the walk-forward,
5. Monte-Carlo reproducibility under a fixed seed,
6. sizing maths, maker fills, panel aggregation and the white-hat battery.
"""

from __future__ import annotations

import math
import os
import sys

# Drop the script directory (``src/yuka``) from sys.path: when this file runs
# as a script it is sys.path[0], and any module inside it whose name collides
# with a stdlib module would shadow the real one for every later import
# (pandas imports ``signal`` transitively).  This must happen BEFORE numpy and
# pandas are imported.
_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.dirname(_HERE)
sys.path = [p for p in sys.path if os.path.abspath(p or os.getcwd()) != _HERE]
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)  # .../src  ->  import yuka.*

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from yuka.backtest import (  # noqa: E402
    compute_target_positions,
    realised_volatility,
    run_backtest,
    run_panel_backtest,
)
from yuka.metrics import compute_metrics  # noqa: E402
from yuka.validation import (  # noqa: E402
    cost_sensitivity,
    is_oos_split,
    monte_carlo,
    regime_stability,
    walk_forward,
    white_hat_tests,
)


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def make_bars(n: int = 2000, seed: int = 0, drift: float = 0.0) -> pd.DataFrame:
    """A random-walk 60-minute bar frame indexed by UTC bar-close time."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC")
    steps = rng.normal(drift, 0.004, n)
    close = 100.0 * np.exp(np.cumsum(steps))
    open_ = np.concatenate([[100.0], close[:-1]])
    bars = pd.DataFrame(
        {
            "open": open_,
            "high": np.maximum(open_, close) * 1.001,
            "low": np.minimum(open_, close) * 0.999,
            "close": close,
            "volume": rng.random(n) * 1000.0,
        },
        index=idx,
    )
    return bars


def make_signal(bars: pd.DataFrame, side: np.ndarray, conf=None) -> pd.DataFrame:
    n = len(bars)
    if conf is None:
        conf = np.ones(n)
    return pd.DataFrame(
        {"side": np.asarray(side, dtype="float64"), "conf": np.asarray(conf, dtype="float64")},
        index=bars.index,
    )


# --------------------------------------------------------------------------
# 1. metrics
# --------------------------------------------------------------------------
def test_metrics_hand_computed():
    r = pd.Series([0.01, -0.02, 0.03, 0.00])
    m = compute_metrics(r, periods_per_year=252)
    total = float(np.prod(1.0 + r.to_numpy()) - 1.0)
    assert abs(m["total_return"] - total) < 1e-12, m
    assert m["n_bars"] == 4
    # drawdown of the compounded curve (baseline 1.0 included)
    eq = np.cumprod(1.0 + r.to_numpy())
    expected_dd = float(np.min(np.concatenate([[1.0], eq]) / np.maximum.accumulate(np.concatenate([[1.0], eq])) - 1.0))
    assert abs(m["max_drawdown"] - expected_dd) < 1e-12, m
    # sharpe: mean / sample-std * sqrt(periods)
    expected_sharpe = float(r.mean() / r.std(ddof=1) * math.sqrt(252))
    assert abs(m["sharpe"] - expected_sharpe) < 1e-9, m
    # hit rate over non-zero bars only
    assert abs(m["hit_rate"] - 2.0 / 3.0) < 1e-12, m
    # profit factor = gains / losses
    assert abs(m["profit_factor"] - (0.04 / 0.02)) < 1e-12, m
    # empty input is well defined
    empty = compute_metrics(pd.Series([], dtype="float64"))
    assert empty["n_bars"] == 0


# --------------------------------------------------------------------------
# 2. no look-ahead
# --------------------------------------------------------------------------
def test_no_lookahead_future_signal():
    """A signal derived from the *future* of the bar it is traded on must not
    produce profit; the same-bar-execution variant must (that is the power of
    the test).

    ``future_signal[t] = sign(close[t] - open[t])`` knows the outcome of bar
    ``t``.  A correct harness trades bar ``t+1`` with it and therefore earns
    nothing; a harness that executed ``signal[t]`` at bar ``t``'s open would
    earn the peeked move.  The second case is emulated by shifting the signal
    one bar *earlier* (``position[t] = signal[t]``) and must profit.
    """
    bars = make_bars(1500, seed=3)
    intrabar = bars["close"].to_numpy() - bars["open"].to_numpy()
    future_side = np.where(intrabar > 0, 1.0, np.where(intrabar < 0, -1.0, 0.0))
    sig = make_signal(bars, future_side)

    correct = run_backtest(bars, sig, fee_bps=0.0, slippage_bps=0.0)
    gross = float(correct["returns_gross"].sum())
    # the peeked move is uncorrelated with the *next* bar -> no systematic profit
    assert abs(gross) < 0.5 * bars["close"].to_numpy().std(), gross

    # power check: same-bar execution of the same signal profits
    buggy = run_backtest(bars, sig.shift(-1), fee_bps=0.0, slippage_bps=0.0)
    buggy_gross = float(buggy["returns_gross"].sum())
    assert buggy_gross > 5.0 * abs(gross), (buggy_gross, gross)


def test_positions_are_lagged_one_bar():
    """Structural no-look-ahead: position[t] == target[t-1] (taker model)."""
    bars = make_bars(500, seed=5)
    side = np.sign(np.sin(np.arange(len(bars)) / 7.0))
    sig = make_signal(bars, side, conf=np.full(len(bars), 0.7))
    res = run_backtest(bars, sig, sizing="fixed")
    target = res["target_position"].to_numpy()
    pos = res["positions"].to_numpy()
    assert pos[0] == 0.0
    assert np.allclose(pos[1:], target[:-1]), "position must be the previous bar's target"


def test_impulse_bar_is_not_captured():
    """A +100% bar that the signal only learns about at its close cannot be
    captured by the harness."""
    n = 200
    idx = pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC")
    close = np.full(n, 100.0)
    open_ = np.full(n, 100.0)
    close[100] = 200.0  # the impulse
    bars = pd.DataFrame(
        {"open": open_, "high": np.maximum(open_, close), "low": np.minimum(open_, close),
         "close": close, "volume": 1.0},
        index=idx,
    )
    side = np.zeros(n)
    side[100] = 1.0  # "long" is only known at the close of bar 100
    sig = make_signal(bars, side)
    res = run_backtest(bars, sig, fee_bps=0.0, slippage_bps=0.0)
    assert abs(float(res["returns_gross"].sum())) < 1e-12, res["returns_gross"].sum()
    assert float(res["equity"].iloc[-1]) == 1.0


# --------------------------------------------------------------------------
# 3. cost accounting
# --------------------------------------------------------------------------
def test_fee_accounting_hand_computed():
    """Flat prices, one position change -> cost is exactly |dp| * (fee+slip)."""
    n = 6
    idx = pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC")
    bars = pd.DataFrame(
        {"open": 100.0, "high": 100.0, "low": 100.0, "close": 100.0, "volume": 1.0}, index=idx
    )
    side = np.zeros(n)
    side[1:] = 1.0            # one trade of size 1.0 at the open of bar 1
    sig = make_signal(bars, side)

    res = run_backtest(bars, sig, fee_bps=5.0, slippage_bps=2.0, sizing="fixed")
    expected_cost = 1.0 * (5.0 + 2.0) / 1e4
    assert abs(res["costs"]["total"] - expected_cost) < 1e-15, res["costs"]
    assert abs(res["costs"]["fee"] - 5.0e-4) < 1e-15
    assert abs(res["costs"]["slippage"] - 2.0e-4) < 1e-15
    # flat prices -> no gross PnL, the whole net return is the cost
    assert abs(float(res["returns_gross"].abs().max())) < 1e-15
    assert abs(float(res["returns_net"].sum()) + expected_cost) < 1e-15
    assert abs(float(res["turnover"].sum()) - 1.0) < 1e-15
    assert res["n_trades"] == 1

    # a flip costs twice as much (close 1.0, open -1.0 -> traded notional 2.0)
    side2 = np.zeros(n)
    side2[1] = 1.0
    side2[2] = 1.0
    side2[3] = -1.0
    side2[4] = -1.0
    side2[5] = -1.0
    sig2 = make_signal(bars, side2)
    res2 = run_backtest(bars, sig2, fee_bps=5.0, slippage_bps=2.0, sizing="fixed")
    assert abs(res2["costs"]["total"] - 3.0 * expected_cost) < 1e-15, res2["costs"]
    assert res2["n_trades"] == 2


def test_constant_long_reproduces_buy_and_hold():
    """Reference result: a constant long position with no costs must equal
    buy-and-hold (close[-1] / open[1] - 1)."""
    bars = make_bars(500, seed=71)
    sig = make_signal(bars, np.ones(len(bars)))
    res = run_backtest(bars, sig, fee_bps=0.0, slippage_bps=0.0, sizing="fixed")
    o = bars["open"].to_numpy()
    c = bars["close"].to_numpy()
    expected = c[-1] / o[1] - 1.0
    assert abs(res["metrics"]["total_return"] - expected) < 1e-10, (
        res["metrics"]["total_return"], expected)
    # and the equity curve matches the compounded path
    eq = res["equity"].to_numpy()
    assert abs(eq[-1] - (1.0 + expected)) < 1e-10
    # a constant short position earns the mirror image *per bar* (the
    # compounded total is asymmetric, so it is checked bar by bar)
    short = run_backtest(bars, make_signal(bars, -np.ones(len(bars))),
                         fee_bps=0.0, slippage_bps=0.0, sizing="fixed")
    assert np.allclose(short["returns_gross"].to_numpy(),
                       -res["returns_gross"].to_numpy(), atol=1e-12)


def test_zero_cost_model_equals_gross():
    bars = make_bars(300, seed=7)
    sig = make_signal(bars, np.sign(np.sin(np.arange(300) / 11.0)))
    res = run_backtest(bars, sig, fee_bps=0.0, slippage_bps=0.0)
    assert abs(float(res["costs"]["total"])) < 1e-15
    assert np.allclose(res["returns_net"].to_numpy(), res["returns_gross"].to_numpy())


def test_funding_cost_accounting():
    bars = make_bars(300, seed=11)
    sig = make_signal(bars, np.ones(len(bars)))
    funding = pd.Series(0.0001, index=bars.index)
    res = run_backtest(bars, sig, fee_bps=0.0, slippage_bps=0.0, funding_rate=funding,
                       sizing="fixed")
    expected = float((res["positions"] * funding).sum())
    assert abs(res["costs"]["funding"] - expected) < 1e-12
    assert abs(float(res["returns_net"].sum()) - (float(res["returns_gross"].sum()) - expected)) < 1e-12


# --------------------------------------------------------------------------
# 4. sizing
# --------------------------------------------------------------------------
def test_vol_target_sizing_math():
    bars = make_bars(1500, seed=13)
    side = np.sign(np.sin(np.arange(len(bars)) / 20.0))
    conf = np.full(len(bars), 0.5)
    sig = make_signal(bars, side, conf)
    target_vol, vol_window, max_leverage = 0.10, 500, 1.0
    res = run_backtest(bars, sig, target_vol=target_vol, vol_window=vol_window,
                       max_leverage=max_leverage)
    rv = realised_volatility(bars, vol_window).to_numpy()
    manual = side * conf * (target_vol / rv)
    manual = np.clip(manual, -max_leverage, max_leverage)
    manual = np.where(np.isfinite(rv) & (rv > 0), manual, 0.0)
    assert np.allclose(res["target_position"].to_numpy(), manual, equal_nan=True)
    # the position is never larger than the leverage cap
    assert res["positions"].abs().max() <= max_leverage + 1e-12
    # and the sizing is capped by the vol estimator: a higher target vol
    # cannot push the position above the cap
    res_hi = run_backtest(bars, sig, target_vol=10.0, vol_window=vol_window,
                           max_leverage=max_leverage)
    assert res_hi["positions"].abs().max() <= max_leverage + 1e-12


def test_fixed_sizing():
    bars = make_bars(200, seed=17)
    side = np.sign(np.sin(np.arange(200) / 5.0))
    conf = np.full(200, 0.3)
    sig = make_signal(bars, side, conf)
    res = run_backtest(bars, sig, sizing="fixed")
    manual = np.concatenate([[0.0], (side * conf)[:-1]])
    assert np.allclose(res["positions"].to_numpy(), manual)


# --------------------------------------------------------------------------
# 5. maker fill model
# --------------------------------------------------------------------------
def test_maker_fill_model():
    """A passive limit is filled only when the next bar trades through it."""

    n = 8
    idx = pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC")

    def frame(open_, high, low, close) -> pd.DataFrame:
        return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close,
                             "volume": 1.0}, index=idx)

    side = np.zeros(n)
    side[1:] = 1.0            # buy at the close of bar 1, keep it

    # (a) the market opens above the limit (100) and trades down to it ->
    #     passive fill at the limit price, maker fee only
    open_a = np.array([100.0] * n)
    high_a = np.array([100.0] * n)
    low_a = np.array([100.0] * n)
    close_a = np.array([100.0] * n)
    open_a[2], high_a[2], low_a[2] = 100.5, 101.0, 99.0
    bars = frame(open_a, high_a, low_a, close_a)
    sig = make_signal(bars, side)
    res = run_backtest(bars, sig, cost_model="maker", maker_fee_bps=1.0,
                        fee_bps=5.0, sizing="fixed")
    assert res["positions"].iloc[1] == 0.0, res["positions"]
    assert res["positions"].iloc[2] == 1.0, res["positions"]
    assert res["fill_price"].iloc[2] == 100.0, res["fill_price"]
    assert abs(res["costs"]["fee"] - 1.0e-4) < 1e-15, res["costs"]  # maker fee
    assert res["costs"]["slippage"] == 0.0
    assert res["n_trades"] == 1

    # (b) the market runs away from the limit (every low is above the previous
    #     close) -> the order is never touched and never fills
    open_b = np.array([100.0] * n)
    high_b = np.array([100.0] * n)
    low_b = np.array([100.0] * n)
    close_b = np.array([100.0] * n)
    for i in range(2, n):
        open_b[i] = 100.0 + 0.1 * (i - 1)
        close_b[i] = open_b[i] - 0.05
        low_b[i] = close_b[i]
        high_b[i] = open_b[i] + 0.05
    bars = frame(open_b, high_b, low_b, close_b)
    sig = make_signal(bars, side)
    res = run_backtest(bars, sig, cost_model="maker", maker_fee_bps=1.0,
                        fee_bps=5.0, sizing="fixed")
    assert res["positions"].iloc[2] == 0.0, res["positions"]
    assert res["costs"]["total"] == 0.0, res["costs"]
    assert res["n_trades"] == 0


# --------------------------------------------------------------------------
# 6. walk-forward boundaries
# --------------------------------------------------------------------------
def test_purge_and_embargo_boundaries():
    bars = make_bars(6000, seed=19)
    sig = make_signal(bars, np.sign(np.sin(np.arange(6000) / 30.0)))
    train, test, step, purge, embargo = 1000, 500, 1000, 24, 24
    wf = walk_forward(bars, sig, train_window_bars=train, test_window_bars=test,
                      step_bars=step, purge_bars=purge, embargo_bars=embargo)
    assert wf["n_windows"] >= 1
    prev_test_end = None
    for w in wf["windows"]:
        # purge: exactly `purge_bars` bars between the end of training and the
        # start of the test window
        assert w["test_start_idx"] - w["train_end_idx"] == purge, w
        # training never overlaps the test window
        assert w["train_end_idx"] <= w["test_start_idx"], w
        # training has the requested length (unless the embargo shortened it)
        assert w["train_bars"] == train or w["short_train_window"], w
        # embargo: the bars right after the previous test window are not used
        if prev_test_end is not None:
            assert (
                w["train_end_idx"] <= prev_test_end
                or w["train_start_idx"] >= prev_test_end + embargo
            ), (w, prev_test_end)
        # test windows do not overlap
        if prev_test_end is not None:
            assert w["test_start_idx"] >= prev_test_end, w
        prev_test_end = w["test_end_idx"]


def test_walk_forward_oos_matches_direct_run():
    bars = make_bars(3000, seed=23)
    sig = make_signal(bars, np.sign(np.sin(np.arange(3000) / 25.0)))
    wf = walk_forward(bars, sig, train_window_bars=500, test_window_bars=400,
                      step_bars=800, purge_bars=10, embargo_bars=10)
    assert wf["n_windows"] >= 1
    w = wf["windows"][0]
    direct = run_backtest(bars.iloc[w["test_start_idx"]:w["test_end_idx"]],
                          sig.iloc[w["test_start_idx"]:w["test_end_idx"]])
    got = wf["oos_returns"].iloc[w["test_start_idx"]:w["test_end_idx"]].to_numpy()
    assert np.allclose(got, direct["returns_net"].to_numpy())
    # nothing outside the test windows is filled in
    outside = wf["oos_returns"].dropna()
    assert len(outside) == sum(w["test_bars"] for w in wf["windows"])


# --------------------------------------------------------------------------
# 7. IS/OOS
# --------------------------------------------------------------------------
def test_is_oos_split_and_overfit_flag():
    n = 4000
    bars = make_bars(n, seed=29)
    # the signal only works in the first 70% of the sample
    side = np.zeros(n)
    side[: int(n * 0.7)] = np.sign(np.sin(np.arange(int(n * 0.7)) / 30.0))
    sig = make_signal(bars, side)
    res = is_oos_split(bars, sig, split_ratio=0.7)
    assert res["n_is"] + res["n_oos"] == n
    assert res["split_index"] == int(n * 0.7)
    assert res["overfit"]["verdict"] in (
        "is_materially_better_than_oos",
        "oos_nonpositive",
        "consistent",
    )
    # the OOS leg of this signal is flat -> no edge
    assert abs(res["oos_metrics"]["total_return"]) < 1e-9


# --------------------------------------------------------------------------
# 8. Monte Carlo
# --------------------------------------------------------------------------
def test_monte_carlo_reproducible():
    rng = np.random.default_rng(31)
    r = pd.Series(rng.normal(0.0002, 0.01, 1000))
    a = monte_carlo(r, n_sims=200, seed=42)
    b = monte_carlo(r, n_sims=200, seed=42)
    c = monte_carlo(r, n_sims=200, seed=43)
    assert np.allclose(a["sharpe"], b["sharpe"]), "same seed must reproduce exactly"
    assert not np.allclose(a["sharpe"], c["sharpe"]), "different seeds must differ"
    assert a["p5_sharpe"] <= a["p50_sharpe"] <= a["p95_sharpe"]
    assert 0.0 <= a["prob_positive"] <= 1.0
    assert abs(a["prob_positive"] + a["prob_sharpe_nonpositive"] - 1.0) < 1e-12
    assert a["n_sims"] == 200
    # a deterministic block bootstrap of a constant series has no dispersion
    const = monte_carlo(pd.Series(np.full(100, 0.001)), n_sims=50, seed=1)
    assert const["std_sharpe"] < 1e-9 or np.isnan(const["std_sharpe"])


# --------------------------------------------------------------------------
# 9. panel
# --------------------------------------------------------------------------
def test_panel_backtest_aggregation():
    bars_a = make_bars(800, seed=41)
    bars_b = make_bars(800, seed=43)
    sig_a = make_signal(bars_a, np.sign(np.sin(np.arange(800) / 20.0)))
    sig_b = make_signal(bars_b, np.sign(np.sin(np.arange(800) / 25.0)))
    panels = {"A": (bars_a, sig_a), "B": (bars_b, sig_b)}
    res = run_panel_backtest(panels, target_vol=0.1, vol_window=200)
    assert res["weights"] == {"A": 0.5, "B": 0.5}
    ra = run_backtest(bars_a, sig_a, target_vol=0.1, vol_window=200)["returns_net"]
    rb = run_backtest(bars_b, sig_b, target_vol=0.1, vol_window=200)["returns_net"]
    combined = 0.5 * ra + 0.5 * rb
    assert np.allclose(res["returns_net"].to_numpy(), combined.to_numpy())
    assert set(res["per_symbol"]) == {"A", "B"}


# --------------------------------------------------------------------------
# 10. white-hat battery
# --------------------------------------------------------------------------
def test_white_hat_battery_shape_and_findings():
    bars = make_bars(1200, seed=47)
    sig = make_signal(bars, np.sign(np.sin(np.arange(1200) / 15.0)))
    wh = white_hat_tests(bars, sig, n_sign_flips=5, seed=3)
    names = [t["name"] for t in wh["tests"]]
    for expected in (
        "shift_forward",
        "shift_backward",
        "sign_flip",
        "feature_permutation",
        "turnover_sanity",
        "signal_persistence",
        "exposure_concentration",
    ):
        assert expected in names, names
    for t in wh["tests"]:
        for key in ("name", "statistic", "null_hypothesis", "passes", "detail"):
            assert key in t, t
        assert isinstance(t["passes"], bool)
        assert t["null_hypothesis"]
        assert isinstance(t["statistic"], dict) and t["statistic"], t["name"]
    # every test must expose the statistic its pass criterion is based on
    flip = [t for t in wh["tests"] if t["name"] == "sign_flip"][0]
    for key in ("baseline_sharpe", "null_p95_sharpe", "empirical_p_value", "n_draws"):
        assert key in flip["statistic"], (key, flip["statistic"])
    fwd = [t for t in wh["tests"] if t["name"] == "shift_forward"][0]
    for key in ("baseline_sharpe", "shifted_sharpe", "delta"):
        assert key in fwd["statistic"], (key, fwd["statistic"])
    pers = [t for t in wh["tests"] if t["name"] == "signal_persistence"][0]
    for key in ("flip_fraction", "n_runs", "mean_run_length", "max_run_length"):
        assert key in pers["statistic"], (key, pers["statistic"])
    # the sign flip test must not pass for a signal with no edge
    flip = [t for t in wh["tests"] if t["name"] == "sign_flip"][0]
    assert flip["passes"] is False, flip


def test_white_hat_detects_lookahead_signal():
    """A feature that peeks into the future is flagged by the shift tests.

    The signal below is built on a *centred* moving average: the feature at
    bar ``t`` uses returns up to ``t+5``, i.e. it contains look-ahead.  Such
    a signal keeps making money even when it is shifted one bar into the
    future, which is exactly the signature the backward-shift test looks for.
    """
    bars = make_bars(1500, seed=53)
    ret = np.log(bars["close"]).diff().to_numpy()
    centred = pd.Series(ret).rolling(11, center=True).mean().to_numpy()
    peek_side = np.where(np.nan_to_num(centred) > 0, 1.0, np.where(np.nan_to_num(centred) < 0, -1.0, 0.0))
    sig = make_signal(bars, peek_side)
    wh = white_hat_tests(bars, sig, n_sign_flips=5, seed=5)
    shift_bwd = [t for t in wh["tests"] if t["name"] == "shift_backward"][0]
    assert shift_bwd["statistic"]["shifted_sharpe"] > 0, shift_bwd
    assert "look-ahead" in shift_bwd["detail"], shift_bwd["detail"]
    assert shift_bwd["passes"] is False, shift_bwd


# --------------------------------------------------------------------------
# 11. cost sensitivity / regimes
# --------------------------------------------------------------------------
def test_cost_sensitivity_and_breakeven():
    bars = make_bars(1200, seed=59)
    # a slow, mild signal: positive gross edge, killed by costs
    side = np.sign(np.sin(np.arange(1200) / 40.0))
    sig = make_signal(bars, side, conf=np.full(1200, 0.2))
    cs = cost_sensitivity(bars, sig, fee_bps=5.0, slippage_bps=2.0, multiples=(0.5, 1.0, 2.0, 5.0))
    sharpes = cs["sharpe_by_multiple"]
    assert sharpes[0.5] > sharpes[1.0] > sharpes[2.0] > sharpes[5.0], sharpes
    assert cs["gross_sharpe"] > cs["net_sharpe"]
    assert cs["breakeven_multiple"] is None or cs["breakeven_multiple"] > 0


def test_regime_stability_report():
    bars = make_bars(4000, seed=61)
    sig = make_signal(bars, np.sign(np.sin(np.arange(4000) / 30.0)))
    res = run_backtest(bars, sig)
    reg = regime_stability(bars, res["returns_net"])
    assert len(reg["by_half_year"]) >= 1
    assert len(reg["by_vol_regime"]) == 3
    assert "sharpe" in reg["by_half_year"].columns


def _mean_reverting_bars(n: int = 4000, kappa: float = 0.05, eps_sd: float = 0.002,
                         seed: int = 303) -> tuple:
    """A slow mean-reverting price and the contrarian signal built on it.

    The signal ``sig[t] = -sign(x[t-1])`` is a *forecast for the move of bar
    t* computed from the data through the close of bar ``t-1``: it carries
    exactly one bar of lag, and it is tied to a specific target bar.  That
    makes the three timing variants behave differently in a controlled way:

    * baseline (the signal used 2 bars late)  -> the edge is stale,
    * live timing (used 1 bar late)           -> the edge is at its maximum,
    * one bar early                           -> the edge is destroyed.

    This is the structure the look-ahead probe relies on.
    """
    rng = np.random.default_rng(seed)
    x = np.zeros(n)
    eps = rng.normal(0.0, eps_sd, n)
    for i in range(1, n):
        x[i] = -kappa * x[i - 1] + eps[i]
    price = 100.0 + x
    idx = pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC")
    open_ = np.concatenate([[price[0]], price[:-1]])
    bars = pd.DataFrame(
        {
            "open": open_,
            "high": np.maximum(open_, price) * 1.003,
            "low": np.minimum(open_, price) * 0.997,
            "close": price,
            "volume": 1.0,
        },
        index=idx,
    )
    side = np.concatenate([[0.0], -np.sign(x[:-1])])
    sig = pd.DataFrame({"side": side, "conf": np.ones(n)}, index=idx)
    return bars, sig


def test_correctly_lagged_signal_is_not_flagged_as_lookahead():
    """Regression test for the defect the captain found.

    The delivered signal carries one bar of lag already (the TDX ``REF(x,1)``
    of the yukaCTA head).  The look-ahead probe must therefore inject
    ``signal_lag_bars + 1`` bars of future information -- not one.  With the
    wrong offset the probe merely removes the harness's own extra bar of
    conservatism, the Sharpe *improves*, and the test wrongly reports
    look-ahead in the feature layer.
    """
    bars, sig = _mean_reverting_bars()
    zero_cost = dict(fee_bps=0.0, slippage_bps=0.0, sizing="fixed")

    base = run_backtest(bars, sig, **zero_cost)
    # the "live timing" variant (out[t] = sig[t+1]) trades with the freshest
    # honest information and must therefore be *better* -- that improvement is
    # exactly what the old (wrong) probe used to misread as look-ahead
    live = run_backtest(bars, sig.shift(-1), **zero_cost)
    assert live["metrics"]["sharpe"] > base["metrics"]["sharpe"], (
        "precondition: fresher (but honest) information must help",
        base["metrics"]["sharpe"], live["metrics"]["sharpe"])

    # with the correct declaration the probe injects 2 bars of look-ahead and
    # the (misaligned) probe destroys the edge -> no look-ahead reported
    wh = white_hat_tests(bars, sig, signal_lag_bars=1, n_sign_flips=5, seed=3,
                          **zero_cost)
    bwd = [t for t in wh["tests"] if t["name"] == "shift_backward"][0]
    assert bwd["statistic"]["look_ahead_probe_offset_bars"] == 2, bwd["statistic"]
    assert bwd["statistic"]["signal_lag_bars"] == 1, bwd["statistic"]
    assert bwd["passes"] is True, bwd["detail"]
    assert "look-ahead in the feature layer" not in bwd["detail"], bwd["detail"]

    # the same signal declared as *unlagged* is flagged -- this is the false
    # positive that was reported; it must not happen for a correctly
    # declared signal, and the declaration is what decides it
    wh0 = white_hat_tests(bars, sig, signal_lag_bars=0, n_sign_flips=5, seed=3,
                           **zero_cost)
    bwd0 = [t for t in wh0["tests"] if t["name"] == "shift_backward"][0]
    assert bwd0["statistic"]["look_ahead_probe_offset_bars"] == 1, bwd0["statistic"]
    assert bwd0["passes"] is False, bwd0["detail"]


def test_lookahead_probe_offset_tracks_signal_lag_bars():
    """The probe offset must be ``signal_lag_bars + 1`` and the probe must
    really be the signal shifted by that many bars."""
    bars, sig = _mean_reverting_bars(n=2000)
    zero_cost = dict(fee_bps=0.0, slippage_bps=0.0, sizing="fixed")
    for lag in (0, 1, 2, 3):
        wh = white_hat_tests(bars, sig, signal_lag_bars=lag, n_sign_flips=3, seed=1,
                              **zero_cost)
        stat = [t for t in wh["tests"] if t["name"] == "shift_backward"][0]["statistic"]
        assert stat["look_ahead_probe_offset_bars"] == lag + 1, stat
        assert stat["signal_lag_bars"] == lag, stat
        # the probe's Sharpe is the Sharpe of the independently shifted signal
        expected = run_backtest(bars, sig.shift(-(lag + 1)), **zero_cost)
        assert abs(stat["shifted_sharpe"] - expected["metrics"]["sharpe"]) < 1e-9, stat


def test_sign_flip_null_is_turnover_matched():
    """The null must keep the baseline's turnover.

    A per-bar sign flip turns a 2%-flip strategy into a 50%-flip machine: it
    pays an order of magnitude more costs, so a comparison against it
    measures the cost difference instead of directional skill.
    """
    bars = make_bars(3000, seed=103)
    # a slow, persistent signal -> very few flips
    side = np.sign(np.sin(np.arange(len(bars)) / 120.0))
    sig = make_signal(bars, side)

    wh = white_hat_tests(bars, sig, n_sign_flips=20, seed=5)
    stat = [t for t in wh["tests"] if t["name"] == "sign_flip"][0]["statistic"]

    assert stat["null_model"].startswith("run-preserving"), stat["null_model"]
    # the matched null has the same order of magnitude of turnover ...
    ratio = stat["null_turnover_ratio"]
    assert 0.2 <= ratio <= 3.0, stat
    # ... while the per-bar flip explodes it by an order of magnitude
    perbar_ratio = stat["per_bar_flip_diagnostic"]["turnover_ratio"]
    assert perbar_ratio > 5.0, stat["per_bar_flip_diagnostic"]
    # and the cost effect shows up in the per-bar null's net Sharpe
    assert stat["per_bar_flip_diagnostic"]["mean_net_sharpe"] < stat["null_net_mean_sharpe"], stat


def test_zero_edge_low_turnover_strategy_does_not_pass_sign_flip():
    """A strategy with no directional edge must not be certified by the
    sign-flip test -- the matched null is centred on zero, so a zero-edge
    strategy sits inside the null distribution."""
    bars = make_bars(3000, seed=107)
    rng = np.random.default_rng(108)
    # random long runs, independent of the returns -> no edge, low turnover
    side = np.zeros(len(bars))
    i = 0
    while i < len(bars):
        length = int(rng.integers(30, 90))
        side[i:i + length] = rng.choice([-1.0, 1.0])
        i += length
    sig = make_signal(bars, side)

    wh = white_hat_tests(bars, sig, n_sign_flips=30, seed=9)
    flip = [t for t in wh["tests"] if t["name"] == "sign_flip"][0]
    stat = flip["statistic"]
    assert abs(stat["baseline_sharpe"]) < 1.0, stat["baseline_sharpe"]
    assert flip["passes"] is False, flip["detail"]
    # the null is centred on zero -> the baseline cannot beat its p95
    assert stat["baseline_sharpe"] <= stat["null_p95_sharpe"], stat


# --------------------------------------------------------------------------
# runner
# --------------------------------------------------------------------------
def main() -> int:
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)]
    failed = []
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except Exception as exc:  # noqa: BLE001
            failed.append((name, exc))
            print(f"FAIL  {name}: {exc}")
    print(f"\n{len(tests) - len(failed)}/{len(tests)} tests passed")
    if failed:
        print("failed:", ", ".join(n for n, _ in failed))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
