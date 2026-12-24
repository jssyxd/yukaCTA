"""Wave 6 priority-matrix checks: causal risk helpers, fold guard, selection.

Run directly::

    python src/yuka/test_wave6_priority.py

Plain asserts, no pytest.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.dirname(_HERE)
sys.path = [p for p in sys.path if os.path.abspath(p or os.getcwd()) != _HERE]
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from yuka.backtest import compute_target_positions  # noqa: E402
from yuka.data import load_governed_bars  # noqa: E402
from yuka.nautilus.costs import CostModel  # noqa: E402
from yuka.nautilus.runner import run_slice  # noqa: E402
from yuka.risk import (  # noqa: E402
    apply_risk_mask,
    cap_exposure,
    causal_drawdown_breaker,
    daily_loss_guard,
    volatility_target_positions,
)
from yuka.strategies import run_strategy  # noqa: E402
from yuka.wave6.priority import (  # noqa: E402
    FAMILIES,
    GRIDS,
    HOLD_FROM,
    select_candidate,
    verify_folds_pre_holdout,
)

REPO = Path(__file__).resolve().parents[2]
LAKE = str(REPO / "data" / "wave5" / "governed")
AUX = str(REPO / "data" / "wave5" / "aux")


def _synthetic_bars(n: int = 400) -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC")
    close = 100.0 * np.exp(np.cumsum(np.full(n, 0.0005)))
    open_ = np.concatenate([[close[0]], close[:-1]])
    return pd.DataFrame(
        {
            "open": open_,
            "high": np.maximum(open_, close) * 1.001,
            "low": np.minimum(open_, close) * 0.999,
            "close": close,
            "volume": np.full(n, 10.0),
        },
        index=idx,
    )


def test_folds_end_before_holdout() -> None:
    for tf, expected in (("1h", 12), ("4h", 9)):
        payload = json.loads((REPO / "reports" / "wave5" / f"folds_{tf}.json").read_text())
        folds = verify_folds_pre_holdout(payload["folds"])
        assert len(folds) == expected, (tf, len(folds))
        for fold in folds:
            assert pd.Timestamp(fold["test_end_ts"]) < pd.Timestamp(HOLD_FROM)
    bad = {"fold": 99, "train_start_ts": "2024-01-01T00:00:00Z",
           "train_end_ts": "2024-02-01T00:00:00Z",
           "val_start_ts": "2024-02-02T00:00:00Z",
           "val_end_ts": "2024-03-01T00:00:00Z",
           "test_start_ts": "2024-03-02T00:00:00Z",
           "test_end_ts": HOLD_FROM}
    try:
        verify_folds_pre_holdout([bad])
    except ValueError:
        pass
    else:
        raise AssertionError("fold reaching holdout was accepted")


def test_vol_target_and_exposure_cap() -> None:
    bars = _synthetic_bars()
    sig = pd.DataFrame({"side": np.ones(len(bars)), "conf": 1.0}, index=bars.index)
    pos = volatility_target_positions(
        bars, sig, target_vol=0.10, vol_window=48, max_leverage=0.5, periods_per_year=8760
    )
    ref = compute_target_positions(
        bars, sig, target_vol=0.10, vol_window=48, sizing="vol_target",
        max_leverage=0.5, periods_per_year=8760,
    )
    assert np.allclose(pos.to_numpy(), ref.to_numpy(), equal_nan=True)
    assert float(pos.abs().max()) <= 0.5 + 1e-12
    assert float(pos.iloc[0]) == 0.0  # vol estimator is warming up -> flat

    capped = cap_exposure(pd.Series([-3.0, 0.5, 2.0, np.nan]), max_leverage=1.0)
    assert capped.tolist()[:3] == [-1.0, 0.5, 1.0]
    assert float(capped.iloc[3]) == 0.0
    try:
        cap_exposure([1.0], max_leverage=0.0)
    except ValueError:
        pass
    else:
        raise AssertionError("zero leverage cap accepted")


def test_drawdown_breaker_is_causal() -> None:
    idx = pd.date_range("2024-01-01", periods=60, freq="1h", tz="UTC")
    base = np.zeros(60)
    base[:10] = -0.03  # breach quickly
    base[10:30] = 0.02
    r1 = pd.Series(base, index=idx)
    mask = causal_drawdown_breaker(r1, max_drawdown=0.15, recover_at=0.05)
    assert float(mask.iloc[0]) == 1.0  # dd after bar 0 ~3%, no breach yet
    assert (mask.to_numpy() == 0.0).any()
    assert float(mask.iloc[-1]) == 1.0  # shadow equity recovered

    # Changing returns from index k onward must not change mask before k.
    k = 8
    base2 = base.copy()
    base2[k:] = 0.05
    r2 = pd.Series(base2, index=idx)
    mask2 = causal_drawdown_breaker(r2, max_drawdown=0.15, recover_at=0.05)
    assert np.array_equal(mask.to_numpy()[:k], mask2.to_numpy()[:k])

    cool = causal_drawdown_breaker(r1, max_drawdown=0.15, recover_at=0.0, cooldown_bars=5)
    assert (cool.to_numpy() == 0.0).sum() >= (mask.to_numpy() == 0.0).sum()


def test_daily_loss_guard_is_causal_and_resets() -> None:
    idx = pd.date_range("2024-01-01 00:00", periods=48, freq="1h", tz="UTC")
    rets = pd.Series(np.zeros(48), index=idx)
    rets.iloc[4] = -0.05
    mask = daily_loss_guard(rets, max_daily_loss=0.03)
    assert mask.iloc[:4].to_numpy().tolist() == [1.0, 1.0, 1.0, 1.0]
    assert mask.iloc[4] == 0.0
    assert mask.iloc[23] == 0.0
    assert mask.iloc[24] == 1.0  # new UTC day resets

    rets2 = rets.copy()
    rets2.iloc[10:] = 0.01
    mask2 = daily_loss_guard(rets2, max_daily_loss=0.03)
    assert np.array_equal(mask.to_numpy()[:10], mask2.to_numpy()[:10])

    sig = pd.DataFrame({"side": [1.0, -1.0, 1.0], "conf": 1.0},
                       index=pd.date_range("2024-01-01", periods=3, freq="1h", tz="UTC"))
    masked = apply_risk_mask(sig, pd.Series([1.0, 0.0, 1.0], index=sig.index))
    assert masked["side"].tolist() == [1.0, 0.0, 1.0]


def test_selection_prefers_default_on_ties_and_grids_are_small() -> None:
    for slug, grid in GRIDS.items():
        assert 1 <= len(grid) <= 4, (slug, len(grid))
        assert sum(1 for c in grid if c.is_default) == 1
    for family in FAMILIES:
        assert 1 <= len(family.grid) <= 4
    grid = GRIDS["market-regime-transition-map-strategy"]
    default = next(c for c in grid if c.is_default)
    picked = select_candidate({c.name: 1.0 for c in grid}, grid)
    assert picked.name == default.name
    picked = select_candidate({c.name: 1.0 for c in grid} | {"fast": 2.0}, grid)
    assert picked.name == "fast"
    picked = select_candidate({c.name: float("nan") for c in grid}, grid)
    assert picked.name == default.name


def test_real_slice_vol_target_reconciles() -> None:
    payload = json.loads((REPO / "reports" / "wave5" / "folds_4h.json").read_text())
    fold = verify_folds_pre_holdout(payload["folds"])[0]
    bars = load_governed_bars("BTCUSDT", "4h", lake_dir=LAKE, aux_dir=AUX)
    bars = bars.loc[bars.index < pd.Timestamp(HOLD_FROM)].copy()
    out = run_strategy(
        "market-regime-transition-map-strategy", bars,
        {"fast_len": 12, "slow_len": 34},
    )
    pos = pd.to_numeric(out["position"], errors="coerce").fillna(0.0).clip(-1, 1)
    sig = pd.DataFrame(
        {"close_time": bars.index.astype("datetime64[ns, UTC]").astype(str),
         "side": np.sign(pos.to_numpy(dtype=float)), "conf": 1.0}
    )
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "signal.parquet"
        sig.to_parquet(path, index=False)
        res = run_slice(
            "BTCUSDT", "4h",
            start=fold["test_start_ts"], end=fold["test_end_ts"],
            fold_name="fold_00", lake_dir=LAKE, aux_dir=AUX,
            path="ml_direct", signal_file=str(path),
            sizing="vol_target", target_vol=0.10, vol_window=180, max_leverage=1.0,
            cost_model=CostModel(), include_cost_ladder=False, include_nautilus=True,
            include_returns=True,
        )
    assert res["reconciliation"]["passed"], res["reconciliation"]
    assert len(res["nautilus"]["returns_net"]) == res["n_bars"]
    assert pd.Timestamp(res["window_end_utc"]) < pd.Timestamp(HOLD_FROM)


def main() -> int:
    tests = [
        test_folds_end_before_holdout,
        test_vol_target_and_exposure_cap,
        test_drawdown_breaker_is_causal,
        test_daily_loss_guard_is_causal_and_resets,
        test_selection_prefers_default_on_ties_and_grids_are_small,
        test_real_slice_vol_target_reconciles,
    ]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"OK {len(tests)} tests")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
