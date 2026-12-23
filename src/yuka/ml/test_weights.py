"""Tests for D1 deterministic training-fold weights."""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from yuka.ml.weights import (  # noqa: E402
    decay_weights_raw,
    fold_train_weights,
    unit_weights,
    weights_config,
)


def test_decay_formula_exact() -> None:
    val_start = pd.Timestamp("2025-06-01T00:00:00Z")
    idx = pd.DatetimeIndex(
        [
            val_start,
            val_start - pd.Timedelta(days=180),
            val_start - pd.Timedelta(days=720),
            val_start + pd.Timedelta(days=2),  # age clamped to 0
        ]
    )
    raw = decay_weights_raw(idx, val_start)
    assert raw.iloc[0] == pytest.approx(1.0)
    assert raw.iloc[1] == pytest.approx(0.5)
    assert raw.iloc[2] == pytest.approx(0.25)  # floor dominates 0.5**4
    assert raw.iloc[3] == pytest.approx(1.0)


def test_normalized_mean_one_and_monotone() -> None:
    val_start = pd.Timestamp("2025-06-01T00:00:00Z")
    idx = pd.date_range("2024-01-01T01:00:00Z", "2025-05-01T00:00:00Z", freq="1D")
    w = fold_train_weights(idx, val_start)
    assert float(w.mean()) == pytest.approx(1.0, rel=1e-12)
    # Newer rows receive larger raw weight; floor values share the minimum.
    assert w.iloc[-1] > w.iloc[0]
    assert np.allclose(w.to_numpy() / w.max(), decay_weights_raw(idx, val_start).to_numpy() / decay_weights_raw(idx, val_start).max())


def test_floor_binds_for_old_rows() -> None:
    val_start = pd.Timestamp("2025-06-01T00:00:00Z")
    old = pd.date_range("2021-01-01T00:00:00Z", "2021-06-01T00:00:00Z", freq="1D")
    raw = decay_weights_raw(old, val_start)
    assert np.allclose(raw.to_numpy(), 0.25)


def test_holdout_row_rejected() -> None:
    idx = pd.date_range("2025-12-19T00:00:00Z", "2025-12-21T00:00:00Z", freq="1h")
    with pytest.raises(ValueError, match="holdout"):
        fold_train_weights(idx, "2025-12-22T00:00:00Z")
    idx_exact = pd.DatetimeIndex(["2025-12-20T00:00:00Z"])
    with pytest.raises(ValueError, match="holdout"):
        fold_train_weights(idx_exact, "2025-12-21T00:00:00Z")


def test_empty_and_unit_weights_and_config() -> None:
    with pytest.raises(ValueError):
        fold_train_weights(pd.DatetimeIndex([]), "2025-01-01T00:00:00Z")
    idx = pd.date_range("2025-01-01T00:00:00Z", periods=5, freq="1h")
    u = unit_weights(idx)
    assert (u == 1.0).all()
    cfg = weights_config()
    assert cfg["half_life_days"] == 180.0
    assert cfg["floor"] == 0.25
    assert cfg["normalization"] == "mean_one_per_train_fold"
    assert cfg["scope"] == "train_only"
