"""Pre-registered grids and fold checks for the Wave 6 priority matrix."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

HOLD_FROM = "2025-12-20T00:00:00Z"
HOLD_FROM_MS = 1766188800000


@dataclass(frozen=True, kw_only=True)
class Candidate:
    name: str
    params: dict[str, Any]
    is_default: bool = False


@dataclass(frozen=True, kw_only=True)
class Family:
    key: str
    slug: str
    timeframe: str
    grid: tuple[Candidate, ...]


MARKET_REGIME_GRID = (
    Candidate(name="default", params={"fast_len": 12, "slow_len": 34}, is_default=True),
    Candidate(name="fast", params={"fast_len": 8, "slow_len": 24}),
    Candidate(name="slow", params={"fast_len": 16, "slow_len": 48}),
    Candidate(name="x_loose", params={"x_eff": 55.0, "x_gap": 52.0}),
)

SMART_TREND_GRID = (
    Candidate(name="balanced", params={"sens_opt": "Balanced"}, is_default=True),
    Candidate(name="fast", params={"sens_opt": "Fast"}),
    Candidate(name="smooth", params={"sens_opt": "Smooth"}),
    Candidate(name="swing", params={"sens_opt": "Swing"}),
)

GRIDS: dict[str, tuple[Candidate, ...]] = {
    "market-regime-transition-map-strategy": MARKET_REGIME_GRID,
    "smart-trend-candles-strategy": SMART_TREND_GRID,
}

FAMILIES: tuple[Family, ...] = (
    Family(
        key="market_regime_1h",
        slug="market-regime-transition-map-strategy",
        timeframe="1h",
        grid=MARKET_REGIME_GRID,
    ),
    Family(
        key="smart_trend_4h",
        slug="smart-trend-candles-strategy",
        timeframe="4h",
        grid=SMART_TREND_GRID,
    ),
    Family(
        key="market_regime_4h",
        slug="market-regime-transition-map-strategy",
        timeframe="4h",
        grid=MARKET_REGIME_GRID,
    ),
    Family(
        key="smart_trend_1h",
        slug="smart-trend-candles-strategy",
        timeframe="1h",
        grid=SMART_TREND_GRID,
    ),
)


def family_by_key(key: str) -> Family:
    for family in FAMILIES:
        if family.key == key:
            return family
    raise KeyError(f"unknown family: {key}")


def select_candidate(
    scores: Mapping[str, float],
    candidates: Sequence[Candidate],
) -> Candidate:
    """Pick the best finite validation score; ties prefer the default grid row."""
    if not candidates:
        raise ValueError("empty candidate grid")
    default = next((c for c in candidates if c.is_default), candidates[0])

    def key(item: tuple[int, Candidate]) -> tuple[float, int, int]:
        idx, cand = item
        value = scores.get(cand.name)
        score = float(value) if value is not None and math.isfinite(float(value)) else -1e18
        # Lower tuple sorts first; round score to 12 dp so numeric ties keep default.
        return (-round(score, 12), 0 if cand.is_default else 1, idx)

    ordered = sorted(enumerate(candidates), key=key)
    best = ordered[0][1]
    best_score = scores.get(best.name)
    if best_score is None or not math.isfinite(float(best_score)):
        return default
    return best


def verify_folds_pre_holdout(
    folds: Iterable[Mapping[str, Any]],
    *,
    holdout: str = HOLD_FROM,
) -> list[dict[str, Any]]:
    """Assert every fold window ends strictly before the sealed holdout."""
    import pandas as pd

    holdout_ts = pd.Timestamp(holdout)
    if holdout_ts.tzinfo is None:
        holdout_ts = holdout_ts.tz_localize("UTC")
    out: list[dict[str, Any]] = []
    for fold in folds:
        row = dict(fold)
        for start_key, end_key in (
            ("train_start_ts", "train_end_ts"),
            ("val_start_ts", "val_end_ts"),
            ("test_start_ts", "test_end_ts"),
        ):
            start = pd.Timestamp(row[start_key])
            end = pd.Timestamp(row[end_key])
            if end <= start:
                raise ValueError(f"fold {row.get('fold')} {end_key} must be after {start_key}")
            if end >= holdout_ts:
                raise ValueError(
                    f"fold {row.get('fold')} {end_key}={row[end_key]} reaches holdout {holdout}"
                )
        if pd.Timestamp(row["test_start_ts"]) < pd.Timestamp(row["val_end_ts"]):
            raise ValueError(f"fold {row.get('fold')} test starts before validation ends")
        out.append(row)
    if not out:
        raise ValueError("fold list is empty")
    return out
