"""Parser and validator for the frozen Wave 3 selection rule.

The machine-readable block in ``spec/wave3/selection_rule.md`` is the single
source of truth for the D0/D1 constants, split shape, purge gap, cost model and
trial inheritance.  This module fails loudly on a missing block, a schema
change, a wrong type or an internally inconsistent value: silently falling
back to defaults would let an unregistered rule change contaminate a round.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

REPO = Path(__file__).resolve().parents[3]
DEFAULT_RULE_PATH = REPO / "spec" / "wave3" / "selection_rule.md"

_JSON_BLOCK = re.compile(r"```json\s*\n(.*?)\n```", re.DOTALL)

#: Exact machine-block schema.  Adding/removing a key is a schema change and
#: must be accompanied by a code update.
EXPECTED_KEYS = frozenset(
    {
        "d0",
        "holdout_start_utc",
        "holdout_end_utc",
        "history_start_utc",
        "train_bars",
        "val_bars",
        "test_bars",
        "step_bars",
        "execution_lag_bars",
        "label_horizon_bars",
        "max_holding_bars",
        "embargo_bars",
        "gap_bars",
        "weight_half_life_days",
        "weight_floor",
        "weight_normalization",
        "weight_scope",
        "inherited_trials",
        "fee_bps_one_way",
        "slippage_bps_one_way",
        "cost_ladder",
        "min_oos_bars",
        "bootstrap_resamples",
        "bootstrap_seed",
    }
)

_FROZEN_VALUES = {
    "d0": "B",
    "holdout_start_utc": "2025-12-20T00:00:00Z",
    "holdout_end_utc": "2026-12-20T00:00:00Z",
    "weight_normalization": "mean_one_per_train_fold",
    "weight_scope": "train_only",
}


def _parse_utc(value: Any, name: str) -> datetime:
    if not isinstance(value, str) or not value.endswith("Z"):
        raise ValueError(f"{name} must be an ISO-8601 UTC string ending in Z")
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"{name} is not a valid UTC timestamp: {value!r}") from exc
    if dt.tzinfo is None:
        raise ValueError(f"{name} must be timezone-aware UTC")
    return dt.astimezone(timezone.utc)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _require_int(data: Mapping[str, Any], key: str, *, minimum: int = 0) -> int:
    value = data[key]
    if not _is_int(value):
        raise ValueError(f"{key} must be an integer, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{key} must be >= {minimum}, got {value}")
    return value


def _require_number(data: Mapping[str, Any], key: str, *, positive: bool = False) -> float:
    value = data[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{key} must be numeric, got {type(value).__name__}")
    value = float(value)
    if positive and value <= 0:
        raise ValueError(f"{key} must be > 0, got {value}")
    return value


@dataclass(frozen=True)
class SelectionRule:
    """Validated machine block.  Attribute order mirrors the spec JSON."""

    d0: str
    holdout_start_utc: datetime
    holdout_end_utc: datetime
    history_start_utc: datetime
    train_bars: int
    val_bars: int
    test_bars: int
    step_bars: int
    execution_lag_bars: int
    label_horizon_bars: int
    max_holding_bars: int
    embargo_bars: int
    gap_bars: int
    weight_half_life_days: float
    weight_floor: float
    weight_normalization: str
    weight_scope: str
    inherited_trials: int
    fee_bps_one_way: float
    slippage_bps_one_way: float
    cost_ladder: tuple[float, ...]
    min_oos_bars: int
    bootstrap_resamples: int
    bootstrap_seed: int
    raw: Mapping[str, Any]

    @property
    def hash(self) -> str:
        """SHA-256 of the canonical JSON block (sorted keys, compact)."""
        return canonical_rule_hash(self.raw)

    @property
    def information_span_bars(self) -> int:
        return self.execution_lag_bars + max(
            self.label_horizon_bars, self.max_holding_bars
        )

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable copy of the original block."""
        return json.loads(json.dumps(self.raw, sort_keys=True))


def canonical_rule_hash(block: Mapping[str, Any]) -> str:
    payload = json.dumps(dict(block), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def parse_rule_text(text: str) -> SelectionRule:
    """Extract and validate the single ```json block of the rule markdown."""
    blocks = _JSON_BLOCK.findall(text)
    if len(blocks) != 1:
        raise ValueError(
            f"selection rule must contain exactly one ```json block, found {len(blocks)}"
        )
    try:
        data = json.loads(blocks[0])
    except json.JSONDecodeError as exc:
        raise ValueError(f"selection rule JSON block is invalid: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("selection rule JSON block must be an object")

    keys = set(data)
    missing = sorted(EXPECTED_KEYS - keys)
    extra = sorted(keys - EXPECTED_KEYS)
    if missing or extra:
        raise ValueError(
            f"selection rule schema changed: missing={missing} extra={extra}"
        )

    for key, expected in _FROZEN_VALUES.items():
        if data[key] != expected:
            raise ValueError(
                f"{key} changed: expected {expected!r}, got {data[key]!r}"
            )

    d0 = data["d0"]
    if not isinstance(d0, str):
        raise ValueError("d0 must be a string")

    holdout_start = _parse_utc(data["holdout_start_utc"], "holdout_start_utc")
    holdout_end = _parse_utc(data["holdout_end_utc"], "holdout_end_utc")
    history_start = _parse_utc(data["history_start_utc"], "history_start_utc")
    if not history_start < holdout_start < holdout_end:
        raise ValueError(
            "window ordering must satisfy history_start < holdout_start < holdout_end"
        )

    ints = {
        key: _require_int(data, key, minimum=1 if key not in {"embargo_bars"} else 0)
        for key in (
            "train_bars",
            "val_bars",
            "test_bars",
            "step_bars",
            "execution_lag_bars",
            "label_horizon_bars",
            "max_holding_bars",
            "embargo_bars",
            "gap_bars",
            "inherited_trials",
            "min_oos_bars",
            "bootstrap_resamples",
        )
    }
    if ints["execution_lag_bars"] < 0:
        raise ValueError("execution_lag_bars must be >= 0")

    half_life = _require_number(data, "weight_half_life_days", positive=True)
    floor = _require_number(data, "weight_floor", positive=True)
    if floor > 1.0:
        raise ValueError("weight_floor must be in (0, 1]")
    fee = _require_number(data, "fee_bps_one_way", positive=True)
    slippage = _require_number(data, "slippage_bps_one_way")
    if slippage < 0:
        raise ValueError("slippage_bps_one_way must be >= 0")

    ladder = data["cost_ladder"]
    if not isinstance(ladder, list) or not ladder:
        raise ValueError("cost_ladder must be a non-empty list")
    ladder_f: list[float] = []
    for value in ladder:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("cost_ladder entries must be numeric")
        if float(value) <= 0:
            raise ValueError("cost_ladder entries must be > 0")
        ladder_f.append(float(value))
    if 1.0 not in ladder_f:
        raise ValueError("cost_ladder must include the 1.0 baseline")

    seed = data["bootstrap_seed"]
    if not _is_int(seed):
        raise ValueError("bootstrap_seed must be an integer")
    if ints["bootstrap_resamples"] < 5000:
        raise ValueError("bootstrap_resamples must be >= 5000 (frozen)")

    computed_gap = (
        ints["execution_lag_bars"]
        + max(
            ints["label_horizon_bars"],
            ints["max_holding_bars"],
        )
        + ints["embargo_bars"]
    )
    if computed_gap != ints["gap_bars"]:
        raise ValueError(
            f"gap_bars={ints['gap_bars']} inconsistent with "
            f"execution_lag + max(horizon, holding) + embargo = {computed_gap}"
        )
    if ints["gap_bars"] != 49:
        raise ValueError(f"frozen gap_bars must be 49, got {ints['gap_bars']}")

    return SelectionRule(
        d0=d0,
        holdout_start_utc=holdout_start,
        holdout_end_utc=holdout_end,
        history_start_utc=history_start,
        train_bars=ints["train_bars"],
        val_bars=ints["val_bars"],
        test_bars=ints["test_bars"],
        step_bars=ints["step_bars"],
        execution_lag_bars=ints["execution_lag_bars"],
        label_horizon_bars=ints["label_horizon_bars"],
        max_holding_bars=ints["max_holding_bars"],
        embargo_bars=ints["embargo_bars"],
        gap_bars=ints["gap_bars"],
        weight_half_life_days=half_life,
        weight_floor=floor,
        weight_normalization=data["weight_normalization"],
        weight_scope=data["weight_scope"],
        inherited_trials=ints["inherited_trials"],
        fee_bps_one_way=fee,
        slippage_bps_one_way=slippage,
        cost_ladder=tuple(ladder_f),
        min_oos_bars=ints["min_oos_bars"],
        bootstrap_resamples=ints["bootstrap_resamples"],
        bootstrap_seed=int(seed),
        raw=dict(data),
    )


def load_rule(path: str | Path | None = None) -> SelectionRule:
    """Read and validate the frozen selection rule from disk."""
    p = Path(path) if path is not None else DEFAULT_RULE_PATH
    if not p.exists():
        raise FileNotFoundError(f"selection rule not found: {p}")
    return parse_rule_text(p.read_text(encoding="utf-8"))


def rule_hash(path: str | Path | None = None) -> str:
    """SHA-256 of the canonical machine block of the frozen rule."""
    return load_rule(path).hash


__all__ = [
    "DEFAULT_RULE_PATH",
    "EXPECTED_KEYS",
    "SelectionRule",
    "canonical_rule_hash",
    "load_rule",
    "parse_rule_text",
    "rule_hash",
]
