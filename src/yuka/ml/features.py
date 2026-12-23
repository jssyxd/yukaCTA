"""Wave 3 feature matrix wrapper around the frozen ``yuka.features`` formulas.

Only the canonical ``src/yuka/features.py`` implements F0..F59.  This module
freezes the Wave 3 configuration (``seasonal=False``, no symbol-ID feature,
declared F57 mode), whitelists the model feature columns, provides the 4h to
1h timestamp-based visibility helper, and reports per-fold coverage without
ever zero-filling missing values.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from yuka.features import compute_features

from .dataset import load_history_bars, load_verified_governed_bars

#: Declared F57 analogue chosen for Wave 3 (crypto perpetuals have no delivery;
#: month-end countdown mirrors the original low-frequency phase marker).
F57_MODE = "month_end"

#: Frozen feature configuration passed to ``yuka.features.compute_features``.
FROZEN_CFG: dict[str, Any] = {
    "pid_mode": "marginalize",
    "pid_value": 0,
    "ready_min_bars": 80,
    "seasonal": False,
    "f57_mode": F57_MODE,
    "f57_value": 0.0,
}

#: Whitelisted model features: F0..F55 and F57.  F56 (symbol/product ID) is
#: banned; F58/F59 (seasonal) are disabled and excluded.
FEATURE_COLUMNS: tuple[str, ...] = tuple(f"f{i}" for i in range(56)) + ("f57",)

FORBIDDEN_FEATURE_COLUMNS: tuple[str, ...] = (
    "f56",
    "f58",
    "f59",
    "pid",
    "fyear",
    "fmon",
    "tday",
    "symbol",
)

#: Auxiliary columns that are never model features but travel with the matrix.
AUX_COLUMNS: tuple[str, ...] = (
    "close",
    "oi",
    "funding",
    "funding_count",
    "symbol",
)

DEFAULT_MIN_COVERAGE = 0.80


def frozen_cfg_hash() -> str:
    payload = json.dumps(FROZEN_CFG, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def resolve_cfg(cfg: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Merge overrides but refuse to unfreeze Wave 3 policy keys."""
    out = dict(FROZEN_CFG)
    if cfg:
        combined = {**out, **dict(cfg)}
        if combined.get("seasonal") is not False:
            raise ValueError("Wave 3 freezes seasonal=False")
        if combined.get("pid_mode") != "marginalize":
            raise ValueError("Wave 3 requires pid_mode='marginalize' (no symbol ID)")
        if combined.get("f57_mode") != F57_MODE:
            raise ValueError(
                f"Wave 3 freezes f57_mode={F57_MODE!r}, got {combined.get('f57_mode')!r}"
            )
        out = combined
    return out


def build_feature_matrix(
    bars: pd.DataFrame,
    cfg: Mapping[str, Any] | None = None,
) -> pd.DataFrame:
    """Return only the whitelisted feature columns for closed 1h bars.

    The returned index is identical to ``bars.index`` (UTC bar close).  No
    column is filled, cast or shifted here.
    """
    if "close" not in bars.columns:
        raise ValueError("bars must contain 'close'")
    computed = compute_features(bars, resolve_cfg(cfg))
    out = computed.loc[:, list(FEATURE_COLUMNS)].copy()
    for col in out.columns:
        out[col] = out[col].astype("float64")
    if any(col in out.columns for col in FORBIDDEN_FEATURE_COLUMNS):
        raise ValueError("forbidden symbol-ID/seasonal feature leaked into matrix")
    return out


def ready_mask(bars: pd.DataFrame, cfg: Mapping[str, Any] | None = None) -> pd.Series:
    """Bool mask indicating bars past the warm-up/READY gate."""
    computed = compute_features(bars, resolve_cfg(cfg))
    return computed["ready"].astype(bool).rename("ready")


def feature_coverage(
    frame: pd.DataFrame,
    columns: Sequence[str] | None = None,
    *,
    min_coverage: float = DEFAULT_MIN_COVERAGE,
) -> dict[str, Any]:
    """Per-column non-NaN/finite coverage and the tested/untested split.

    A column with coverage below ``min_coverage`` is excluded/marked untested
    for this fold.  Missing values are never zero-filled.
    """
    if not (0.0 <= min_coverage <= 1.0):
        raise ValueError("min_coverage must be in [0, 1]")
    cols = list(columns) if columns is not None else list(frame.columns)
    missing = [c for c in cols if c not in frame.columns]
    if missing:
        raise ValueError(f"columns not found in frame: {missing}")
    n = len(frame)
    cov: dict[str, float] = {}
    for col in cols:
        vals = pd.to_numeric(frame[col], errors="coerce").to_numpy(dtype="float64")
        if n == 0:
            cov[col] = 0.0
        else:
            cov[col] = float(np.isfinite(vals).sum() / n)
    tested = [c for c in cols if cov[c] >= min_coverage]
    untested = [c for c in cols if cov[c] < min_coverage]
    return {
        "n_rows": int(n),
        "min_coverage": float(min_coverage),
        "coverage": cov,
        "tested_columns": tested,
        "untested_columns": untested,
        "zero_filled": False,
    }


def usable_columns(
    frame: pd.DataFrame,
    columns: Sequence[str] | None = None,
    *,
    min_coverage: float = DEFAULT_MIN_COVERAGE,
) -> list[str]:
    """Columns that pass the fold coverage gate (in deterministic order)."""
    report = feature_coverage(frame, columns, min_coverage=min_coverage)
    return list(report["tested_columns"])


def _time_slice(frame: pd.DataFrame, start, end) -> pd.DataFrame:
    lo = pd.Timestamp(start)
    hi = pd.Timestamp(end)
    if lo.tzinfo is None:
        lo = lo.tz_localize("UTC")
    if hi.tzinfo is None:
        hi = hi.tz_localize("UTC")
    lo, hi = lo.tz_convert("UTC"), hi.tz_convert("UTC")
    if isinstance(frame.index, pd.DatetimeIndex) and frame.index.tz is not None:
        idx = frame.index.tz_convert("UTC")
        return frame.loc[(idx >= lo) & (idx < hi)]
    if "close_time" in frame.columns:
        ts = pd.to_datetime(frame["close_time"], utc=True)
        return frame.loc[(ts >= lo) & (ts < hi)]
    raise ValueError("frame must be indexed by UTC time or have a close_time column")


def fold_feature_coverage(
    frame: pd.DataFrame,
    *,
    start,
    end,
    columns: Sequence[str] | None = None,
    min_coverage: float = DEFAULT_MIN_COVERAGE,
) -> dict[str, Any]:
    """Coverage gate for one half-open ``[start, end)`` fold window."""
    sliced = _time_slice(frame, start, end)
    report = feature_coverage(sliced, columns, min_coverage=min_coverage)
    report["start_utc"] = pd.Timestamp(start).tz_localize("UTC") if pd.Timestamp(start).tzinfo is None else pd.Timestamp(start).tz_convert("UTC")
    report["end_utc"] = pd.Timestamp(end).tz_localize("UTC") if pd.Timestamp(end).tzinfo is None else pd.Timestamp(end).tz_convert("UTC")
    return report


def funding_count_awareness(bars: pd.DataFrame) -> dict[str, Any]:
    """Report funding/OI availability, multi-settlement bars and zero-fill=False."""
    if "funding_count" not in bars.columns:
        raise ValueError("bars must include funding_count from the governed loader")
    count = pd.to_numeric(bars["funding_count"], errors="coerce")
    funding_present = pd.to_numeric(bars.get("funding"), errors="coerce").notna()
    oi_present = pd.to_numeric(bars.get("oi"), errors="coerce").notna()
    n = len(bars)
    return {
        "n_rows": int(n),
        "funding_coverage": float(funding_present.sum() / n) if n else 0.0,
        "funding_event_bars": int((count > 0).sum()),
        "funding_multi_settlement_bars": int((count > 1).sum()),
        "funding_count_zero_bars": int((count == 0).sum()),
        "oi_coverage": float(oi_present.sum() / n) if n else 0.0,
        "zero_filled": False,
    }


def aux_coverage_gate(
    bars: pd.DataFrame,
    *,
    min_coverage: float = DEFAULT_MIN_COVERAGE,
) -> dict[str, Any]:
    """Mark funding/OI auxiliary features untested when fold coverage < threshold."""
    info = funding_count_awareness(bars)
    f_ok = info["funding_coverage"] >= min_coverage
    oi_ok = info["oi_coverage"] >= min_coverage
    info["min_coverage"] = float(min_coverage)
    info["tested_aux"] = [
        name
        for name, ok in (("funding", f_ok), ("oi", oi_ok))
        if ok
    ]
    info["untested_aux"] = [
        name
        for name, ok in (("funding", f_ok), ("oi", oi_ok))
        if not ok
    ]
    return info


def align_4h_to_1h(
    bars_4h: pd.DataFrame,
    index_1h: pd.DatetimeIndex,
    *,
    columns: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Make 4h bars visible on the 1h close grid without look-ahead.

    ``bars_4h`` is indexed by 4h bar CLOSE time (as returned by the governed
    loader).  A value whose 4h bar closes at ``C`` is attached to 1h rows whose
    close timestamp is ``>= C`` and never to earlier rows; the first 4h close
    is matched exactly (next 1h open is the 1h bar closing at ``C``).
    """
    if not isinstance(bars_4h.index, pd.DatetimeIndex) or bars_4h.index.tz is None:
        raise ValueError("bars_4h must have a tz-aware DatetimeIndex")
    if not isinstance(index_1h, pd.DatetimeIndex) or index_1h.tz is None:
        raise ValueError("index_1h must be a tz-aware DatetimeIndex")
    idx_1h = index_1h.tz_convert("UTC")
    if not idx_1h.is_monotonic_increasing or idx_1h.has_duplicates or idx_1h.hasnans:
        raise ValueError("index_1h must be sorted, unique and non-NaT")
    src = bars_4h.copy()
    src.index = src.index.tz_convert("UTC")
    if not src.index.is_monotonic_increasing or src.index.has_duplicates:
        raise ValueError("bars_4h index must be sorted and unique")
    cols = list(columns) if columns is not None else list(src.columns)
    missing = [c for c in cols if c not in src.columns]
    if missing:
        raise ValueError(f"4h columns missing: {missing}")

    # Include the 4h close stamps in the union so matching is exact at C; ffill
    # only moves known values forward in time.
    out = pd.DataFrame(index=idx_1h)
    for col in cols:
        series = src[col].reindex(src.index.union(idx_1h)).ffill()
        out[col] = series.reindex(idx_1h)
    return out


def load_feature_bars(
    symbol: str,
    *,
    history_only: bool = True,
    lake_dir: str | None = None,
    aux_dir: str | None = None,
    manifest_path: str | None = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """Load verified governed bars for feature construction."""
    if history_only:
        return load_history_bars(
            symbol,
            lake_dir=lake_dir,
            aux_dir=aux_dir,
            manifest_path=manifest_path,
            **kwargs,
        )
    return load_verified_governed_bars(
        symbol,
        lake_dir=lake_dir,
        aux_dir=aux_dir,
        manifest_path=manifest_path,
        **kwargs,
    )


def build_governed_feature_frame(
    symbol: str,
    *,
    history_only: bool = True,
    cfg: Mapping[str, Any] | None = None,
    lake_dir: str | None = None,
    aux_dir: str | None = None,
    manifest_path: str | None = None,
    **kwargs: Any,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return ``(feature_matrix, bars)`` for a verified governed symbol frame."""
    bars = load_feature_bars(
        symbol,
        history_only=history_only,
        lake_dir=lake_dir,
        aux_dir=aux_dir,
        manifest_path=manifest_path,
        **kwargs,
    )
    return build_feature_matrix(bars, cfg), bars


__all__ = [
    "AUX_COLUMNS",
    "DEFAULT_MIN_COVERAGE",
    "FEATURE_COLUMNS",
    "F57_MODE",
    "FORBIDDEN_FEATURE_COLUMNS",
    "FROZEN_CFG",
    "align_4h_to_1h",
    "aux_coverage_gate",
    "build_feature_matrix",
    "build_governed_feature_frame",
    "feature_coverage",
    "fold_feature_coverage",
    "frozen_cfg_hash",
    "funding_count_awareness",
    "load_feature_bars",
    "ready_mask",
    "resolve_cfg",
    "usable_columns",
]
