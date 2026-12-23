"""Signal assembly for the yukaCTA crypto port.

The TDX head of ``yukaCTA.txt`` is::

    TSSUM := TS0 + TS1 + ... + TS942          (943 trees)
    TMSUM := TM0 + TM1 + ... + TM422          (423 trees)
    RSIDE := IFELSE(TSSUM >= 0, 1, -1)
    RCONF := EXP(MAX(-8, MIN(8, TMSUM)))
    RAW   := RSIDE * RCONF
    READY := ((BARTYPE=1 AND BARINTERVAL=60) OR (BARTYPE=2 AND BARINTERVAL=1))
             AND BARSCOUNT(C) >= 80 AND PID >= 0 AND FYEAR >= 2000
             AND FMON >= 1 AND FMON <= 12
    SCORE : IFELSE(READY, REF(RAW, 1), NULL)
    SIDE  : IFELSE(READY, REF(RSIDE, 1), NULL), NODRAW
    CONF  : IFELSE(READY, REF(RCONF, 1), NULL), NODRAW

i.e. the published numbers describe the **previous completed bar** (TDX
``REF(x,1)``) and are suppressed while ``READY`` is false.

Public API::

    build_signal(bars: pd.DataFrame, spec_path: str, cfg: dict | None = None)
        -> pandas.DataFrame
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .features import compute_features
from .trees import evaluate_trees, load_spec

__all__ = ["build_signal", "assemble_head"]

# TDX EXP(MAX(-8, MIN(8, TMSUM)))
_CONF_CLIP = 8.0


def assemble_head(
    tssum: np.ndarray,
    tmsum: np.ndarray,
    ready: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Assemble ``(side, conf, score)`` from the two ensemble sums.

    * ``side``  — ``+1`` when ``TSSUM >= 0`` else ``-1`` (``int8``);
      ``0`` when the published score is not available or is exactly zero.
    * ``conf``  — ``EXP(clip(TMSUM, -8, 8))``.
    * ``score`` — ``side * conf``.

    All three are **lagged by one bar** (TDX ``REF(x,1)``) and are NaN
    wherever ``ready`` is false (``side`` becomes 0 there, because it is an
    integer).
    """
    tssum = np.asarray(tssum, dtype=np.float64)
    tmsum = np.asarray(tmsum, dtype=np.float64)
    ready = np.asarray(ready, dtype=bool)

    rside = np.where(tssum >= 0.0, 1.0, -1.0)
    rconf = np.exp(np.clip(tmsum, -_CONF_CLIP, _CONF_CLIP))
    raw = rside * rconf

    # REF(x, 1)
    raw_lag = np.concatenate(([np.nan], raw[:-1])) if raw.size else raw
    conf_lag = np.concatenate(([np.nan], rconf[:-1])) if rconf.size else rconf
    side_lag = np.concatenate(([np.nan], rside[:-1])) if rside.size else rside

    score = np.where(ready, raw_lag, np.nan)
    conf = np.where(ready, conf_lag, np.nan)
    side = np.where(ready & np.isfinite(raw_lag) & (raw_lag != 0.0), side_lag, 0.0)

    return (
        side.astype(np.int8),
        np.asarray(conf, dtype=np.float64),
        np.asarray(score, dtype=np.float64),
    )


def build_signal(
    bars: pd.DataFrame,
    spec_path: str,
    cfg: dict | None = None,
) -> pd.DataFrame:
    """Compute features, evaluate the ensemble and assemble the signal.

    Parameters
    ----------
    bars:
        Closed 60-minute bars, UTC ``DatetimeIndex``; columns ``open, high,
        low, close, volume`` (required) and optionally ``oi``, ``funding``.
    spec_path:
        Path to the parsed model spec (``spec/yuka_model.json``).
    cfg:
        Optional configuration, see ``yuka.features.DEFAULT_CFG``:
        ``pid_mode`` (``"fixed"``/``"marginalize"``), ``pid_value``,
        ``ready_min_bars``, ``seasonal``, ``f57_mode``, ``f57_value``.

    Returns
    -------
    pandas.DataFrame
        Index = ``bars.index``; columns ``f0..f59``, ``tssum``, ``tmsum``,
        ``side`` (int8), ``conf``, ``score``, ``ready``.
    """
    cfg = dict(cfg or {})
    feats = compute_features(bars, cfg)
    spec = load_spec(spec_path)
    trees_out = evaluate_trees(spec, feats, cfg)

    side, conf, score = assemble_head(
        trees_out["tssum"].to_numpy(dtype=np.float64),
        trees_out["tmsum"].to_numpy(dtype=np.float64),
        feats["ready"].to_numpy(dtype=bool),
    )

    out = feats.copy()
    out["tssum"] = trees_out["tssum"].to_numpy(dtype=np.float64)
    out["tmsum"] = trees_out["tmsum"].to_numpy(dtype=np.float64)
    out["side"] = side
    out["conf"] = conf
    out["score"] = score
    out["ready"] = feats["ready"].to_numpy(dtype=bool)
    return out
