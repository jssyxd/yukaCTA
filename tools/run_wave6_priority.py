#!/usr/bin/env python3
"""Wave 6 priority-matrix improvement with validation-only parameter selection.

Focus families (in order):
  1. market-regime-transition-map-strategy on 1h
  2. smart-trend-candles-strategy on 4h
  3. market-regime-transition-map-strategy on 4h
  4. smart-trend-candles-strategy on 1h

For every fold the pre-registered candidate grid is evaluated on the fold's
**validation** window only; the best validation net Sharpe (ties prefer the
default row) is then replayed on the fold's **test** window through the
Nautilus adapter (`yuka.nautilus.runner.run_slice`) with the share-ledger
reconciliation required to pass.  Each test slice is reported under the
default ``sizing="full"`` and the risk overlay (``sizing="vol_target"``;
optionally ``vol_target_guard`` with the causal drawdown breaker).

Outputs:
    reports/wave6/priority/observation.md
    reports/wave6/priority/stage_table.csv
    reports/wave6/priority/pooled_summary.csv
    reports/wave6/priority/selection_table.csv
    reports/wave6/priority/run_meta.json
    reports/wave6/priority/rounds/records/w6-*.json
    reports/wave6/priority/rounds/verdicts.json / verdicts.md
    spec/trials/wave6_priority.jsonl   (append-only, round_id=wave6-priority)
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "tools"))

from yuka.backtest import compute_target_positions, run_backtest  # noqa: E402
from yuka.credal import review_record  # noqa: E402
from yuka.data import load_governed_bars  # noqa: E402
from yuka.metrics import compute_metrics, periods_per_year_for_timeframe  # noqa: E402
from yuka.nautilus.bars import wrangle_frame  # noqa: E402
from yuka.nautilus.costs import (  # noqa: E402
    COST_LADDER,
    CostModel,
    load_funding_events,
)
from yuka.nautilus.ledger import run_share_ledger  # noqa: E402
from yuka.nautilus.runner import run_slice  # noqa: E402
from yuka.nautilus.strategy import load_signal_frame  # noqa: E402
from yuka.risk import (  # noqa: E402
    apply_risk_mask,
    causal_drawdown_breaker,
)
from yuka.strategies import run_strategy  # noqa: E402
from yuka.wave6.priority import (  # noqa: E402
    FAMILIES,
    HOLD_FROM,
    Candidate,
    Family,
    family_by_key,
    select_candidate,
    verify_folds_pre_holdout,
)
from tools.trial_ledger import append_trial  # noqa: E402
from tools.wave5_lcb import monthly_cluster_bootstrap  # noqa: E402

LAKE_DIR = str(REPO / "data" / "wave5" / "governed")
AUX_DIR = str(REPO / "data" / "wave5" / "aux")
OUT_DIR = REPO / "reports" / "wave6" / "priority"
ROUNDS_DIR = OUT_DIR / "rounds"
LEDGER = REPO / "spec" / "trials" / "wave6_priority.jsonl"
ROUND_ID = "wave6-priority"
TRIALS_DIR = REPO / "spec" / "trials"

BAR_MINUTES = {"1h": 60, "4h": 240}
SYMBOLS = [
    "BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT",
    "DOGEUSDT", "ADAUSDT", "LINKUSDT", "AVAXUSDT",
]
SIZING_VARIANTS = ("full", "vol_target", "vol_target_guard")
TARGET_VOL = 0.10
MAX_LEVERAGE = 1.0
VOL_WINDOW = {"1h": 720, "4h": 180}
GUARD_MAX_DD = 0.20
GUARD_RECOVER_AT = 0.05
GUARD_COOLDOWN_BARS = 0
LCB_SEED = 20261224
LCB_ITERATIONS = 2000
MAX_RECON_ATTEMPTS = 2


def _json_safe(obj: Any) -> Any:
    if obj is None:
        return None
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        value = float(obj)
        return value if math.isfinite(value) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def _float(value: Any) -> float | None:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _utc(value: str) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def _count_trial_rows(path: Path) -> int:
    if not path.exists():
        return 0
    n = 0
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("record_type", "trial") == "trial":
                n += 1
    return n


def _prior_trials() -> int:
    total = 0
    for path in sorted(TRIALS_DIR.glob("*.jsonl")):
        if path.name == LEDGER.name:
            continue
        total += _count_trial_rows(path)
    return total


PRIOR_N_TRIALS = _prior_trials()


def _total_trials() -> int:
    return PRIOR_N_TRIALS + _count_trial_rows(LEDGER)


def _append_trial(args: argparse.Namespace, **kwargs: Any) -> None:
    if getattr(args, "no_ledger", False):
        return
    append_trial(LEDGER, round_id=ROUND_ID, **kwargs)


def _returns_stats(returns: list[float]) -> dict[str, Any]:
    r = pd.Series(pd.to_numeric(returns, errors="coerce")).dropna()
    if len(r) < 2:
        return {"skew": 0.0, "kurtosis": 0.0, "wins": 0}
    return {
        "skew": float(r.skew()) if len(r) > 2 else 0.0,
        "kurtosis": float(r.kurt()) if len(r) > 3 else 0.0,
        "wins": int((r > 0).sum()),
    }


def _regime_stats(bars: pd.DataFrame) -> list[dict[str, Any]]:
    close = pd.to_numeric(bars["close"], errors="coerce")
    ret = np.log(close).diff()
    trend = ret.rolling(20, min_periods=5).sum()
    rows = [
        {
            "name": "all",
            "vol_per_bar": float(ret.std(ddof=1)) if len(ret.dropna()) > 1 else 0.0,
            "mean_return_per_bar": float(ret.mean()) if len(ret) else 0.0,
            "n_bars": int(ret.notna().sum()),
        }
    ]
    for name, mask in (("trend_up", trend > 0), ("trend_down", trend < 0)):
        rr = ret[mask].dropna()
        if len(rr) == 0:
            continue
        rows.append(
            {
                "name": name,
                "vol_per_bar": float(rr.std(ddof=1)) if len(rr) > 1 else 0.0,
                "mean_return_per_bar": float(rr.mean()),
                "n_bars": int(len(rr)),
            }
        )
    return rows


class SignalCache:
    """Pre-holdout bars and causal strategy positions per (symbol, family, candidate)."""

    def __init__(self) -> None:
        self._bars: dict[tuple[str, str], pd.DataFrame] = {}
        self._pos: dict[tuple[str, str, str, str], pd.Series] = {}

    def bars(self, symbol: str, timeframe: str) -> pd.DataFrame:
        key = (symbol, timeframe)
        if key not in self._bars:
            bars = load_governed_bars(
                symbol, timeframe, lake_dir=LAKE_DIR, aux_dir=AUX_DIR
            )
            bars = bars.loc[bars.index < _utc(HOLD_FROM)].copy()
            if len(bars) == 0:
                raise ValueError(f"{symbol}: no pre-holdout {timeframe} bars")
            self._bars[key] = bars
        return self._bars[key]

    def positions(
        self, family: Family, symbol: str, candidate: Candidate
    ) -> pd.Series:
        key = (family.slug, symbol, family.timeframe, candidate.name)
        if key not in self._pos:
            bars = self.bars(symbol, family.timeframe)
            out = run_strategy(family.slug, bars, candidate.params)
            pos = pd.to_numeric(out["position"], errors="coerce").fillna(0.0)
            self._pos[key] = pos.clip(-1, 1)
        return self._pos[key]


def _signal_for_index(pos: pd.Series, index: pd.DatetimeIndex) -> pd.DataFrame:
    p = pos.reindex(index).fillna(0.0)
    side = np.sign(p.to_numpy(dtype="float64"))
    return pd.DataFrame(
        {"side": side.astype("float64"), "conf": np.ones(len(index), dtype="float64")},
        index=index,
    )


def _write_signal(signal: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    out = pd.DataFrame(
        {
            "close_time": signal.index.astype("datetime64[ns, UTC]").astype(str),
            "side": pd.to_numeric(signal["side"], errors="coerce").fillna(0.0).to_numpy(dtype=float),
            "conf": pd.to_numeric(
                signal["conf"] if "conf" in signal.columns else 1.0, errors="coerce"
            ).fillna(1.0).to_numpy(dtype=float),
        }
    )
    out.to_parquet(path, index=False)


def _frame_window(
    symbol: str, timeframe: str, start: str, end: str
) -> pd.DataFrame:
    if pd.Timestamp(end) > _utc(HOLD_FROM):
        raise ValueError(f"window end {end} after holdout {HOLD_FROM}")
    frame = wrangle_frame(
        symbol, timeframe, start=start, end=end,
        lake_dir=LAKE_DIR, aux_dir=AUX_DIR,
    )
    if len(frame) == 0:
        raise ValueError(f"{symbol}/{timeframe}: empty window [{start}, {end})")
    if pd.Timestamp(frame.index.max()) >= _utc(HOLD_FROM):
        raise ValueError(f"{symbol}/{timeframe}: window reaches holdout")
    return frame


def _validation_score(
    family: Family, symbol: str, fold: dict[str, Any], candidate: Candidate,
    cache: SignalCache, periods: int,
) -> tuple[float, dict[str, Any]]:
    frame = _frame_window(
        symbol, family.timeframe, fold["val_start_ts"], fold["val_end_ts"]
    )
    signal = _signal_for_index(cache.positions(family, symbol, candidate), frame.index)
    model = CostModel()
    res = run_backtest(
        frame,
        signal,
        fee_bps=model.fee_bps,
        slippage_bps=model.slippage_bps,
        funding_rate=frame["funding"].fillna(0.0),
        sizing="full",
        max_leverage=MAX_LEVERAGE,
        periods_per_year=periods,
    )
    metrics = res["metrics"]
    return float(metrics.get("sharpe", float("nan"))), metrics


def _ladder(
    frame: pd.DataFrame,
    signal_path: Path,
    symbol: str,
    *,
    timeframe: str,
    sizing: str,
    periods_per_year: int,
) -> dict[str, tuple[dict[str, Any], list[float]]]:
    signal = load_signal_frame(str(signal_path), frame.index)
    target = compute_target_positions(
        frame,
        signal,
        target_vol=TARGET_VOL,
        vol_window=VOL_WINDOW[timeframe],
        sizing=sizing,
        max_leverage=MAX_LEVERAGE,
        periods_per_year=periods_per_year,
    )
    funding_events = load_funding_events(symbol, aux_dir=AUX_DIR)
    out: dict[str, tuple[dict[str, Any], list[float]]] = {}
    for mult in COST_LADDER:
        model = CostModel().scaled(mult)
        ledger = run_share_ledger(
            frame, target,
            funding_events=funding_events,
            cost_model=model,
            starting_balance=100000.0,
            max_leverage=MAX_LEVERAGE,
            periods_per_year=periods_per_year,
        )
        rets = pd.Series(ledger["net_returns"], dtype=float).fillna(0.0).tolist()
        out[f"{mult:g}"] = (dict(ledger["metrics"]), rets)
    gross_model = CostModel(fee_bps=0.0, slippage_bps=0.0, label="gross_zero_fee_slip")
    ledger = run_share_ledger(
        frame, target,
        funding_events=funding_events,
        cost_model=gross_model,
        starting_balance=100000.0,
        max_leverage=MAX_LEVERAGE,
        periods_per_year=periods_per_year,
    )
    out["gross"] = (
        dict(ledger["metrics"]),
        pd.Series(ledger["net_returns"], dtype=float).fillna(0.0).tolist(),
    )
    return out


def _test_variant(
    *,
    family: Family,
    symbol: str,
    fold: dict[str, Any],
    candidate: Candidate,
    variant: str,
    cache: SignalCache,
    out_dir: Path,
    periods: int,
) -> dict[str, Any]:
    if variant not in SIZING_VARIANTS:
        raise ValueError(f"unknown sizing variant: {variant}")
    frame = _frame_window(
        symbol, family.timeframe, fold["test_start_ts"], fold["test_end_ts"]
    )
    base_signal = _signal_for_index(
        cache.positions(family, symbol, candidate), frame.index
    )
    sizing_arg = "full" if variant == "full" else "vol_target"
    if variant == "vol_target_guard":
        model = CostModel()
        shadow = run_backtest(
            frame,
            base_signal,
            fee_bps=model.fee_bps,
            slippage_bps=model.slippage_bps,
            funding_rate=frame["funding"].fillna(0.0),
            sizing="full",
            max_leverage=MAX_LEVERAGE,
            periods_per_year=periods,
        )
        mask = causal_drawdown_breaker(
            shadow["returns_net"],
            max_drawdown=GUARD_MAX_DD,
            recover_at=GUARD_RECOVER_AT,
            cooldown_bars=GUARD_COOLDOWN_BARS,
        )
        signal = apply_risk_mask(base_signal, mask)
        guard_off_fraction = float(1.0 - mask.mean()) if len(mask) else 0.0
    else:
        signal = base_signal
        guard_off_fraction = 0.0

    idx = int(fold["fold"])
    slice_id = (
        f"{family.key}__{family.slug}__{symbol}__{family.timeframe}"
        f"__{variant}__fold_{idx:02d}"
    )
    sdir = out_dir / "slices" / family.key / slice_id
    sig_path = sdir / "signal.parquet"
    _write_signal(signal, sig_path)

    attempts = 0
    res: dict[str, Any] | None = None
    while attempts < MAX_RECON_ATTEMPTS:
        attempts += 1
        res = run_slice(
            symbol, family.timeframe,
            start=fold["test_start_ts"], end=fold["test_end_ts"],
            fold_name=f"fold_{idx:02d}",
            lake_dir=LAKE_DIR, aux_dir=AUX_DIR,
            path="ml_direct", signal_file=str(sig_path),
            sizing=sizing_arg,
            target_vol=TARGET_VOL,
            vol_window=VOL_WINDOW[family.timeframe],
            max_leverage=MAX_LEVERAGE,
            cost_model=CostModel(),
            include_cost_ladder=False,
            include_nautilus=True,
            include_returns=True,
            max_bars=None,
        )
        recon = res.get("reconciliation") or {}
        if recon.get("passed"):
            break
    assert res is not None
    recon = res.get("reconciliation") or {}
    if not recon.get("passed"):
        raise RuntimeError(
            f"reconciliation failed after {attempts} attempt(s): {_json_safe(recon)}"
        )
    naut = res.get("nautilus") or {}
    nm = naut.get("metrics") or {}
    oos_rets = [float(x) for x in (naut.get("returns_net") or [])]
    if len(oos_rets) != len(frame):
        raise RuntimeError(f"returns length {len(oos_rets)} != bars {len(frame)}")
    test_sig = load_signal_frame(str(sig_path), frame.index)
    change = (
        float(np.abs(np.diff(test_sig["side"].to_numpy(dtype=float))).mean())
        if len(test_sig) > 1 else 0.0
    )
    lad = _ladder(
        frame, sig_path, symbol,
        timeframe=family.timeframe, sizing=sizing_arg, periods_per_year=periods,
    )
    row: dict[str, Any] = {
        "slice": slice_id,
        "round_id": f"w6-{family.timeframe}-{family.slug[:24]}-{symbol.lower()}-{variant}-fold-{idx:02d}",
        "family": family.key,
        "strategy": family.slug,
        "symbol": symbol,
        "timeframe": family.timeframe,
        "sizing": variant,
        "fold": f"fold_{idx:02d}",
        "fold_index": idx,
        "train_start": fold["train_start_ts"],
        "train_end": fold["train_end_ts"],
        "val_start": fold["val_start_ts"],
        "val_end": fold["val_end_ts"],
        "test_start": fold["test_start_ts"],
        "test_end": fold["test_end_ts"],
        "selected_candidate": candidate.name,
        "selected_params": json.dumps(candidate.params, sort_keys=True),
        "n_bars": res.get("n_bars"),
        "n_bars_test": len(frame),
        "net_sharpe": nm.get("sharpe"),
        "nautilus_net_sharpe": nm.get("sharpe"),
        "reference_net_sharpe": (res.get("reference") or {}).get("sharpe"),
        "total_return": nm.get("total_return"),
        "max_drawdown": nm.get("max_drawdown"),
        "profit_factor": nm.get("profit_factor"),
        "n_trades": nm.get("n_trades"),
        "turnover": nm.get("avg_turnover"),
        "funding_cost_usdt": nm.get("funding_cost_usdt"),
        "fee_cost_usdt": nm.get("fee_cost_usdt"),
        "slippage_cost_usdt": nm.get("slippage_cost_usdt"),
        "signal_change_rate": change,
        "guard_off_fraction": guard_off_fraction,
        "reconciled": bool(recon.get("passed")),
        "recon_attempts": attempts,
        "status": "ok",
    }
    for mult in COST_LADDER:
        row[f"cost_{mult:g}"] = float(lad[f"{mult:g}"][0].get("sharpe", 0.0))
    row["cost_gross"] = float(lad["gross"][0].get("sharpe", 0.0))
    return {
        "row": row,
        "returns": oos_rets,
        "timestamps": [str(x) for x in frame.index],
        "ladders": {f"{m:g}": lad[f"{m:g}"][1] for m in COST_LADDER},
        "gross": lad["gross"][1],
        "frame": frame,
        "turnover": float(nm.get("avg_turnover") or 0.0),
        "change_rate": change,
    }


def _record(
    *,
    round_id: str,
    family: Family,
    symbol: str,
    variant: str,
    folds: list[dict[str, Any]],
    returns: list[float],
    fold_returns: list[list[float]],
    sharpe_is: float,
    gross_sharpe: float,
    ladder: dict[str, float],
    turnover_per_bar: float,
    change_rate: float,
    is_frame: pd.DataFrame,
    oos_frame: pd.DataFrame,
    n_bars_is: int,
    n_trials: int,
    n_folds_ok: int,
    n_folds_total: int,
    selected_candidates: list[str],
) -> dict[str, Any]:
    stats = _returns_stats(returns)
    periods = periods_per_year_for_timeframe(family.timeframe)
    sharpe_oos = float(compute_metrics(pd.Series(returns, dtype=float), periods_per_year=periods).get("sharpe", 0.0))
    sizing_arg = "full" if variant == "full" else "vol_target"
    return {
        "schema_version": "yuka.credal.round-record/1",
        "round_id": round_id,
        "source": "harness",
        "created_at": pd.Timestamp.now("UTC").isoformat().replace("+00:00", "Z"),
        "notes": (
            f"Wave 6 priority {family.timeframe} rolling {family.slug} on {symbol}; "
            f"sizing={variant} (harness sizing={sizing_arg}); validation-only "
            f"parameter selection from {len(family.grid)} pre-registered candidates; "
            f"{n_folds_ok}/{n_folds_total} folds reconciled; Nautilus adapter + "
            "share ledger; monthly-cluster bootstrap LCB; no holdout rows."
        ),
        "risk_overlay": {
            "sizing": variant,
            "harness_sizing": sizing_arg,
            "target_vol": TARGET_VOL if sizing_arg == "vol_target" else None,
            "vol_window": VOL_WINDOW[family.timeframe] if sizing_arg == "vol_target" else None,
            "max_leverage": MAX_LEVERAGE,
            "drawdown_breaker": (
                {
                    "max_drawdown": GUARD_MAX_DD,
                    "recover_at": GUARD_RECOVER_AT,
                    "cooldown_bars": GUARD_COOLDOWN_BARS,
                }
                if variant == "vol_target_guard" else None
            ),
        },
        "strategy": {
            "name": f"{family.slug}__{symbol}__{family.timeframe}__{variant}",
            "bar_interval_minutes": BAR_MINUTES[family.timeframe],
            "signal_lag_bars": 0,
            "execution_price": "next_open",
            "signal_change_rate_per_bar": float(change_rate),
            "selected_candidates": selected_candidates,
        },
        "data": {
            "is_period": {"start": folds[0]["train_start_ts"], "end": folds[0]["train_end_ts"]},
            "oos_period": {"start": folds[0]["test_start_ts"], "end": folds[-1]["test_end_ts"]},
            "n_bars_is": int(n_bars_is),
            "n_bars_oos": int(len(returns)),
            "purge_horizon_bars": 49,
            "embargo_horizon_bars": 49,
            "purge_applied": True,
            "symbols": [symbol],
            "oos_returns": [float(x) for x in returns],
            "regime_stats": _regime_stats(is_frame),
        },
        "performance": {
            "sharpe_is_annual": float(sharpe_is),
            "sharpe_oos_annual": sharpe_oos,
            "net_sharpe_annual": sharpe_oos,
            "gross_sharpe_annual": float(gross_sharpe),
            "oos_skew": stats["skew"],
            "oos_kurtosis_excess": stats["kurtosis"],
            "wins_oos": stats["wins"],
            "turnover_per_bar": float(turnover_per_bar),
            "cost_sensitivity": [
                {"cost_multiple": m, "net_sharpe": float(ladder.get(f"{m:g}", 0.0))}
                for m in COST_LADDER
            ],
            "subwindows": [
                {
                    "label": f"fold_{i:02d}",
                    "net_return": float(np.prod(1.0 + np.asarray(r, dtype=float)) - 1.0) if r else 0.0,
                }
                for i, r in enumerate(fold_returns)
            ],
            "is_regime_stats": _regime_stats(is_frame),
            "oos_regime_stats": _regime_stats(oos_frame),
        },
        "hypothesis_search": {
            "n_trials": int(n_trials),
            "n_factor_expressions_tried": len(family.grid),
            "n_rounds_on_same_data": 5,
            "same_bars_reused_across_rounds": True,
            "selection_used_oos": False,
            "selection_window": "validation_only",
            "preregistered": True,
            "n_folds_ok": int(n_folds_ok),
            "n_folds_total": int(n_folds_total),
        },
    }


def _review(record: dict[str, Any], rec_path: Path, lcb: dict[str, Any]) -> dict[str, Any] | None:
    try:
        verdict = review_record(record)
    except Exception as exc:
        print(f"ERR credal {rec_path.name}: {exc}", file=sys.stderr)
        return None
    verdict["provenance"]["record_path"] = str(rec_path)
    verdict["provenance"]["slice_type"] = "pooled"
    verdict["lcb"] = _json_safe(lcb)
    return verdict


def _clean_row(row: dict[str, Any]) -> dict[str, Any]:
    out = _json_safe(row)
    for key, value in list(out.items()):
        if isinstance(value, (dict, list)):
            out[key] = json.dumps(value, ensure_ascii=False, sort_keys=True)
    return out


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({k for r in rows for k in r})
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(_clean_row(row))


def _baseline_map() -> dict[tuple[str, str, str], dict[str, Any]]:
    out: dict[tuple[str, str, str], dict[str, Any]] = {}
    for wave in ("wave5", "wave5b"):
        for tf in ("1h", "4h"):
            path = REPO / "reports" / wave / "matrix" / tf / "pooled_summary.csv"
            if not path.exists():
                continue
            with open(path, newline="", encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    rid = row.get("round_id", "")
                    for slug in (
                        "market-regime-transition-map-strategy",
                        "smart-trend-candles-strategy",
                    ):
                        for sym in SYMBOLS:
                            expected = f"w5-{tf}-{slug[:24]}-{sym.lower()}-pooled"
                            if rid == expected:
                                out[(slug, tf, sym)] = {
                                    "wave": wave,
                                    "round_id": rid,
                                    "point_sharpe": _float(row.get("point_sharpe")),
                                    "lcb_sharpe": _float(row.get("lcb_sharpe")),
                                    "verdict": row.get("verdict"),
                                }
    return out


def _write_observation(
    *,
    args: argparse.Namespace,
    folds_by_tf: dict[str, list[dict[str, Any]]],
    selection_rows: list[dict[str, Any]],
    stage_rows: list[dict[str, Any]],
    pooled_rows: list[dict[str, Any]],
    verdicts: list[dict[str, Any]],
    baseline: dict[tuple[str, str, str], dict[str, Any]],
) -> None:
    lines: list[str] = [
        "# Wave 6 Observation — Priority Matrix with Validation-Only Selection",
        "",
        "Research iteration only. Nothing is promoted. The sealed holdout "
        f"`{HOLD_FROM}` is never read; every fold window is asserted to end "
        "before it and the bars are cut at the holdout boundary.",
        "",
        "## Scope and pre-registered grids",
        "",
        "| family | strategy | timeframe | candidates |",
        "|---|---|---|---:|",
    ]
    for family in FAMILIES:
        lines.append(
            f"| {family.key} | `{family.slug}` | {family.timeframe} | {len(family.grid)} |"
        )
    lines.extend(["", "Candidates (validated before test):", ""])
    for family in FAMILIES:
        parts = []
        for cand in family.grid:
            tag = " (default)" if cand.is_default else ""
            parts.append(f"`{cand.name}{tag}`={json.dumps(cand.params, sort_keys=True)}")
        lines.append(f"- **{family.key}**: " + ", ".join(parts))
    lines.extend([
        "",
        "Selection rule: for each fold, candidates are scored by net Sharpe on that "
        "fold's validation window (`sizing=full`, Bybit baseline cost + funding); "
        "the winner (ties prefer the default row) is then replayed on the test "
        "window. Candidate evaluation and test slicing are separate and causal.",
        "",
        "## Folds and holdout boundary",
        "",
        "| timeframe | folds | first test start | last test end | holdout start | all end before holdout |",
        "|---|---:|---|---|---|---|",
    ])
    for tf, folds in folds_by_tf.items():
        last_end = max(fold["test_end_ts"] for fold in folds)
        lines.append(
            f"| {tf} | {len(folds)} | {min(f['test_start_ts'] for f in folds)} | "
            f"{last_end} | {HOLD_FROM} | "
            f"{pd.Timestamp(last_end) < pd.Timestamp(HOLD_FROM)} |"
        )
    # selected candidate distribution
    sel_ok = [r for r in selection_rows if r.get("status") == "ok"]
    lines.extend([
        "",
        "## Validation selection summary",
        "",
        "| family | symbol | folds | selected candidates |",
        "|---|---|---:|---|",
    ])
    for family in FAMILIES:
        for sym in args.symbols:
            rs = [r for r in sel_ok if r["family"] == family.key and r["symbol"] == sym and r.get("selected")]
            if not rs:
                continue
            counts: dict[str, int] = {}
            for r in rs:
                name = str(r.get("candidate"))
                counts[name] = counts.get(name, 0) + 1
            desc = ", ".join(f"{k}:{v}" for k, v in sorted(counts.items()))
            lines.append(f"| {family.key} | {sym} | {len(rs)} | {desc} |")

    # run counts
    lines.extend([
        "",
        "## Nautilus slices and reconciliation",
        "",
        "| family | sizing | slices | ok | reconciled | errors | pooled records |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for family in FAMILIES:
        for variant in args.sizing_variants:
            rs = [
                r for r in stage_rows
                if r.get("family") == family.key and r.get("sizing") == variant
            ]
            if not rs:
                continue
            ok = sum(1 for r in rs if r.get("status") == "ok")
            recon = sum(1 for r in rs if r.get("reconciled") is True)
            err = sum(1 for r in rs if r.get("status") != "ok")
            pooled = sum(
                1 for r in pooled_rows
                if r.get("family") == family.key and r.get("sizing") == variant
                and r.get("status") in ("ok", "partial")
            )
            lines.append(
                f"| {family.key} | {variant} | {len(rs)} | {ok} | {recon} | {err} | {pooled} |"
            )
    err_rows = [r for r in stage_rows if r.get("status") != "ok"]
    if err_rows:
        lines.extend(["", "### Non-ok / unreconciled rows (not dropped)", ""])
        for r in err_rows:
            lines.append(
                f"- `{r.get('slice')}` status={r.get('status')} "
                f"reconciled={r.get('reconciled')} error={r.get('error')}"
            )
    else:
        lines.extend(["", "No slice failed and every slice reconciled against the share ledger."])

    lines.extend([
        "",
        "## Risk overlay and cost ladder",
        "",
        f"- `full`: default `sizing=\"full\"` (no risk scaling).",
        f"- `vol_target`: `sizing=\"vol_target\"`, target_vol={TARGET_VOL}, "
        f"vol_window={{'1h': {VOL_WINDOW['1h']}, '4h': {VOL_WINDOW['4h']}}}, "
        f"max_leverage={MAX_LEVERAGE}.",
        f"- `vol_target_guard`: `vol_target` plus the causal drawdown breaker "
        f"(max_drawdown={GUARD_MAX_DD}, recover_at={GUARD_RECOVER_AT}, "
        f"cooldown_bars={GUARD_COOLDOWN_BARS}) applied to the signal using a "
        "shadow equity path.",
        "- Cost ladder: event-driven share ledger at 0.5x/1x/1.5x/2x/3x Bybit "
        "baseline fee+slippage plus a gross zero-cost reference.",
        "",
        "## Pooled OOS results (9 assets)",
        "",
        "| family | sizing | asset | point Sharpe | LCB Sharpe | clusters | S_worst | DSR | adj p | verdict | n_trades | max DD | PF |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|",
    ])
    for family in FAMILIES:
        for variant in args.sizing_variants:
            for sym in sorted(args.symbols):
                row = next(
                    (
                        r for r in pooled_rows
                        if r.get("family") == family.key
                        and r.get("sizing") == variant
                        and r.get("symbol") == sym
                    ),
                    None,
                )
                if row is None:
                    continue
                lines.append(
                    f"| {family.key} | {variant} | {sym} | {row.get('point_sharpe')} | "
                    f"{row.get('lcb_sharpe')} | {row.get('lcb_n_clusters')} | "
                    f"{row.get('credal_s_worst')} | {row.get('dsr')} | "
                    f"{row.get('adjusted_p')} | {row.get('verdict')} | "
                    f"{row.get('n_trades')} | {row.get('max_drawdown')} | "
                    f"{row.get('profit_factor')} |"
                )

    # family summary + baseline comparison
    lines.extend([
        "",
        "## 9-asset summary versus Wave 5/5b baseline (default params, 4+5 assets)",
        "",
        "Wave 5 baseline values are read from `reports/wave5` (BTC/ETH/BNB/SOL) and "
        "`reports/wave5b` (XRP/DOGE/ADA/LINK/AVAX) pooled summaries.",
        "",
        "| family | variant | mean point Sharpe | positive/9 | mean LCB | LCB>0 | mean max DD | mean PF |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for family in FAMILIES:
        base_rows = [baseline.get((family.slug, family.timeframe, s)) for s in args.symbols]
        base_ps = [r["point_sharpe"] for r in base_rows if r and r.get("point_sharpe") is not None]
        base_lcb = [r["lcb_sharpe"] for r in base_rows if r and r.get("lcb_sharpe") is not None]
        if base_ps:
            lines.append(
                f"| {family.key} | wave5_baseline | {np.mean(base_ps):.4f} | "
                f"{sum(v > 0 for v in base_ps)}/{len(base_ps)} | "
                f"{np.mean(base_lcb) if base_lcb else float('nan'):.4f} | "
                f"{sum(v > 0 for v in base_lcb)}/{len(base_lcb)} | - | - |"
            )
        for variant in args.sizing_variants:
            rs = [
                r for r in pooled_rows
                if r.get("family") == family.key and r.get("sizing") == variant
                and r.get("status") in ("ok", "partial")
            ]
            if not rs:
                continue
            ps = [float(r["point_sharpe"]) for r in rs if r.get("point_sharpe") is not None]
            lcb = [float(r["lcb_sharpe"]) for r in rs if r.get("lcb_sharpe") is not None]
            dd = [float(r["max_drawdown"]) for r in rs if r.get("max_drawdown") is not None]
            pf = [float(r["profit_factor"]) for r in rs if r.get("profit_factor") is not None]
            lines.append(
                f"| {family.key} | {variant} | {np.mean(ps):.4f} | "
                f"{sum(v > 0 for v in ps)}/{len(ps)} | "
                f"{np.mean(lcb) if lcb else float('nan'):.4f} | "
                f"{sum(v > 0 for v in lcb)}/{len(lcb)} | "
                f"{np.mean(dd) if dd else float('nan'):.4f} | "
                f"{np.median(pf) if pf else float('nan'):.4f} |"
            )

    lines.extend([
        "",
        "## Cost ladder (mean pooled net Sharpe across assets)",
        "",
        "| family | variant | 0.5x | 1x | 1.5x | 2x | 3x | gross |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for family in FAMILIES:
        for variant in args.sizing_variants:
            rs = [
                r for r in pooled_rows
                if r.get("family") == family.key and r.get("sizing") == variant
                and r.get("status") in ("ok", "partial")
            ]
            if not rs:
                continue
            def mean_col(col: str) -> float:
                vals = [float(r[col]) for r in rs if r.get(col) is not None]
                return float(np.mean(vals)) if vals else float("nan")
            lines.append(
                f"| {family.key} | {variant} | {mean_col('cost_0.5'):.4f} | "
                f"{mean_col('cost_1'):.4f} | {mean_col('cost_1.5'):.4f} | "
                f"{mean_col('cost_2'):.4f} | {mean_col('cost_3'):.4f} | "
                f"{mean_col('cost_gross'):.4f} |"
            )

    lines.extend([
        "",
        "## Files and provenance",
        "",
        "- Runner: `tools/run_wave6_priority.py`",
        "- Risk helper: `src/yuka/risk.py`; tests: `src/yuka/test_wave6_priority.py`",
        "- Pre-registered grids/selection: `src/yuka/wave6/priority.py`",
        "- Per-fold rows: `reports/wave6/priority/stage_table.csv`",
        "- Pooled rows: `reports/wave6/priority/pooled_summary.csv`",
        "- Selection rows: `reports/wave6/priority/selection_table.csv`",
        "- Round records and verdicts: `reports/wave6/priority/rounds/`",
        f"- Append-only trial ledger: `spec/trials/wave6_priority.jsonl` "
        f"(prior trials={PRIOR_N_TRIALS}, total at finish={_total_trials()})",
        "",
        f"Pooled Credal verdicts: {len(verdicts)} "
        f"({sum(1 for v in verdicts if v.get('verdict') == 'reject')} reject).",
        "",
    ])
    (OUT_DIR / "observation.md").write_text("\n".join(lines), encoding="utf-8")


def _write_verdicts(verdicts: list[dict[str, Any]]) -> None:
    path = ROUNDS_DIR
    path.mkdir(parents=True, exist_ok=True)
    (path / "verdicts.json").write_text(
        json.dumps(_json_safe(verdicts), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    lines = [
        "# Wave 6 priority matrix — Credal verdicts",
        "",
        "Pooled OOS over the rolling folds; every record used validation-only "
        "parameter selection. S_worst is the worst-case credal lower Sharpe; "
        "LCB is the 5th percentile of the monthly-cluster bootstrap distribution.",
        "",
        "| round | point Sharpe | S_worst | S_best | LCB Sharpe | clusters | DSR | adj p | verdict |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for v in verdicts:
        lcb = v.get("lcb") or {}
        lines.append(
            f"| {v.get('provenance', {}).get('round_id', '')} | {v.get('point_sharpe')} | "
            f"{v.get('credal_sharpe_lower')} | {v.get('credal_sharpe_upper')} | "
            f"{lcb.get('lcb_sharpe')} | {lcb.get('n_clusters')} | "
            f"{v.get('deflated_sharpe_probability')} | "
            f"{v.get('adjusted_p_value')} | {v.get('verdict')} |"
        )
    (path / "verdicts.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    global OUT_DIR, ROUNDS_DIR
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--families", nargs="+", default=[f.key for f in FAMILIES])
    ap.add_argument("--symbols", nargs="+", default=SYMBOLS)
    ap.add_argument(
        "--sizing-variants", nargs="+", default=["full", "vol_target"],
        choices=list(SIZING_VARIANTS),
    )
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--folds-dir", default=str(REPO / "reports" / "wave5"))
    ap.add_argument("--no-ledger", action="store_true")
    ap.add_argument("--no-verdicts", action="store_true")
    args = ap.parse_args(argv)
    OUT_DIR = Path(args.out_dir)
    ROUNDS_DIR = OUT_DIR / "rounds"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ROUNDS_DIR.mkdir(parents=True, exist_ok=True)
    records_dir = ROUNDS_DIR / "records"
    records_dir.mkdir(parents=True, exist_ok=True)

    families = [family_by_key(key) for key in args.families]
    folds_by_tf: dict[str, list[dict[str, Any]]] = {}
    for family in families:
        if family.timeframe not in folds_by_tf:
            payload = json.loads(
                (Path(args.folds_dir) / f"folds_{family.timeframe}.json").read_text()
            )
            folds_by_tf[family.timeframe] = verify_folds_pre_holdout(payload["folds"])

    cache = SignalCache()
    selection_rows: list[dict[str, Any]] = []
    stage_rows: list[dict[str, Any]] = []
    pooled_rows: list[dict[str, Any]] = []
    verdicts: list[dict[str, Any]] = []
    baseline = _baseline_map()

    for family in families:
        folds = folds_by_tf[family.timeframe]
        periods = periods_per_year_for_timeframe(family.timeframe)
        for symbol in args.symbols:
            accum: dict[str, dict[str, Any]] = {
                variant: {
                    "returns": [],
                    "timestamps": [],
                    "fold_returns": [],
                    "ladders": {f"{m:g}": [] for m in COST_LADDER},
                    "gross": [],
                    "turnovers": [],
                    "change_rates": [],
                    "oos_frames": [],
                    "fold_rows": [],
                    "val_sharpes": [],
                    "selected_candidates": [],
                    "errors": [],
                    "n_folds_ok": 0,
                    "n_folds_total": len(folds),
                }
                for variant in args.sizing_variants
            }
            is_frame: pd.DataFrame | None = None
            for fold in folds:
                idx = int(fold["fold"])
                # ---- validation-only selection ---------------------------
                scores: dict[str, float] = {}
                for candidate in family.grid:
                    sel_row: dict[str, Any] = {
                        "family": family.key,
                        "strategy": family.slug,
                        "symbol": symbol,
                        "timeframe": family.timeframe,
                        "fold": f"fold_{idx:02d}",
                        "fold_index": idx,
                        "candidate": candidate.name,
                        "params": json.dumps(candidate.params, sort_keys=True),
                        "is_default": candidate.is_default,
                        "selected": False,
                        "status": "ok",
                    }
                    try:
                        val_sharpe, m = _validation_score(
                            family, symbol, fold, candidate, cache, periods
                        )
                        scores[candidate.name] = val_sharpe
                        sel_row.update({
                            "val_sharpe": val_sharpe,
                            "val_total_return": m.get("total_return"),
                            "val_max_drawdown": m.get("max_drawdown"),
                            "val_profit_factor": m.get("profit_factor"),
                            "val_n_trades": m.get("n_trades"),
                        })
                    except Exception as exc:
                        print(
                            f"ERR validation {family.key}/{symbol}/fold_{idx:02d}/"
                            f"{candidate.name}: {exc}",
                            file=sys.stderr,
                        )
                        scores[candidate.name] = float("nan")
                        sel_row.update({"status": "error", "error": str(exc)[:400]})
                    selection_rows.append(sel_row)
                    _append_trial(
                        args,
                        symbol=symbol,
                        strategy=family.slug,
                        params={
                            "family": family.key,
                            "timeframe": family.timeframe,
                            "sizing": "validation_full",
                            "fold": f"fold_{idx:02d}",
                            "candidate": candidate.name,
                            "strategy_params": candidate.params,
                            "selection_window": "validation",
                        },
                        train_net_sharpe=sel_row.get("val_sharpe"),
                        turnover_per_bar=None,
                        status=sel_row["status"],
                        error=sel_row.get("error"),
                        role=f"wave6_{family.key}_validation_candidate",
                        extra={"n_trials_total": _total_trials()},
                    )
                chosen = select_candidate(scores, family.grid)
                for sel_row in selection_rows[-len(family.grid):]:
                    if sel_row["family"] == family.key and sel_row["symbol"] == symbol and sel_row["fold_index"] == idx:
                        if sel_row["candidate"] == chosen.name and sel_row["status"] == "ok":
                            sel_row["selected"] = True
                if is_frame is None:
                    try:
                        is_frame = _frame_window(
                            symbol, family.timeframe,
                            fold["train_start_ts"], fold["train_end_ts"],
                        )
                    except Exception:
                        is_frame = pd.DataFrame(
                            {"close": [1.0, 1.0]},
                            index=pd.DatetimeIndex([
                                _utc(fold["train_start_ts"]), _utc(fold["train_end_ts"])
                            ]),
                        )

                # ---- test slices for each sizing variant -----------------
                for variant in args.sizing_variants:
                    acc = accum[variant]
                    try:
                        out = _test_variant(
                            family=family,
                            symbol=symbol,
                            fold=fold,
                            candidate=chosen,
                            variant=variant,
                            cache=cache,
                            out_dir=OUT_DIR,
                            periods=periods,
                        )
                        row = out["row"]
                        row["val_sharpe"] = (
                            scores.get(chosen.name)
                            if scores.get(chosen.name) is not None
                            and math.isfinite(float(scores.get(chosen.name)))
                            else None
                        )
                        stage_rows.append(row)
                        acc["fold_rows"].append(row)
                        acc["returns"].extend(out["returns"])
                        acc["timestamps"].extend(out["timestamps"])
                        acc["fold_returns"].append(out["returns"])
                        for mult in COST_LADDER:
                            acc["ladders"][f"{mult:g}"].extend(out["ladders"][f"{mult:g}"])
                        acc["gross"].extend(out["gross"])
                        acc["turnovers"].append(out["turnover"])
                        acc["change_rates"].append(out["change_rate"])
                        acc["oos_frames"].append(out["frame"])
                        acc["val_sharpes"].append(float(scores.get(chosen.name, 0.0)))
                        acc["selected_candidates"].append(chosen.name)
                        acc["n_folds_ok"] += 1
                        _append_trial(
                            args,
                            symbol=symbol,
                            strategy=family.slug,
                            params={
                                "family": family.key,
                                "timeframe": family.timeframe,
                                "sizing": variant,
                                "fold": f"fold_{idx:02d}",
                                "candidate": chosen.name,
                                "strategy_params": chosen.params,
                                "n_folds": len(folds),
                                "test_start": fold["test_start_ts"],
                                "test_end": fold["test_end_ts"],
                            },
                            train_net_sharpe=row.get("net_sharpe"),
                            turnover_per_bar=row.get("turnover"),
                            status="ok",
                            role=f"wave6_{family.key}_{variant}_fold",
                            extra={"n_trials_total": _total_trials()},
                        )
                    except Exception as exc:
                        print(
                            f"ERR {family.key}/{symbol}/{variant}/fold_{idx:02d}: {exc}",
                            file=sys.stderr,
                        )
                        err_row = {
                            "slice": (
                                f"{family.key}__{family.slug}__{symbol}__"
                                f"{family.timeframe}__{variant}__fold_{idx:02d}"
                            ),
                            "round_id": (
                                f"w6-{family.timeframe}-{family.slug[:24]}-"
                                f"{symbol.lower()}-{variant}-fold-{idx:02d}"
                            ),
                            "family": family.key,
                            "strategy": family.slug,
                            "symbol": symbol,
                            "timeframe": family.timeframe,
                            "sizing": variant,
                            "fold": f"fold_{idx:02d}",
                            "fold_index": idx,
                            "selected_candidate": chosen.name,
                            "selected_params": json.dumps(chosen.params, sort_keys=True),
                            "status": "error",
                            "reconciled": False,
                            "error": str(exc)[:400],
                        }
                        stage_rows.append(err_row)
                        acc["errors"].append(err_row)
                        _append_trial(
                            args,
                            symbol=symbol,
                            strategy=family.slug,
                            params={
                                "family": family.key,
                                "timeframe": family.timeframe,
                                "sizing": variant,
                                "fold": f"fold_{idx:02d}",
                                "candidate": chosen.name,
                                "strategy_params": chosen.params,
                                "n_folds": len(folds),
                            },
                            status="error",
                            error=str(exc)[:400],
                            role=f"wave6_{family.key}_{variant}_fold",
                            extra={"n_trials_total": _total_trials()},
                        )
                        continue

            # ---- pooled rows + Credal records per variant ----------------
            for variant in args.sizing_variants:
                acc = accum[variant]
                if not acc["returns"]:
                    pooled_rows.append({
                        "round_id": f"w6-{family.timeframe}-{family.slug[:24]}-{symbol.lower()}-{variant}-pooled",
                        "family": family.key,
                        "strategy": family.slug,
                        "symbol": symbol,
                        "timeframe": family.timeframe,
                        "sizing": variant,
                        "status": "error",
                        "reconciled": False,
                        "error": "no ok folds",
                        "n_folds_ok": 0,
                        "n_folds_total": len(folds),
                        "n_errors": len(acc["errors"]),
                    })
                    continue
                round_id = (
                    f"w6-{family.timeframe}-{family.slug[:24]}-"
                    f"{symbol.lower()}-{variant}-pooled"
                )
                ladder_pool = {
                    f"{m:g}": float(
                        compute_metrics(
                            pd.Series(acc["ladders"][f"{m:g}"], dtype=float),
                            periods_per_year=periods,
                        ).get("sharpe", 0.0)
                    )
                    for m in COST_LADDER
                }
                gross_sharpe = float(
                    compute_metrics(
                        pd.Series(acc["gross"], dtype=float),
                        periods_per_year=periods,
                    ).get("sharpe", 0.0)
                )
                lcb = monthly_cluster_bootstrap(
                    acc["returns"], acc["timestamps"],
                    periods_per_year=periods,
                    n_iter=LCB_ITERATIONS, seed=LCB_SEED,
                )
                pooled_metrics = compute_metrics(
                    pd.Series(acc["returns"], dtype=float),
                    periods_per_year=periods,
                )
                record = _record(
                    round_id=round_id,
                    family=family,
                    symbol=symbol,
                    variant=variant,
                    folds=folds,
                    returns=acc["returns"],
                    fold_returns=acc["fold_returns"],
                    sharpe_is=float(np.mean(acc["val_sharpes"])) if acc["val_sharpes"] else 0.0,
                    gross_sharpe=gross_sharpe,
                    ladder=ladder_pool,
                    turnover_per_bar=float(np.mean(acc["turnovers"])) if acc["turnovers"] else 0.0,
                    change_rate=float(np.mean(acc["change_rates"])) if acc["change_rates"] else 0.0,
                    is_frame=is_frame if is_frame is not None else pd.DataFrame({"close": [1.0, 1.0]}, index=pd.date_range("2024-01-01", periods=2, freq="h", tz="UTC")),
                    oos_frame=pd.concat(acc["oos_frames"]) if acc["oos_frames"] else is_frame,
                    n_bars_is=len(is_frame) if is_frame is not None else 2,
                    n_trials=_total_trials(),
                    n_folds_ok=acc["n_folds_ok"],
                    n_folds_total=acc["n_folds_total"],
                    selected_candidates=acc["selected_candidates"],
                )
                rec_path = records_dir / f"{round_id}.json"
                rec_path.write_text(
                    json.dumps(_json_safe(record), indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )
                verdict = None if args.no_verdicts else _review(record, rec_path, lcb)
                if verdict is not None:
                    verdicts.append(verdict)
                n_errors = len(acc["errors"])
                row_out: dict[str, Any] = {
                    "round_id": round_id,
                    "family": family.key,
                    "strategy": family.slug,
                    "symbol": symbol,
                    "timeframe": family.timeframe,
                    "sizing": variant,
                    "status": "ok" if n_errors == 0 and acc["n_folds_ok"] == len(folds) else "partial",
                    "reconciled": bool(n_errors == 0 and acc["n_folds_ok"] == len(folds)),
                    "n_folds_ok": acc["n_folds_ok"],
                    "n_folds_total": len(folds),
                    "n_errors": n_errors,
                    "n_bars_oos": len(acc["returns"]),
                    "n_trades": int(sum(int(r.get("n_trades") or 0) for r in acc["fold_rows"])),
                    "max_drawdown": pooled_metrics.get("max_drawdown"),
                    "profit_factor": pooled_metrics.get("profit_factor"),
                    "total_return": pooled_metrics.get("total_return"),
                    "net_sharpe": pooled_metrics.get("sharpe"),
                    "point_sharpe": pooled_metrics.get("sharpe"),
                    "lcb_sharpe": lcb.get("lcb_sharpe"),
                    "lcb_mean_return_per_bar": lcb.get("lcb_mean_return_per_bar"),
                    "lcb_n_clusters": lcb.get("n_clusters"),
                    "lcb_underpowered": lcb.get("underpowered"),
                    "credal_s_worst": verdict.get("credal_sharpe_lower") if verdict else None,
                    "credal_s_best": verdict.get("credal_sharpe_upper") if verdict else None,
                    "dsr": verdict.get("deflated_sharpe_probability") if verdict else None,
                    "adjusted_p": verdict.get("adjusted_p_value") if verdict else None,
                    "verdict": verdict.get("verdict") if verdict else None,
                    "selected_candidates": json.dumps(acc["selected_candidates"]),
                    "pooled_round_record": str(rec_path),
                }
                for mult in COST_LADDER:
                    row_out[f"cost_{mult:g}"] = ladder_pool[f"{mult:g}"]
                row_out["cost_gross"] = gross_sharpe
                pooled_rows.append(row_out)
                for row in acc["fold_rows"]:
                    row["pooled_round_record"] = str(rec_path)
                    row["pooled_sharpe"] = row_out["point_sharpe"]
                    row["lcb_sharpe"] = lcb.get("lcb_sharpe")
                    row["lcb_scope"] = "pooled"
                    row["lcb_mean_return_per_bar"] = lcb.get("lcb_mean_return_per_bar")
                    row["lcb_n_clusters"] = lcb.get("n_clusters")
                    row["lcb_underpowered"] = lcb.get("underpowered")
                    if verdict is not None:
                        row["credal_verdict"] = verdict.get("verdict")
                        row["credal_s_worst"] = verdict.get("credal_sharpe_lower")
                        row["credal_s_best"] = verdict.get("credal_sharpe_upper")
                        row["credal_dsr"] = verdict.get("deflated_sharpe_probability")
                        row["credal_adjusted_p"] = verdict.get("adjusted_p_value")
                    for mult in COST_LADDER:
                        row[f"pooled_cost_{mult:g}"] = ladder_pool[f"{mult:g}"]
                _append_trial(
                    args,
                    symbol=symbol,
                    strategy=family.slug,
                    params={
                        "family": family.key,
                        "timeframe": family.timeframe,
                        "sizing": variant,
                        "scope": "pooled",
                        "n_folds": len(folds),
                        "n_folds_ok": acc["n_folds_ok"],
                        "candidate_grid": [
                            {"name": c.name, "params": c.params, "default": c.is_default}
                            for c in family.grid
                        ],
                        "selection_window": "validation_only",
                    },
                    train_net_sharpe=row_out.get("point_sharpe"),
                    turnover_per_bar=float(np.mean(acc["turnovers"])) if acc["turnovers"] else None,
                    status=row_out["status"],
                    role=f"wave6_{family.key}_{variant}_pooled",
                    extra={
                        "credal_verdict": row_out.get("verdict"),
                        "credal_s_worst": row_out.get("credal_s_worst"),
                        "lcb_sharpe": row_out.get("lcb_sharpe"),
                        "n_trials_total": _total_trials(),
                        "record": str(rec_path),
                    },
                )
                print(
                    f"OK pooled {round_id} sharpe={row_out['point_sharpe']} "
                    f"verdict={row_out['verdict']} lcb_sharpe={row_out['lcb_sharpe']} "
                    f"clusters={lcb.get('n_clusters')} folds={acc['n_folds_ok']}/{len(folds)}"
                )

    _write_csv(OUT_DIR / "stage_table.csv", stage_rows)
    _write_csv(OUT_DIR / "pooled_summary.csv", pooled_rows)
    _write_csv(OUT_DIR / "selection_table.csv", selection_rows)
    _write_verdicts(verdicts)
    (OUT_DIR / "run_meta.json").write_text(
        json.dumps(_json_safe({
            "round_id": ROUND_ID,
            "families": [f.key for f in families],
            "symbols": args.symbols,
            "sizing_variants": args.sizing_variants,
            "n_folds": {tf: len(folds) for tf, folds in folds_by_tf.items()},
            "n_trials_prior": PRIOR_N_TRIALS,
            "n_trials_total": _total_trials(),
            "holdout_start": HOLD_FROM,
            "holdout_excluded": True,
            "n_slices": len(stage_rows),
            "n_ok": sum(1 for r in stage_rows if r.get("status") == "ok"),
            "n_reconciled": sum(1 for r in stage_rows if r.get("reconciled") is True),
            "n_errors": sum(1 for r in stage_rows if r.get("status") == "error"),
            "n_pooled": len(pooled_rows),
            "risk_overlay": {
                "target_vol": TARGET_VOL,
                "max_leverage": MAX_LEVERAGE,
                "vol_window": VOL_WINDOW,
                "guard": {
                    "max_drawdown": GUARD_MAX_DD,
                    "recover_at": GUARD_RECOVER_AT,
                    "cooldown_bars": GUARD_COOLDOWN_BARS,
                },
            },
            "lcb": {
                "method": "monthly-cluster bootstrap",
                "iterations": LCB_ITERATIONS,
                "seed": LCB_SEED,
            },
            "folds_source": args.folds_dir,
        }), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    _write_observation(
        args=args,
        folds_by_tf=folds_by_tf,
        selection_rows=selection_rows,
        stage_rows=stage_rows,
        pooled_rows=pooled_rows,
        verdicts=verdicts,
        baseline=baseline,
    )
    print(
        f"wrote {len(stage_rows)} fold rows, {len(pooled_rows)} pooled rows, "
        f"{len(verdicts)} verdicts to {OUT_DIR}"
    )
    return 0 if any(r.get("status") == "ok" for r in stage_rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
