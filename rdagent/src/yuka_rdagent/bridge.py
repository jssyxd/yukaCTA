"""The hook the RD-Agent patch calls.

RD-Agent's ``QlibFactorRunner.develop`` normally

1. executes the LLM-written factor code (already local — it runs
   ``python factor.py`` in the workspace),
2. hands the factor values to **qlib** inside a docker container, and
3. reads IC / backtest metrics out of an mlflow recorder.

Step 2 is the only part that needs qlib + a multi-GB image + torch.  The patch
``rdagent/patch/0001-*.patch`` replaces exactly that step with a call into
this module, which measures the factor with the *project's own* harness
(:mod:`yuka_rdagent.evaluator`).

The baseline experiment (no factor tasks) is measured with the **ported yukaCTA
model** (``src/yuka/signal_builder.py``) so that every round has a meaningful
incumbent to beat: the port itself.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import load_config
from .evaluator import evaluate_factor_series

_CFG_CACHE: dict[str, Any] | None = None


def _cfg() -> dict[str, Any]:
    global _CFG_CACHE
    if _CFG_CACHE is None:
        _CFG_CACHE = load_config()
    return _CFG_CACHE


def _run_dir() -> Path | None:
    cfg = _cfg()
    run_dir = cfg.get("run_dir")
    if not run_dir:
        return None
    path = Path(run_dir)
    (path / "_ctx").mkdir(parents=True, exist_ok=True)
    return path


def _next_ctx_path() -> Path | None:
    run_dir = _run_dir()
    if run_dir is None:
        return None
    ctx_dir = run_dir / "_ctx"
    existing = sorted(ctx_dir.glob("eval_*.json"))
    n = len(existing)
    return ctx_dir / f"eval_{n:04d}.json"


# --------------------------------------------------------------------------
# baseline: the ported yukaCTA model
# --------------------------------------------------------------------------
def evaluate_ported_baseline(cfg: dict[str, Any]) -> dict[str, Any]:
    """Measure the ported model itself — the round-0 incumbent."""
    from . import ensure_repo_on_path

    ensure_repo_on_path()
    from yuka.backtest import run_backtest
    from yuka.data import load_governed_bars
    from yuka.signal_builder import build_signal

    repo = Path(cfg["repo_root"])
    bars = load_governed_bars(
        cfg["symbol"],
        cfg.get("timeframe", "1h"),
        start=cfg.get("start"),
        end=cfg.get("end"),
        lake_dir=cfg.get("lake_dir"),
        aux_dir=cfg.get("aux_dir"),
    )
    sig = build_signal(bars, str(repo / "spec" / "yuka_model.json"), cfg.get("feature_cfg", {}))
    costs = cfg.get("costs", {})
    fee_bps = float(costs.get("fee_bps", 5.0))
    slip_bps = float(costs.get("slippage_bps", 2.0))
    split_cfg = cfg.get("split", {})
    from .evaluator import split_windows

    is_end, oos_start = split_windows(
        len(bars),
        float(split_cfg.get("ratio", 0.7)),
        int(split_cfg.get("purge_bars", 24)),
        int(split_cfg.get("embargo_bars", 24)),
    )
    is_res = run_backtest(bars.iloc[:is_end], sig.iloc[:is_end], fee_bps=fee_bps, slippage_bps=slip_bps)
    oos_res = run_backtest(bars.iloc[oos_start:], sig.iloc[oos_start:], fee_bps=fee_bps, slippage_bps=slip_bps)
    full_res = run_backtest(bars, sig, fee_bps=fee_bps, slippage_bps=slip_bps)

    m_net, m_gross = oos_res["metrics"], full_res["metrics_gross"]
    metrics = pd.Series(dtype="float64", name="0")
    metrics["IC"] = float("nan")
    metrics["1day.excess_return_with_cost.annualized_return"] = float(m_net["cagr"])
    metrics["1day.excess_return_with_cost.max_drawdown"] = float(m_net["max_drawdown"])
    metrics["1h.net.annualized_return"] = float(m_net["cagr"])
    metrics["1h.net.sharpe"] = float(m_net["sharpe"])
    metrics["1h.net.max_drawdown"] = float(m_net["max_drawdown"])
    metrics["1h.gross.sharpe"] = float(m_gross["sharpe"])
    metrics["1h.gross.annualized_return"] = float(m_gross["cagr"])
    metrics["1h.gross.max_drawdown"] = float(m_gross["max_drawdown"])
    metrics["1h.turnover_per_bar"] = float(full_res["metrics"]["avg_turnover"])
    metrics["IC_rank"] = float("nan")
    metrics["IC_ir"] = float("nan")

    record = {
        "label": "ported_yuka_baseline",
        "is_period": {
            "start": pd.Timestamp(bars.index[0]).isoformat().replace("+00:00", "Z"),
            "end": pd.Timestamp(bars.index[is_end - 1]).isoformat().replace("+00:00", "Z"),
        },
        "oos_period": {
            "start": pd.Timestamp(bars.index[oos_start]).isoformat().replace("+00:00", "Z"),
            "end": pd.Timestamp(bars.index[-1]).isoformat().replace("+00:00", "Z"),
        },
        "n_bars_is": int(is_end),
        "n_bars_oos": int(len(bars) - oos_start),
        "purge_horizon_bars": int(split_cfg.get("purge_bars", 24)),
        "embargo_horizon_bars": int(split_cfg.get("embargo_bars", 24)),
        "purge_applied": True,
        "symbols": [cfg["symbol"]],
        "performance": {
            "sharpe_is_annual": float(is_res["metrics"]["sharpe"]),
            "sharpe_oos_annual": float(m_net["sharpe"]),
            "gross_sharpe_annual": float(m_gross["sharpe"]),
            "net_sharpe_annual": float(m_net["sharpe"]),
            "oos_skew": float(oos_res["returns_net"].skew()),
            "oos_kurtosis_excess": float(oos_res["returns_net"].kurt()),
            "wins_oos": int((oos_res["returns_net"] > 0).sum()),
            "turnover_per_bar": float(full_res["metrics"]["avg_turnover"]),
        },
        "factor_stats": {},
    }
    return {"metrics": metrics, "record": record, "signal": None}


# --------------------------------------------------------------------------
# the experiment hook
# --------------------------------------------------------------------------
def evaluate_experiment(runner, exp) -> Any:
    """Replacement for ``QlibFactorRunner.develop`` (installed by the patch)."""
    from rdagent.scenarios.qlib.developer.utils import process_factor_data

    cfg = _cfg()

    # mirror rd-agent's own recursion: the baseline experiment is measured first
    if getattr(exp, "based_experiments", None):
        last = exp.based_experiments[-1]
        if getattr(last, "result", None) is None:
            exp.based_experiments[-1] = evaluate_experiment(runner, last)

    if not getattr(exp, "sub_tasks", None):
        # ---- baseline experiment: the ported model -------------------------
        out = evaluate_ported_baseline(cfg)
        exp.result = out["metrics"]
        exp.stdout = "baseline: ported yukaCTA model measured with the project harness"
        _write_ctx(exp, out, cfg, kind="baseline")
        return exp

    # ---- the LLM's factor(s) ---------------------------------------------
    from yuka.data import load_governed_bars

    bars = load_governed_bars(
        cfg["symbol"],
        cfg.get("timeframe", "1h"),
        start=cfg.get("start"),
        end=cfg.get("end"),
        lake_dir=cfg.get("lake_dir"),
        aux_dir=cfg.get("aux_dir"),
    )
    factor_frame = process_factor_data(exp)

    evaluations = []
    for col in factor_frame.columns:
        series = _factor_series(factor_frame[col], cfg["symbol"])
        ev = evaluate_factor_series(series, bars, cfg, label=str(col))
        evaluations.append(ev)

    # Selection inside one iteration is done on the **IS** window only, so the
    # OOS window stays untouched (the Credal reviewer rejects `selection_used_oos`).
    def is_sharpe(ev) -> float:
        v = ev["record"]["performance"]["sharpe_is_annual"]
        return v if np.isfinite(v) else -np.inf

    best = max(evaluations, key=is_sharpe)
    exp.result = best["metrics"]
    exp.stdout = "\n".join(
        [
            f"evaluated {len(evaluations)} factor(s) with the yuka harness",
            *[
                f"  {ev['record']['label']}: IC={ev['metrics']['IC']:.4f} "
                f"IS_sharpe={ev['record']['performance']['sharpe_is_annual']:.3f} "
                f"OOS_sharpe={ev['record']['performance']['sharpe_oos_annual']:.3f}"
                for ev in evaluations
            ],
        ]
    )
    _write_ctx(exp, {"evaluations": evaluations, "best": best}, cfg, kind="factor")
    return exp


def _factor_series(column: pd.Series, symbol: str) -> pd.Series:
    """Extract the time series of one factor for our instrument."""
    col = column
    if isinstance(col.index, pd.MultiIndex):
        if "instrument" in (col.index.names or []):
            try:
                col = col.xs(symbol, level="instrument")
            except KeyError:
                col = col.droplevel("instrument")
        else:
            col = col.droplevel(-1)
        if "datetime" in (col.index.names or []):
            col = col.reset_index().set_index("datetime").iloc[:, 0]
    return pd.to_numeric(col, errors="coerce").astype("float64")


def _write_ctx(exp, payload: dict[str, Any], cfg: dict[str, Any], kind: str) -> None:
    """Persist the evaluation so the loop driver can turn it into a record."""
    path = _next_ctx_path()
    if path is None:
        return
    codes = {}
    for ws in getattr(exp, "sub_workspace_list", []) or []:
        if ws is None:
            continue
        for name, code in (getattr(ws, "file_dict", {}) or {}).items():
            codes[name] = code
    hypothesis = getattr(exp, "hypothesis", None)
    payload = {
        "kind": kind,
        "created_at": pd.Timestamp.now("UTC").isoformat().replace("+00:00", "Z"),
        "hypothesis": {
            "hypothesis": getattr(hypothesis, "hypothesis", None),
            "reason": getattr(hypothesis, "reason", None),
            "concise_reason": getattr(hypothesis, "concise_reason", None),
        }
        if hypothesis is not None
        else None,
        "tasks": [
            {
                "factor_name": getattr(t, "factor_name", None),
                "factor_description": getattr(t, "factor_description", None),
                "factor_formulation": getattr(t, "factor_formulation", None),
                "variables": getattr(t, "variables", None),
            }
            for t in (getattr(exp, "sub_tasks", []) or [])
        ],
        "codes": codes,
        "metrics": {
            k: (None if not np.isfinite(v) else float(v))
            for k, v in (payload.get("best", payload)["metrics"].items())
        }
        if "best" in payload
        else {
            k: (None if not np.isfinite(v) else float(v))
            for k, v in payload["metrics"].items()
        },
        "record": (payload.get("best", payload))["record"],
        "evaluations": [
            {
                "label": ev["record"]["label"],
                "record": ev["record"],
                "metrics": {k: (None if not np.isfinite(v) else float(v)) for k, v in ev["metrics"].items()},
            }
            for ev in payload.get("evaluations", [])
        ],
    }
    path.write_text(json.dumps(payload, indent=1, default=str), encoding="utf-8")


def bridge_enabled() -> bool:
    return os.environ.get("YUKA_RDAGENT_EVAL", "").strip().lower() not in ("", "0", "false", "no")
