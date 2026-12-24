"""Build the per-iteration round record.

The record is a ``yuka.credal.round-record/1`` document — the contract the
project's Credal reviewer (``src/yuka/credal.py`` / ``tools/review_round.py``)
already consumes — plus the RD-Agent-specific extras the captain asked for:

* ``iteration``            — 1-based round number
* ``proposed_factors``     — what the LLM proposed (name/description/formulation)
* ``implemented_code``     — the factor code the coder actually ran
* ``feedback``             — the LLM's own feedback for the round
* ``improved_incumbent``   — did this round beat the incumbent?
* ``incumbent_metrics``    — the incumbent's metrics

Unknown extra keys are explicitly allowed by the contract, so the reviewer
ignores them and still validates the record.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

SCHEMA_VERSION = "yuka.credal.round-record/1"


def _iso(ts: Any) -> str:
    return pd.Timestamp(ts).isoformat().replace("+00:00", "Z")


def build_round_record(
    *,
    iteration: int,
    ctx: dict[str, Any],
    feedback: Any,
    cfg: dict[str, Any],
    incumbent: dict[str, Any] | None,
    trial_sharpes: list[float],
    n_factor_expressions: int,
    n_rounds_on_same_data: int,
) -> dict[str, Any]:
    """Assemble the round record for one RD-Agent iteration."""
    rec = ctx.get("record", {})
    perf = dict(rec.get("performance", {}))
    metrics = ctx.get("metrics", {})

    tasks = ctx.get("tasks", [])
    codes = ctx.get("codes", {})
    hypothesis = ctx.get("hypothesis") or {}

    net_sharpe = perf.get("sharpe_oos_annual")
    incumbent_metrics = (incumbent or {}).get("metrics", {}) or {}
    incumbent_sharpe = incumbent_metrics.get("1h.net.sharpe")
    min_improvement = float(cfg.get("metric", {}).get("min_improvement", 0.0))
    improved = False
    if net_sharpe is not None and (incumbent_sharpe is None or net_sharpe > incumbent_sharpe + min_improvement):
        improved = True

    record: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "round_id": f"rdagent-{cfg.get('symbol', 'x').lower()}-iter{iteration:03d}",
        "source": "rd-agent",
        "created_at": pd.Timestamp.now("UTC").isoformat().replace("+00:00", "Z"),
        "notes": (
            "RD-Agent qlib factor loop, measured with the yukaCTA harness "
            "(src/yuka/backtest.py): positions formed at bar t, filled at bar "
            "t+1's open, fee+slippage charged, IS/OOS split purged and embargoed. "
            "The LLM backend is an OpenAI-compatible endpoint; the factor was "
            "written by RD-Agent's CoSTEER coder and executed locally."
        ),
        "strategy": {
            "name": f"rdagent_factor_{cfg.get('symbol', 'x').lower()}_{iteration:03d}",
            "description": "; ".join(
                f"{t.get('factor_name')}: {t.get('factor_formulation')}" for t in tasks
            )
            or str(hypothesis.get("hypothesis", ""))[:500],
            "bar_interval_minutes": float(cfg.get("bar_interval_minutes", 60)),
            # the factor is observed at bar t's close and the harness fills at
            # bar t+1's open -> no extra lag, and no look-ahead
            "signal_lag_bars": 0,
            "execution_price": "next_open",
        },
        "data": {
            "is_period": rec.get("is_period", {}),
            "oos_period": rec.get("oos_period", {}),
            "n_bars_is": int(rec.get("n_bars_is", 0)),
            "n_bars_oos": int(rec.get("n_bars_oos", 0)),
            "purge_horizon_bars": int(rec.get("purge_horizon_bars", 0)),
            "embargo_horizon_bars": int(rec.get("embargo_horizon_bars", 0)),
            "purge_applied": bool(rec.get("purge_applied", True)),
            "symbols": rec.get("symbols", [cfg.get("symbol")]),
            "oos_returns": rec.get("oos_returns", []),
        },
        "performance": {
            "sharpe_is_annual": perf.get("sharpe_is_annual"),
            "sharpe_oos_annual": perf.get("sharpe_oos_annual"),
            "gross_sharpe_annual": perf.get("gross_sharpe_annual"),
            "net_sharpe_annual": perf.get("net_sharpe_annual"),
            "oos_skew": perf.get("oos_skew"),
            "oos_kurtosis_excess": perf.get("oos_kurtosis_excess"),
            "wins_oos": perf.get("wins_oos"),
            "turnover_per_bar": perf.get("turnover_per_bar"),
            "cost_sensitivity": perf.get("cost_sensitivity", []),
            "subwindows": perf.get("subwindows", []),
        },
        "hypothesis_search": {
            "n_trials": 363 + max(1, n_factor_expressions),
            "n_factor_expressions_tried": int(n_factor_expressions),
            "n_thresholds_tuned": 0,
            "n_rounds_on_same_data": int(n_rounds_on_same_data),
            "n_features_selected": 60,
            "same_bars_reused_across_rounds": True,
            # RD-Agent's feedback/incumbent loop reads OOS net metrics to choose
            # the next hypothesis, so the review must price that selection.
            "selection_used_oos": True,
            "preregistered": False,
            "trial_sharpes": [float(x) for x in trial_sharpes if x is not None],
            "search_space": (
                "RD-Agent factor hypotheses (CoSTEER-written pandas over the ported "
                "F0..F59 template + new expressions) x IS/OOS split x sign/quantile "
                "signal mapping"
            ),
        },
        # ---- RD-Agent extras (allowed by the contract) --------------------
        "iteration": int(iteration),
        "metrics": metrics,
        "proposed_factors": tasks,
        "hypothesis": hypothesis,
        "implemented_code": codes,
        "feedback": _feedback_dict(feedback),
        "improved_incumbent": bool(improved),
        "incumbent_metrics": incumbent_metrics,
        "incumbent_iteration": (incumbent or {}).get("iteration"),
    }
    return record


def _feedback_dict(feedback: Any) -> dict[str, Any]:
    if feedback is None:
        return {}
    if isinstance(feedback, dict):
        return feedback
    out = {}
    for attr in (
        "observations",
        "hypothesis_evaluation",
        "new_hypothesis",
        "reason",
        "decision",
        "acceptable",
        "code_change_summary",
    ):
        if hasattr(feedback, attr):
            value = getattr(feedback, attr)
            out[attr] = value if isinstance(value, (str, bool, int, float, list, dict, type(None))) else str(value)
    return out


class RunState:
    """Small JSON state file that survives reboots: incumbent + trial history."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.data: dict[str, Any] = {"incumbent": None, "trial_sharpes": [], "n_factor_expressions": 0, "consumed_ctx": []}
        if self.path.exists():
            try:
                self.data.update(json.loads(self.path.read_text(encoding="utf-8")))
            except json.JSONDecodeError:
                pass

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, indent=1, default=str), encoding="utf-8")
