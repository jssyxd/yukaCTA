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

The module also hardens RD-Agent's feedback path.  ``process_results`` in
``rdagent/scenarios.qlib.developer.feedback`` builds its comparison frame with
``pd.DataFrame(result)`` and then renames the column ``{"0": "Current Result"}``,
which only works when ``result`` is a Series (or single-column frame) whose
*name* is the **string** ``"0"``.  Every other shape -- ``None``, a nameless
Series (column label ``0``, an int), a dict, a frame with other column labels
-- makes the rename a no-op, and the formatter then raises
``KeyError: 'Current Result'`` (resp. ``'SOTA Result'``), killing the whole
loop.  The stock path produces the right shape by accident (mlflow metrics are
round-tripped through ``qlib_res.csv``, whose header is ``0``), so any round
whose result is missing reaches the feedback step and dies there instead of
being reported as a failed round.  :func:`install_feedback_patch` swaps in a
shape-agnostic replacement at runtime, so no edit to the RD-Agent checkout is
needed and the fix survives a fresh clone + ``rdagent/env/setup.sh``.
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

#: Sealed holdout: no row at or after this instant may ever be read.
DEFAULT_HOLDOUT_START = "2025-12-20T00:00:00Z"

_CFG_CACHE: dict[str, Any] | None = None


def _assert_pre_holdout(bars: pd.DataFrame, cfg: dict[str, Any]) -> None:
    """Refuse to evaluate bars that touch the sealed holdout."""
    if len(bars) == 0:
        raise ValueError("no bars to evaluate")
    holdout = pd.Timestamp(cfg.get("holdout_start", DEFAULT_HOLDOUT_START))
    if holdout.tzinfo is None:
        holdout = holdout.tz_localize("UTC")
    last = pd.Timestamp(bars.index[-1])
    if last.tzinfo is None:
        last = last.tz_localize("UTC")
    if last >= holdout:
        raise ValueError(
            f"holdout violation: last bar {last.isoformat()} >= sealed holdout start {holdout.isoformat()}"
        )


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
    _assert_pre_holdout(bars, cfg)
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
    # the prompt templates of rounds 2+ index the *without_cost* names
    metrics["1day.excess_return_without_cost.annualized_return"] = float(oos_res["metrics_gross"]["cagr"])
    metrics["1day.excess_return_without_cost.max_drawdown"] = float(oos_res["metrics_gross"]["max_drawdown"])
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
def evaluate_experiment(runner, exp, *, write_ctx: bool = True) -> Any:
    """Replacement for ``QlibFactorRunner.develop`` (installed by the patch)."""
    from rdagent.core.exception import FactorEmptyError
    from rdagent.scenarios.qlib.developer.utils import process_factor_data

    cfg = _cfg()

    # mirror rd-agent's own recursion: the baseline experiment is measured first
    if getattr(exp, "based_experiments", None):
        last = exp.based_experiments[-1]
        if getattr(last, "result", None) is None:
            # the recursive call is not this round's experiment: do not let it
            # consume an evaluation context slot
            exp.based_experiments[-1] = evaluate_experiment(runner, last, write_ctx=False)

    if not getattr(exp, "sub_tasks", None):
        # ---- baseline experiment: the ported model -------------------------
        out = evaluate_ported_baseline(cfg)
        exp.result = out["metrics"]
        exp.stdout = "baseline: ported yukaCTA model measured with the project harness"
        if write_ctx:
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
    _assert_pre_holdout(bars, cfg)
    factor_frame = process_factor_data(exp)
    if factor_frame is None or factor_frame.shape[1] == 0:
        # RD-Agent's loop treats FactorEmptyError as a *skippable* round
        # (it jumps to the feedback step with the error attached); a bare
        # ValueError here would kill the whole run instead.
        raise FactorEmptyError("no factor column came back from the coder's result.h5")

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
    if write_ctx:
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


# --------------------------------------------------------------------------
# feedback-path hardening
# --------------------------------------------------------------------------
def _as_metric_series(result: Any) -> pd.Series:
    """Coerce any experiment result into a metric-name -> float Series.

    Never raises: an unusable result becomes an empty Series, which the caller
    reports as "no result" instead of crashing on a column rename.
    """
    if result is None:
        return pd.Series(dtype="float64", name="0")
    if isinstance(result, pd.DataFrame):
        if result.shape[1] == 0:
            return pd.Series(dtype="float64", name="0")
        result = result.iloc[:, 0]
    if isinstance(result, dict):
        return pd.Series(result, dtype="float64", name="0")
    try:
        series = pd.Series(result)
    except (TypeError, ValueError):
        return pd.Series(dtype="float64", name="0")
    if isinstance(series, pd.DataFrame):  # a list of rows
        series = series.iloc[:, 0]
    series = pd.to_numeric(series, errors="coerce").astype("float64")
    if series.index.duplicated().any():
        series = series[~series.index.duplicated(keep="last")]
    series.name = "0"
    return series


def process_results_robust(current_result: Any, sota_result: Any) -> str:
    """Shape-agnostic drop-in for RD-Agent's ``process_results``.

    Same output contract (one ``"<metric> of Current Result is <v>, of SOTA
    Result is <v>"`` clause per important metric), but every result shape is
    accepted and a missing result is stated explicitly instead of raising
    ``KeyError: 'Current Result'``.
    """
    from rdagent.scenarios.qlib.developer.feedback import IMPORTANT_METRICS

    current = _as_metric_series(current_result)
    sota = _as_metric_series(sota_result)

    combined = pd.DataFrame({"Current Result": current, "SOTA Result": sota})
    filtered = combined.reindex(list(IMPORTANT_METRICS))

    clauses = []
    for metric, row in filtered.iterrows():
        cur = float(row["Current Result"]) if pd.notna(row["Current Result"]) else float("nan")
        sot = float(row["SOTA Result"]) if pd.notna(row["SOTA Result"]) else float("nan")
        clauses.append(f"{metric} of Current Result is {cur:.6f}, of SOTA Result is {sot:.6f}")

    notes = []
    if current.empty:
        notes.append("Current Result is unavailable: this round produced no metric result.")
    if sota.empty:
        notes.append("SOTA Result is unavailable: the baseline produced no metric result.")
    return "; ".join(notes + clauses)


def install_feedback_patch() -> bool:
    """Swap RD-Agent's ``process_results`` for :func:`process_results_robust`.

    ``QlibFactorExperiment2Feedback.generate_feedback`` resolves
    ``process_results`` as a module global, so rebinding the module attribute
    is enough -- no edit to the RD-Agent checkout is required, which keeps the
    fix alive across a fresh clone + ``rdagent/env/setup.sh``.
    """
    from rdagent.scenarios.qlib import developer as _developer_pkg  # noqa: F401
    from rdagent.scenarios.qlib.developer import feedback as _feedback

    if getattr(_feedback.process_results, "_yuka_patched", False):
        return False
    original = _feedback.process_results
    robust = process_results_robust
    robust._yuka_patched = True  # type: ignore[attr-defined]
    robust._yuka_original = original  # type: ignore[attr-defined]
    _feedback.process_results = robust
    return True


def check_feedback_path() -> dict[str, Any]:
    """Prove the feedback path completes for every result shape.

    Runs the *installed* ``process_results`` over the shapes that used to raise
    ``KeyError`` and asserts the unpatched original really does raise for at
    least one of them (so the check cannot pass vacuously).
    """
    from rdagent.scenarios.qlib.developer import feedback as _feedback

    installed = install_feedback_patch()
    original = getattr(_feedback.process_results, "_yuka_original", _feedback.process_results)

    def good(name: str = "0") -> pd.Series:
        s = pd.Series(dtype="float64", name=name)
        s["IC"] = 0.0123
        s["1day.excess_return_with_cost.annualized_return"] = -0.11
        s["1day.excess_return_with_cost.max_drawdown"] = -0.22
        return s

    cases = {
        "series_name_str0": (good(), good()),
        "series_name_none": (good(None), good()),
        "series_name_int0": (good(0), good()),
        "current_none": (None, good()),
        "sota_none": (good(), None),
        "both_none": (None, None),
        "dataframe": (good().to_frame(), good().to_frame()),
        "dict": (dict(good()), dict(good())),
        "missing_metrics": (pd.Series({"IC": 0.01}, name="0"), good()),
    }

    results: dict[str, Any] = {"installed_now": bool(installed), "cases": {}}
    unpatched_failures = 0
    for name, (cur, sota) in cases.items():
        try:
            original(cur, sota)
            original_ok = True
        except Exception as exc:  # noqa: BLE001 - the point is to record it
            original_ok = False
            unpatched_failures += 1
            results["cases"][name] = {"unpatched": f"{type(exc).__name__}: {exc}"}
        else:
            results["cases"][name] = {"unpatched": "ok"}
        try:
            text = _feedback.process_results(cur, sota)
        except Exception as exc:  # noqa: BLE001
            raise AssertionError(f"patched process_results failed for {name}: {type(exc).__name__}: {exc}") from exc
        for metric in _feedback.IMPORTANT_METRICS:
            if metric not in text:
                raise AssertionError(f"patched output for {name} is missing {metric!r}: {text}")
        results["cases"][name]["patched"] = text[:160]
        results["cases"][name]["unpatched_ok"] = original_ok

    if unpatched_failures == 0:
        raise AssertionError(
            "the unpatched process_results handled every case, so this check "
            "cannot demonstrate that the patch fixes anything"
        )
    results["unpatched_failures"] = unpatched_failures
    results["prompt_templates"] = _check_prompt_templates()
    results["ok"] = True
    return results


#: Metric names the round-2+ prompt templates index on ``experiment.result``.
PROMPT_METRIC_NAMES = (
    "IC",
    "1day.excess_return_without_cost.annualized_return",
    "1day.excess_return_without_cost.max_drawdown",
)


def _check_prompt_templates() -> dict[str, str]:
    """Render the hypothesis prompts against a result of our metric shape.

    ``scenarios.qlib.prompts:{hypothesis_and_feedback,last_hypothesis_and_feedback,
    sota_hypothesis_and_feedback}`` do ``experiment.result.loc[["IC",
    "1day.excess_return_without_cost.*"]]``; a result that lacks those names
    makes round 2 die with a jinja ``UndefinedError`` before the LLM is even
    called.
    """
    from types import SimpleNamespace

    from rdagent.utils.agent.tpl import T

    result = pd.Series(dtype="float64", name="0")
    for name in PROMPT_METRIC_NAMES:
        result[name] = 0.01
    experiment = SimpleNamespace(
        hypothesis="stub hypothesis",
        sub_tasks=[],
        result=result,
        stdout="stub stdout",
    )
    feedback = SimpleNamespace(
        observations="stub",
        hypothesis_evaluation="stub",
        decision=False,
        new_hypothesis="stub",
        reason="stub",
    )
    trace = SimpleNamespace(hist=[(experiment, feedback)])

    rendered = {
        "hypothesis_and_feedback": T("scenarios.qlib.prompts:hypothesis_and_feedback").r(trace=trace),
        "last_hypothesis_and_feedback": T("scenarios.qlib.prompts:last_hypothesis_and_feedback").r(
            experiment=experiment, feedback=feedback
        ),
        "sota_hypothesis_and_feedback": T("scenarios.qlib.prompts:sota_hypothesis_and_feedback").r(
            experiment=experiment, feedback=feedback
        ),
    }
    for name, text in rendered.items():
        if "Backtest Result" not in text:
            raise AssertionError(f"prompt {name} did not render the backtest result block")
    return {k: v[:120] for k, v in rendered.items()}
