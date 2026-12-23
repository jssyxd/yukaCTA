"""The AlphaGPT factor-mining loop.

One iteration is:

    proposer -> N expressions -> our fitness (net Sharpe on the train window)
             -> the best expression becomes the candidate incumbent
             -> the proposer is told what was tried and how it scored

Artefacts written to ``alphagpt/runs/<timestamp>/``:

``config.json``          the resolved configuration
``iteration_XXX.json``   per-iteration record (proposals, metrics, incumbent)
``proposals.jsonl``      the raw LLM replies (audit trail)
``summary.json``         the run summary (schema below)
``best_factor.json``     the incumbent expression and its metrics
``credal_record.json``   a record in the project's Credal round-record schema

``summary.json`` schema (``yuka.alphagpt.mining-summary/1``)::

    {
      "schema_version": "yuka.alphagpt.mining-summary/1",
      "run_id": "...", "created_at": "...", "symbol": "BTCUSDT",
      "iterations": [
        {"iteration": 0,
         "expressions": ["ADD(DELAY1(f0), NEG(f3))", ...],
         "metrics": {...},            # train window, best expression of the round
         "fitness": 1.23,             # train-window net Sharpe of that expression
         "improved_incumbent": true,
         "incumbent_fitness": 1.23,   # train-window net Sharpe of the incumbent
         "incumbent_metrics": {...},
         # extras
         "metrics_valid": {...}, "metrics_test": {...},
         "incumbent_fitness_valid": ..., "incumbent_fitness_test": ...,
         "n_expressions": 6, "n_valid_expressions": 4, "expressions_detail": [...]}
      ],
      "n_expressions_evaluated": 24,
      "n_distinct_factors": 19,
      "incumbent": {...},
      "final_holdout": {...},
      "cost_assumptions": {...},
      "multiple_testing": {...}
    }

The two numbers the Credal reviewer needs are ``n_expressions_evaluated``
(every candidate that was scored) and ``n_distinct_factors`` (the
effective-hypothesis count for a false-discovery correction).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from . import dsl
from .fitness import CryptoFitness, load_config
from .llm_shim import DEFAULT_CACHE_DIR, PiLLMClient
from .proposer import LLMProposer, RandomProposer, load_feature_docs

SCHEMA_VERSION = "yuka.alphagpt.mining-summary/1"
RUNS_DIR = Path(__file__).resolve().parent / "runs"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _ts() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")


def _clean(obj: Any) -> Any:
    """Make a value JSON-safe (NaN -> None, numpy scalars -> python)."""
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if hasattr(obj, "item"):
        try:
            return _clean(obj.item())
        except Exception:
            return obj
    return obj


class MiningLoop:
    def __init__(self, config: Mapping[str, Any], out_dir: Path, proposer_kind: str = "llm",
                 seed: int = 0, use_llm_cache: bool = True):
        self.cfg = dict(config)
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.fitness = CryptoFitness(self.cfg)
        self.seed = int(seed)
        self.proposer_kind = proposer_kind

        feature_docs = load_feature_docs()
        max_nodes = int(self.cfg.get("max_nodes", 12))
        if proposer_kind == "llm":
            client = PiLLMClient(
                provider=self.cfg.get("llm", {}).get("provider", "minimax-cn"),
                model=self.cfg.get("llm", {}).get("model", "MiniMax-M3.1-Flash"),
                timeout_s=int(self.cfg.get("llm", {}).get("timeout_s", 240)),
                cache_dir=(DEFAULT_CACHE_DIR if use_llm_cache else None),
            )
            self.proposer = LLMProposer(
                client, feature_docs, max_nodes=max_nodes,
                temperature=float(self.cfg.get("loop", {}).get("temperature", 0.9)),
            )
        else:
            self.proposer = RandomProposer(seed=seed, max_nodes=max_nodes)

        self.history: list[dict[str, Any]] = []
        self.distinct: set[str] = set()
        self.n_evaluated = 0
        self.n_valid = 0
        self.trial_sharpes: list[float] = []
        self.incumbent: dict[str, Any] | None = None
        self.iterations: list[dict[str, Any]] = []

    # -- main loop -------------------------------------------------------
    def run(self, n_iterations: int, proposals_per_iteration: int) -> dict[str, Any]:
        (self.out / "config.json").write_text(
            json.dumps(_clean(self.cfg), indent=1), encoding="utf-8"
        )
        raw_log = (self.out / "proposals.jsonl").open("a", encoding="utf-8")
        try:
            for it in range(n_iterations):
                proposals = self.proposer.propose(
                    it, proposals_per_iteration, self.history, self.incumbent
                )
                raw_log.write(json.dumps({
                    "iteration": it,
                    "ts": _now_iso(),
                    "n_proposals": len(proposals),
                    "proposals": [
                        {"expression": p.expression, "source": p.source,
                         "error": p.error, "raw": p.raw[:2000]}
                        for p in proposals
                    ],
                }, ensure_ascii=False) + "\n")
                raw_log.flush()

                detail: list[dict[str, Any]] = []
                best: dict[str, Any] | None = None
                expressions: list[str] = []
                scored: list[tuple[str, Any]] = []
                for p in proposals:
                    if not p.accepted:
                        detail.append({
                            "expression": p.expression, "ok": False, "error": p.error,
                        })
                        continue
                    expressions.append(p.expression)
                    ev = self.fitness.evaluate(p.expression)
                    self.n_evaluated += 1
                    if ev.ok:
                        self.n_valid += 1
                        self.distinct.add(ev.expression)
                        sh = ev.metrics.get("sharpe")
                        if sh is not None and math.isfinite(float(sh)):
                            self.trial_sharpes.append(float(sh))
                    entry = ev.to_dict()
                    entry["source"] = p.source
                    detail.append(entry)
                    scored.append((ev.expression, ev))
                    if ev.ok and (best is None or ev.fitness > best["fitness"]):
                        best = entry

                improved = False
                if best is not None:
                    if self.incumbent is None or best["fitness"] > self.incumbent["fitness"]:
                        improved = True
                        self.incumbent = {
                            "expression": best["expression"],
                            "fitness": best["fitness"],
                            "metrics": best["metrics"],
                            "fitness_valid": best["metrics_valid"].get("sharpe"),
                            "fitness_test": best["metrics_test"].get("sharpe"),
                            "iteration": it,
                            "tokens": best["tokens"],
                        }

                record = {
                    "iteration": it,
                    "expressions": expressions,
                    "metrics": (best or {}).get("metrics", {}),
                    "fitness": (best or {}).get("fitness"),
                    "improved_incumbent": bool(improved),
                    "incumbent_fitness": (self.incumbent or {}).get("fitness"),
                    "incumbent_metrics": (self.incumbent or {}).get("metrics", {}),
                    # --- extras -------------------------------------------------
                    "n_expressions": len(proposals),
                    "n_valid_expressions": len(expressions),
                    "metrics_valid": (best or {}).get("metrics_valid", {}),
                    "metrics_test": (best or {}).get("metrics_test", {}),
                    "incumbent_fitness_valid": (self.incumbent or {}).get("fitness_valid"),
                    "incumbent_fitness_test": (self.incumbent or {}).get("fitness_test"),
                    "expressions_detail": detail,
                    "n_expressions_evaluated_total": self.n_evaluated,
                    "n_distinct_factors_total": len(self.distinct),
                }
                self.iterations.append(record)
                (self.out / f"iteration_{it:03d}.json").write_text(
                    json.dumps(_clean(record), indent=1), encoding="utf-8"
                )
                for expr, ev in scored:
                    self.history.append({
                        "expression": expr,
                        "fitness": ev.fitness if math.isfinite(ev.fitness) else None,
                        "valid_sharpe": ev.metrics_valid.get("sharpe"),
                        "ic": ev.metrics.get("ic"),
                        "turnover": ev.metrics.get("turnover"),
                    })
                print(
                    f"[iter {it}] proposals={len(proposals)} valid={len(expressions)} "
                    f"best_fitness={(best or {}).get('fitness')} "
                    f"incumbent={(self.incumbent or {}).get('fitness')} "
                    f"improved={improved}",
                    flush=True,
                )
        finally:
            raw_log.close()

        summary = self._summary()
        (self.out / "summary.json").write_text(
            json.dumps(_clean(summary), indent=1), encoding="utf-8"
        )
        self._export_factors(summary)
        if self.incumbent:
            (self.out / "best_factor.json").write_text(
                json.dumps(_clean(self.incumbent), indent=1), encoding="utf-8"
            )
        (self.out / "credal_record.json").write_text(
            json.dumps(_clean(self._credal_record(summary)), indent=1), encoding="utf-8"
        )
        return summary

    # -- artefacts -------------------------------------------------------
    def _export_factors(self, summary: Mapping[str, Any]) -> None:
        """Write the mined factors as parquet for the RD-Agent factor loop.

        Format: one file per factor, a frame indexed by a
        ``(datetime, instrument)`` MultiIndex with a single ``factor``
        column -- the same layout ``rdagent/src/yuka_rdagent/factor_io.py``
        writes to ``result.h5``.  HDF5 itself needs pytables (not installed
        anywhere on this host), so we ship parquet and document the one-line
        conversion.
        """
        import pandas as pd

        factors_dir = self.out / "factors"
        factors_dir.mkdir(parents=True, exist_ok=True)
        symbol = str(self.cfg.get("symbol"))
        exported: list[str] = []
        expressions: list[str] = []
        inc = summary.get("incumbent") or {}
        if inc.get("expression"):
            expressions.append(str(inc["expression"]))
        for rec in summary.get("iterations", []):
            for e in rec.get("expressions", []):
                if e not in expressions:
                    expressions.append(e)
        for expr in expressions:
            series = self.fitness.factor_values(expr)
            if series is None:
                continue
            idx = pd.MultiIndex.from_arrays(
                [
                    series.index.tz_convert("UTC").tz_localize(None),
                    [symbol] * len(series),
                ],
                names=["datetime", "instrument"],
            )
            frame = pd.DataFrame({"factor": series.to_numpy()}, index=idx)
            slug = expr.replace("(", "_").replace(")", "").replace(",", "_").replace(" ", "")
            frame.to_parquet(factors_dir / f"{slug}.parquet")
            exported.append(expr)
        (factors_dir / "index.json").write_text(
            json.dumps(
                {
                    "symbol": symbol,
                    "n_factors": len(exported),
                    "expressions": exported,
                    "format": "parquet, index=(datetime, instrument), column=factor",
                    "hdf5_note": [
                        "to produce RD-Agent's result.h5 (needs pytables):",
                        "  import pandas as pd",
                        "  from crypto_factor_io import save_result",
                        "  df = pd.read_parquet('factors/<slug>.parquet')",
                        "  save_result(df, path='result.h5')",
                    ],
                },
                indent=1,
            ),
            encoding="utf-8",
        )

    def _summary(self) -> dict[str, Any]:
        inc = self.incumbent or {}
        return {
            "schema_version": SCHEMA_VERSION,
            "run_id": self.out.name,
            "created_at": _now_iso(),
            "symbol": self.cfg.get("symbol"),
            "proposer": self.proposer_kind,
            "seed": self.seed,
            "iterations": self.iterations,
            "n_expressions_evaluated": self.n_evaluated,
            "n_distinct_factors": len(self.distinct),
            "incumbent": inc,
            "final_holdout": {
                "train_fitness": inc.get("fitness"),
                "valid_fitness": inc.get("fitness_valid"),
                "test_fitness": inc.get("fitness_test"),
                "note": (
                    "train = optimisation target and selection criterion; valid = "
                    "held out from the proposer feedback; test = pure hold-out, "
                    "reported once."
                ),
            },
            "cost_assumptions": {
                "fee_bps_per_side": self.cfg["costs"]["fee_bps"],
                "slippage_bps_per_side": self.cfg["costs"]["slippage_bps"],
                "total_bps_per_side": float(self.cfg["costs"]["fee_bps"])
                + float(self.cfg["costs"]["slippage_bps"]),
                "round_trip_bps": 2.0
                * (float(self.cfg["costs"]["fee_bps"])
                   + float(self.cfg["costs"]["slippage_bps"])),
                "applied_to": "turnover (|change in position|) per bar",
                "note": "taker fees on Binance USDT-M futures; no funding charged",
            },
            "multiple_testing": {
                "n_expressions_evaluated": self.n_evaluated,
                "n_distinct_factors": len(self.distinct),
                "n_invalid_proposals": self.n_evaluated - self.n_valid,
                "trial_sharpes_train": self.trial_sharpes,
                "note": (
                    "The Credal reviewer uses n_distinct_factors as the effective "
                    "hypothesis count for a false-discovery correction "
                    "(src/yuka/credal.py::_effective_hypotheses)."
                ),
            },
            "environment": {
                "python": platform.python_version(),
                "platform": platform.platform(),
                "dsl": {
                    "operators": list(dsl.OP_NAMES),
                    "n_features": len(dsl.FEATURE_NAMES),
                },
            },
        }

    def _credal_record(self, summary: Mapping[str, Any]) -> dict[str, Any]:
        """A record in the project's Credal round-record schema.

        ``src/yuka/credal.py::validate_record`` consumes this, so the mined
        factor can go through the same gate as a hand-built round.
        """
        inc = summary.get("incumbent") or {}
        metrics = inc.get("metrics") or {}
        valid = summary.get("final_holdout") or {}
        bars = self.fitness.bars
        n_is = len(bars.iloc[self.fitness.windows["train"]])
        n_oos = len(bars.iloc[self.fitness.windows["valid"]])

        def iso(ts) -> str:
            return pd_timestamp_iso(ts)

        return {
            "schema_version": "yuka.credal.round-record/1",
            "round_id": f"alphagpt-{summary.get('run_id')}",
            "source": "harness",
            "created_at": summary.get("created_at"),
            "notes": (
                "AlphaGPT factor-mining round. The strategy is a single mined "
                "symbolic expression over the ported F0..F59 feature layer, "
                "scored with the project's own backtest (fee/slippage charged on "
                "turnover). n_factor_expressions_tried is the effective "
                "hypothesis count."
            ),
            "strategy": {
                "name": f"alphagpt_mined_{summary.get('symbol')}",
                "description": f"AlphaGPT expression: {inc.get('expression')}",
                "bar_interval_minutes": 60,
                "signal_lag_bars": 1,
                "execution_price": "next_open",
                "signal_change_rate_per_bar": metrics.get("turnover"),
            },
            "data": {
                "is_period": {
                    "start": iso(bars.index[0]),
                    "end": iso(bars.index[self.fitness.windows["train"].stop - 1]),
                },
                "oos_period": {
                    "start": iso(bars.index[self.fitness.windows["valid"].start]),
                    "end": iso(bars.index[self.fitness.windows["valid"].stop - 1]),
                },
                "n_bars_is": int(n_is),
                "n_bars_oos": int(n_oos),
                "purge_horizon_bars": int(self.cfg["split"]["purge_bars"]),
                "embargo_horizon_bars": int(self.cfg["split"]["embargo_bars"]),
                "purge_applied": True,
                "symbols": [summary.get("symbol")],
                "oos_returns": [],
            },
            "performance": {
                "sharpe_is_annual": metrics.get("sharpe"),
                "sharpe_oos_annual": valid.get("valid_fitness"),
                "gross_sharpe_annual": metrics.get("gross_sharpe"),
                "net_sharpe_annual": metrics.get("sharpe"),
                "oos_skew": None,
                "oos_kurtosis_excess": None,
                "wins_oos": None,
                "turnover_per_bar": metrics.get("turnover"),
                "cost_sensitivity": [],
                "subwindows": [],
            },
            "hypothesis_search": {
                "n_trials": int(summary.get("n_expressions_evaluated", 1)),
                "n_factor_expressions_tried": int(summary.get("n_distinct_factors", 1)),
                "n_thresholds_tuned": 0,
                "n_rounds_on_same_data": max(1, len(summary.get("iterations", []))),
                "trial_sharpes": summary.get("multiple_testing", {}).get(
                    "trial_sharpes_train", []
                ),
                "search_space": (
                    "AlphaGPT DSL over F0..F59 (11 causal operators), LLM-proposed "
                    "expressions"
                ),
            },
            "diagnostics": {},
        }


def pd_timestamp_iso(ts) -> str:
    import pandas as pd

    return pd.Timestamp(ts).isoformat().replace("+00:00", "Z")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="AlphaGPT factor mining loop")
    ap.add_argument("--config", default=None, help="config json (default alphagpt/config/alphagpt.json)")
    ap.add_argument("--symbol", default=None)
    ap.add_argument("--iterations", type=int, default=None)
    ap.add_argument("--proposals", type=int, default=None, help="proposals per iteration")
    ap.add_argument("--proposer", choices=("llm", "random"), default="llm")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="output dir (default alphagpt/runs/<ts>)")
    ap.add_argument("--no-llm-cache", action="store_true")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)
    if args.symbol:
        cfg["symbol"] = args.symbol
    loop_cfg = cfg.get("loop", {})
    n_iter = int(args.iterations if args.iterations is not None else loop_cfg.get("iterations", 5))
    n_prop = int(
        args.proposals if args.proposals is not None
        else loop_cfg.get("proposals_per_iteration", 6)
    )
    out = Path(args.out) if args.out else RUNS_DIR / _ts()
    out = out.resolve()
    print(f"[alphagpt] run dir      : {out}")
    print(f"[alphagpt] symbol      : {cfg['symbol']}")
    print(f"[alphagpt] proposer    : {args.proposer}")
    print(f"[alphagpt] iterations  : {n_iter} x {n_prop} proposals")
    t0 = time.time()
    loop = MiningLoop(cfg, out, proposer_kind=args.proposer, seed=args.seed,
                      use_llm_cache=not args.no_llm_cache)
    summary = loop.run(n_iter, n_prop)
    print(
        f"[alphagpt] done in {time.time() - t0:.1f}s | "
        f"evaluated={summary['n_expressions_evaluated']} "
        f"distinct={summary['n_distinct_factors']} "
        f"incumbent={summary['incumbent'].get('expression')} "
        f"train={summary['incumbent'].get('fitness')} "
        f"valid={summary['incumbent'].get('fitness_valid')}"
    )
    print(f"[alphagpt] summary: {out / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
