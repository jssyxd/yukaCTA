"""Driver for the RD-Agent factor loop on our crypto data.

What it does, in order:

1. reads the scenario config (``rdagent/config/scenario.json``),
2. exports the environment RD-Agent needs (LLM backend, factor data folder,
   python binary, workspace on a symlink-capable filesystem),
3. builds the factor data folder from our crypto bars + ported features,
4. runs RD-Agent's own ``FactorRDLoop`` (propose -> implement -> evaluate ->
   feedback) for N iterations,
5. writes ``<run>/iteration_<n>.json`` for every round: a
   ``yuka.credal.round-record/1`` document plus the RD-Agent extras.

The RD-Agent loop itself is *not* modified: the only patch is the runner hook
(``rdagent/patch/0001-*.patch``) that swaps the qlib-docker backtest for our
harness.

**Import order matters.**  RD-Agent instantiates its settings objects at
import time (``FACTOR_COSTEER_SETTINGS``, ``LLM_SETTINGS``, ...) and
pydantic-settings reads the environment *once*, at that moment.  So the
environment has to be exported **before** ``rdagent`` is imported -- hence the
bootstrap at the bottom of this module.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

from .config import load_config, llm_env
from .records import RunState, build_round_record


# --------------------------------------------------------------------------
# environment
# --------------------------------------------------------------------------
def prepare_environment(cfg: dict[str, Any]) -> dict[str, str]:
    """Export everything RD-Agent reads from the environment.

    Must run **before** RD-Agent is imported: the settings objects are
    instantiated at import time.
    """
    env = llm_env(cfg)

    # --- the bridge that replaces the qlib docker backtest -----------------
    env["YUKA_RDAGENT_EVAL"] = "1"

    # --- import path for the factor code ---------------------------------
    # the LLM's factor.py imports `yuka_rdagent.factor_io.save_result`
    repo_src = str(Path(cfg["repo_root"]) / "rdagent" / "src")
    project_src = str(Path(cfg["repo_root"]) / "src")
    parts = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
    for p in (repo_src, project_src):
        if p not in parts:
            parts.insert(0, p)
    env["PYTHONPATH"] = os.pathsep.join(parts)

    # --- factor data folder (our crypto bars + ported features) -----------
    env["FACTOR_CoSTEER_data_folder"] = cfg["factor_data_folder"]
    env["FACTOR_CoSTEER_data_folder_debug"] = cfg["factor_data_folder_debug"]
    # the factor code is executed with *this* interpreter
    env["FACTOR_CoSTEER_python_bin"] = sys.executable

    # --- workspace on a symlink-capable filesystem -------------------------
    # RD-Agent symlinks the data files into the workspace; the repo mount does
    # not support symlinks, so the workspace lives on the local disk.
    workspace = Path(cfg.get("workspace_path", "/home/da/.cache/rdagent/workspace"))
    workspace.mkdir(parents=True, exist_ok=True)
    # RDAgentSettings has no env_prefix, so the field names are the env vars
    env["WORKSPACE_PATH"] = str(workspace)
    env["PICKLE_CACHE_FOLDER_PATH_STR"] = str(workspace.parent / "pickle_cache")
    env.setdefault("CACHE_WITH_PICKLE", "false")
    # RD-Agent's CondaConf resolves the factor Python by asking `conda run`
    # for PATH.  This machine has no conda; put the uv venv and the repo's
    # conda shim first so the factor code runs with the project interpreter.
    repo_root = Path(cfg["repo_root"])
    venv_bin = str(Path(sys.executable).parent)
    shim_dir = str(repo_root / "rdagent" / "env" / "conda-shim")
    env["PATH"] = os.pathsep.join(
        [venv_bin, shim_dir] + [p for p in os.environ.get("PATH", "").split(os.pathsep) if p]
    )

    # --- conda env name ----------------------------------------------------
    # RD-Agent's `get_factor_env()` builds `CondaConf(conda_env_name=...)`
    # from $CONDA_DEFAULT_ENV and *requires* a non-empty string.  The machine
    # has a prepared env `rdagent4qlib` (qlib 0.9.8 + torch cpu) that the
    # stock qlib path would use; we only need the name so the settings
    # object validates and the runtime-environment prompt is filled in.
    env.setdefault("CONDA_DEFAULT_ENV", "rdagent4qlib")

    # --- the scenario's own train/valid/test windows (prompt only) --------
    env.setdefault("QLIB_FACTOR_TRAIN_START", cfg.get("train_start", "2019-09-08"))
    env.setdefault("QLIB_FACTOR_TRAIN_END", cfg.get("train_end", "2024-10-07"))
    env.setdefault("QLIB_FACTOR_VALID_START", cfg.get("valid_start", "2024-10-07"))
    env.setdefault("QLIB_FACTOR_VALID_END", cfg.get("valid_end", "2024-10-09"))
    env.setdefault("QLIB_FACTOR_TEST_START", cfg.get("test_start", "2024-10-09"))
    env.setdefault("QLIB_FACTOR_TEST_END", cfg.get("test_end", "2026-12-13"))
    env.setdefault("QLIB_FACTOR_EVOLVING_N", str(cfg.get("loop", {}).get("n_iterations", 3)))

    for key, value in env.items():
        os.environ[key] = value
    # litellm (httpx) cannot speak the socks5 proxy that ALL_PROXY points at
    # ("Unknown scheme for proxy URL URL('socks://127.0.0.1:7897/')"), so the
    # socks entry has to go; the plain http(s) proxy is kept.
    for key in ("ALL_PROXY", "all_proxy"):
        os.environ.pop(key, None)
    return env


# --------------------------------------------------------------------------
# bootstrap: export the environment, *then* import RD-Agent
# --------------------------------------------------------------------------
_BOOTSTRAP_ERROR: Exception | None = None
_BOOTSTRAP_CFG: dict[str, Any] = {}

def _install_local_embedding_fallback() -> None:
    """Deterministic hashed embeddings for offline/region-blocked runs.

    RD-Agent's knowledge base only uses embeddings for similarity lookup; the
    factor evaluation itself lives in the bridge and never calls an embedding
    API.  Set ``YUKA_RDAGENT_LOCAL_EMBEDDING=1`` when the configured embedding
    endpoint is unreachable.
    """
    if os.environ.get("YUKA_RDAGENT_LOCAL_EMBEDDING") != "1":
        return
    import hashlib
    import math
    import re

    from rdagent.oai.backend.litellm import LiteLLMAPIBackend

    def _local_embed(self, input_content_list):
        result = []
        for text in input_content_list:
            vec = [0.0] * 64
            for token in re.findall(r"\w+", str(text).lower()):
                digest = hashlib.sha256(token.encode("utf-8")).digest()
                idx = digest[0] % 64
                vec[idx] += 1.0 if digest[1] & 1 else -1.0
            norm = math.sqrt(sum(x * x for x in vec))
            result.append([x / norm for x in vec] if norm > 0 else vec)
        return result

    LiteLLMAPIBackend._create_embedding_inner_function = _local_embed


try:
    _BOOTSTRAP_CFG = load_config()
    prepare_environment(_BOOTSTRAP_CFG)
    from rdagent.app.qlib_rd_loop.factor import FactorRDLoop as _FactorRDLoopBase
    from .bridge import install_feedback_patch

    # RD-Agent's feedback summarizer raises `KeyError: 'Current Result'` for
    # every result shape that is not a Series named "0" (None, a nameless
    # Series, ...).  Install the shape-agnostic replacement before any round
    # can reach the feedback step.
    install_feedback_patch()
    _install_local_embedding_fallback()
except Exception as exc:  # pragma: no cover - reported by main()
    _BOOTSTRAP_ERROR = exc
    _FactorRDLoopBase = object  # type: ignore[assignment,misc]


class YukaFactorRDLoop(_FactorRDLoopBase):  # type: ignore[misc,valid-type]
    """RD-Agent's factor loop + our per-iteration record writer.

    The class lives at module level because RD-Agent pickles the loop object
    for its checkpoints, and a class defined inside a function is not
    picklable.
    """

    cfg: dict[str, Any] = {}
    run_dir: Path = Path(".")

    def record(self, prev_out: dict[str, Any]):
        super().record(prev_out)
        n = len(self.trace.hist)
        run_dir = Path(self.run_dir)
        state = RunState(run_dir / "state.json")
        ctx = _next_ctx(run_dir, state)
        if ctx is None:
            print(f"[yuka] iteration {n}: no evaluation context found", flush=True)
            return
        feedback = prev_out.get("feedback")
        is_sharpe = ctx.get("record", {}).get("performance", {}).get("sharpe_is_annual")
        if is_sharpe is not None:
            state.data["trial_sharpes"].append(float(is_sharpe))
        state.data["n_factor_expressions"] = int(state.data.get("n_factor_expressions", 0)) + max(
            1, len(ctx.get("tasks", []))
        )
        record = build_round_record(
            iteration=n,
            ctx=ctx,
            feedback=feedback,
            cfg=self.cfg,
            incumbent=state.data.get("incumbent"),
            trial_sharpes=state.data.get("trial_sharpes", []),
            n_factor_expressions=state.data.get("n_factor_expressions", 0),
            n_rounds_on_same_data=n,
        )
        out = run_dir / f"iteration_{n:03d}.json"
        out.write_text(json.dumps(record, indent=1, default=str), encoding="utf-8")
        write_round_code(run_dir, n, ctx.get("codes") or {})
        # the incumbent is the best OOS net Sharpe seen so far
        if record["improved_incumbent"]:
            state.data["incumbent"] = {
                "iteration": n,
                "label": ctx.get("record", {}).get("label"),
                "metrics": record["metrics"],
            }
        state.save()
        print(
            f"[yuka] iteration {n}: OOS net Sharpe "
            f"{record['performance'].get('sharpe_oos_annual')} -> {out}",
            flush=True,
        )


# --------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------
def prepare_data(cfg: dict[str, Any]) -> dict[str, Any]:
    from .data_prep import write_factor_data_folder

    return write_factor_data_folder(cfg)


def seed_incumbent(cfg: dict[str, Any], run_dir: Path) -> dict[str, Any]:
    """Make the ported yukaCTA model the round-0 incumbent.

    RD-Agent only develops a baseline experiment when the new experiment has a
    based experiment, so round 1 of a fresh run has no SOTA at all and its
    ``improved_incumbent`` flag would be vacuously true.  Measuring the port
    once up front gives every round -- including round 1 -- the incumbent the
    README promises.
    """
    from .bridge import evaluate_ported_baseline
    from .evaluator import finite_or_none

    state = RunState(run_dir / "state.json")
    if state.data.get("incumbent") is not None:
        return state.data["incumbent"]
    out = evaluate_ported_baseline(cfg)
    metrics = {k: finite_or_none(v) for k, v in out["metrics"].items()}
    incumbent = {"iteration": 0, "label": out["record"]["label"], "metrics": metrics}
    state.data["incumbent"] = incumbent
    state.data["baseline"] = incumbent
    state.save()
    print(
        f"[yuka] incumbent seeded with the ported model: OOS net Sharpe "
        f"{metrics.get('1h.net.sharpe')}",
        flush=True,
    )
    return incumbent


def run_loop(cfg: dict[str, Any], iterations: int) -> int:
    """Run RD-Agent's factor loop and write the iteration records."""
    if _BOOTSTRAP_ERROR is not None:
        raise SystemExit(f"could not bootstrap RD-Agent: {_BOOTSTRAP_ERROR}")

    from rdagent.app.qlib_rd_loop.conf import FACTOR_PROP_SETTING

    run_dir = Path(cfg["run_dir"])
    run_dir.mkdir(parents=True, exist_ok=True)

    seed_incumbent(cfg, run_dir)

    YukaFactorRDLoop.cfg = cfg
    YukaFactorRDLoop.run_dir = run_dir
    loop = YukaFactorRDLoop(FACTOR_PROP_SETTING)
    asyncio.run(loop.run(loop_n=iterations))
    return 0



def _next_ctx(run_dir: Path, state: RunState) -> dict[str, Any] | None:
    """Pick the evaluation context that has not been consumed yet."""
    ctx_dir = run_dir / "_ctx"
    if not ctx_dir.exists():
        return None
    consumed = set(state.data.get("consumed_ctx", []))
    for path in sorted(ctx_dir.glob("eval_*.json")):
        if path.name in consumed:
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        state.data.setdefault("consumed_ctx", []).append(path.name)
        # eval_0000 is the baseline experiment written while the coder runs;
        # the iteration record must describe the new factor result.
        if payload.get("kind") == "baseline":
            continue
        return payload
    return None


def write_round_code(run_dir: Path, iteration: int, codes: dict[str, Any]) -> None:
    """Save the factor code the CoSTEER coder actually ran, next to the record.

    RD-Agent's own workspaces live in a shared, hash-named folder on the local
    disk (`WORKSPACE_PATH`) and are reused across runs, so the per-round code is
    taken from the evaluation context instead of from that folder.
    """
    if not codes:
        return
    dest = run_dir / "workspaces" / f"iteration_{iteration:03d}"
    dest.mkdir(parents=True, exist_ok=True)
    for name, code in codes.items():
        if not isinstance(code, str):
            continue
        (dest / Path(str(name)).name).write_text(code, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run the RD-Agent factor loop on yukaCTA crypto data")
    ap.add_argument("--config", default=None, help="scenario config json")
    ap.add_argument("--iterations", type=int, default=None, help="number of loop iterations")
    ap.add_argument("--run-dir", default=None, help="where to write iteration_<n>.json")
    ap.add_argument("--skip-data-prep", action="store_true", help="reuse the existing factor data folder")
    ap.add_argument(
        "--check-feedback",
        action="store_true",
        help="run the feedback-path self check and exit (no LLM call, no data)",
    )
    args = ap.parse_args(argv)

    if args.check_feedback:
        if _BOOTSTRAP_ERROR is not None:
            raise SystemExit(f"could not bootstrap RD-Agent: {_BOOTSTRAP_ERROR}")
        from .bridge import check_feedback_path

        report = check_feedback_path()
        print(json.dumps(report, indent=1))
        print("[yuka] feedback path OK", flush=True)
        return 0

    cfg = load_config(args.config)
    # the bridge resolves its own config lazily through load_config(), which
    # only honours RDAGENT_SCENARIO_CONFIG -- without this a --config run
    # would silently evaluate against the default scenario.
    os.environ["RDAGENT_SCENARIO_CONFIG"] = cfg["config_path"]
    if args.run_dir:
        cfg["run_dir"] = args.run_dir
    if not cfg.get("run_dir"):
        cfg["run_dir"] = os.environ.get("RDAGENT_RUN_DIR", "")
    if not cfg.get("run_dir"):
        raise SystemExit("no run directory: pass --run-dir or set RDAGENT_RUN_DIR")

    iterations = args.iterations or int(cfg.get("loop", {}).get("n_iterations", 3))

    env = prepare_environment(cfg)
    print("[yuka] environment:", json.dumps({k: v for k, v in env.items() if "KEY" not in k}, indent=1), flush=True)

    if not args.skip_data_prep:
        summary = prepare_data(cfg)
        print(f"[yuka] factor data: {summary['n_bars']} bars {summary['start']} .. {summary['end']}", flush=True)

    return run_loop(cfg, iterations)


if __name__ == "__main__":
    raise SystemExit(main())
