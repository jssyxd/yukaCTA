"""Scenario configuration for the RD-Agent <-> yukaCTA integration.

Everything the loop needs is in one JSON file (``rdagent/config/scenario.json``)
so the run is reproducible and the captain can retarget it at another symbol or
another data root without touching code.

Environment overrides (highest priority first):

===========================  ============================================
``RDAGENT_SCENARIO_CONFIG``   path of the JSON config
``RDAGENT_DATA_ROOT``         dataset root (overrides ``data_root``)
``RDAGENT_SYMBOL``            instrument key, e.g. ``BTCUSDT``
``RDAGENT_RUN_DIR``           where the run artifacts are written
===========================  ============================================
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from . import REPO_ROOT

DEFAULT_CONFIG_PATH = REPO_ROOT / "rdagent" / "config" / "scenario.json"

#: Metric names the RD-Agent feedback summarizer hard-codes
#: (``rdagent/scenarios/qlib/developer/feedback.py::IMPORTANT_METRICS``).
#: Our evaluator must emit exactly these keys or the feedback step raises
#: ``KeyError``.  They are qlib's daily-bar names; for 1h bars we *also* emit
#: explicit ``1h.*`` aliases (see :mod:`yuka_rdagent.evaluator`).
REQUIRED_METRIC_NAMES = (
    "IC",
    "1day.excess_return_with_cost.annualized_return",
    "1day.excess_return_with_cost.max_drawdown",
)


def _deep_update(base: dict, extra: dict) -> dict:
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load the scenario config and apply environment overrides."""
    cfg_path = Path(path or os.environ.get("RDAGENT_SCENARIO_CONFIG") or DEFAULT_CONFIG_PATH)
    if not cfg_path.exists():
        raise FileNotFoundError(f"scenario config not found: {cfg_path}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["config_path"] = str(cfg_path)
    cfg["repo_root"] = str(REPO_ROOT)

    env = os.environ
    if env.get("RDAGENT_DATA_ROOT"):
        cfg["data_root"] = env["RDAGENT_DATA_ROOT"]
    if env.get("RDAGENT_LAKE_DIR"):
        cfg["lake_dir"] = env["RDAGENT_LAKE_DIR"]
    if env.get("RDAGENT_SYMBOL"):
        cfg["symbol"] = env["RDAGENT_SYMBOL"]
    if env.get("RDAGENT_TIMEFRAME"):
        cfg["timeframe"] = env["RDAGENT_TIMEFRAME"]
    if env.get("RDAGENT_RUN_DIR"):
        cfg["run_dir"] = env["RDAGENT_RUN_DIR"]

    cfg["data_root"] = str(Path(cfg["data_root"]).expanduser())
    cfg["factor_data_folder"] = str(Path(cfg["factor_data_folder"]).expanduser())
    cfg["factor_data_folder_debug"] = str(Path(cfg["factor_data_folder_debug"]).expanduser())
    if cfg.get("run_dir"):
        cfg["run_dir"] = str(Path(cfg["run_dir"]).expanduser())
    return cfg


def runs_dir(cfg: dict[str, Any]) -> Path:
    """Directory that holds ``iteration_<n>.json`` for the current run."""
    if cfg.get("run_dir"):
        return Path(cfg["run_dir"])
    stamp = os.environ.get("RDAGENT_RUN_STAMP")
    if not stamp:
        raise RuntimeError("no run directory: set RDAGENT_RUN_DIR or RDAGENT_RUN_STAMP")
    return REPO_ROOT / "rdagent" / "runs" / stamp


def llm_env(cfg: dict[str, Any]) -> dict[str, str]:
    """Environment variables that point RD-Agent's LiteLLM backend at an
    OpenAI-compatible endpoint.

    RD-Agent's LiteLLM backend reads the *model* from ``LITELLM_CHAT_MODEL``
    but the *credentials* from litellm's own ``OPENAI_API_KEY`` /
    ``OPENAI_API_BASE``.  ``litellm`` only speaks the OpenAI wire format when
    the model id is prefixed with ``openai/``.
    """
    llm = dict(cfg.get("llm", {}))
    env = {
        "LITELLM_CHAT_MODEL": llm.get("model", "openai/deepseek-flash"),
        "OPENAI_API_KEY": llm.get("api_key", ""),
        "OPENAI_API_BASE": llm.get("api_base", ""),
        "LITELLM_CHAT_TEMPERATURE": str(llm.get("temperature", 0.5)),
        "LITELLM_CHAT_MAX_TOKENS": str(llm.get("max_tokens", 4096)),
        "LITELLM_LOG_LLM_CHAT_CONTENT": "1",
    }
    if llm.get("api_key_env"):
        # never store the key in the repo: read it from the pi auth store
        env["OPENAI_API_KEY"] = _read_key_from_pi_auth(llm["api_key_env"])
    return {k: v for k, v in env.items() if v != ""}


def _read_key_from_pi_auth(provider: str) -> str:
    """Read an API key from the environment first, then ``~/.pi/agent/auth.json``."""
    env_val = os.environ.get(provider, "")
    if env_val:
        return env_val
    import json as _json

    auth = Path.home() / ".pi" / "agent" / "auth.json"
    if not auth.exists():
        return ""
    data = _json.loads(auth.read_text(encoding="utf-8"))
    entry = data.get(provider) or {}
    return str(entry.get("key", ""))
