"""RD-Agent bridge for the yukaCTA crypto project.

This package glues Microsoft's RD-Agent *quant* (qlib) scenario onto the
project's own crypto dataset, feature template and validation harness:

* :mod:`yuka_rdagent.config`    -- scenario configuration + path resolution
* :mod:`yuka_rdagent.data_prep` -- build the RD-Agent factor data folder from
  our 1h crypto bars and the ported F0..F59 feature template
* :mod:`yuka_rdagent.evaluator` -- turn a factor value series into a signal and
  measure it with the project's harness (``src/yuka/backtest.py``)
* :mod:`yuka_rdagent.bridge`    -- the hook the RD-Agent patch calls
* :mod:`yuka_rdagent.loop`      -- the loop driver that writes
  ``rdagent/runs/<ts>/iteration_<n>.json``
* :mod:`yuka_rdagent.records`   -- round-record builder (Credal contract)

Nothing in here imports RD-Agent at module import time, so the package can be
used standalone (e.g. by ``tools/``) without the RD-Agent environment.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

__all__ = ["REPO_ROOT", "ensure_repo_on_path"]

# repo root = <repo>/rdagent/src/yuka_rdagent/__init__.py -> parents[3]
REPO_ROOT = Path(os.environ.get("YUKA_REPO_ROOT", Path(__file__).resolve().parents[3]))


def ensure_repo_on_path() -> Path:
    """Make ``<repo>/src`` importable so ``import yuka.*`` works."""
    src = REPO_ROOT / "src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    return REPO_ROOT
