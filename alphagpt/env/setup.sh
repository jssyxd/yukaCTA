#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# AlphaGPT isolated environment recipe  (yukaCTA / crypto 60-minute bars)
#
# WHY an isolated venv:
#   AlphaGPT's model_core needs numpy + pandas (+ torch for its *native*
#   policy-gradient trainer).  The project venv
#   (/home/da/.cache/venvs/yuka) stays untouched so the research harness
#   keeps its own dependency set.
#
# WHY outside the repo:
#   The repo filesystem does not support symlinks and `uv venv` creates
#   symlinks to the interpreter.  So the venv lives at
#       /home/da/.cache/venvs/alphagpt
#
# WHY NO TORCH BY DEFAULT:
#   torch's CPU wheel unpacks to ~1.3 GB.  The disk on this host has only
#   ~0.8-2.7 GB free and is shared with five other workers, so torch does
#   not reliably fit.  AlphaGPT's *expression DSL* (model_core/ops.py +
#   model_core/vm.py) does not need torch: the patch
#   alphagpt/patch/0002-torch-free-numpy-backend.patch gives it a numpy
#   backend with identical semantics.  The native REINFORCE trainer
#   (model_core/alphagpt.py) still needs torch - install it with
#
#       ALPHAGPT_WITH_TORCH=1 bash alphagpt/env/setup.sh
#
#   (needs ~1.5 GB free; it will fail loudly if there is not enough room.)
#
# Usage:
#   bash alphagpt/env/setup.sh          # create/repair the venv
#   bash alphagpt/env/setup.sh --check  # verify only, install nothing
# ---------------------------------------------------------------------------
set -euo pipefail

VENV="${ALPHAGPT_VENV:-/home/da/.cache/venvs/alphagpt}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-/home/da/.cache/uv}"
PYVER="${ALPHAGPT_PYVER:-3.11}"
TORCH_INDEX="https://download.pytorch.org/whl/cpu"
TORCH_VERSION="${ALPHAGPT_TORCH:-2.9.1+cpu}"
WITH_TORCH="${ALPHAGPT_WITH_TORCH:-0}"

log() { printf '[setup] %s\n' "$*"; }

if [[ "${1:-}" == "--check" ]]; then
  if [[ -x "$VENV/bin/python" ]]; then
    "$VENV/bin/python" - <<'PY'
import sys, importlib
print("python", sys.version.split()[0])
for m in ("numpy", "pandas", "pyarrow", "torch"):
    try:
        mod = importlib.import_module(m)
        print(f"  ok  {m:10s} {getattr(mod, '__version__', '?')}")
    except Exception as exc:
        print(f"  --  {m:10s} not installed ({exc.__class__.__name__})")
PY
  else
    log "venv missing: $VENV"
    exit 1
  fi
  exit 0
fi

command -v uv >/dev/null || { log "uv not found on PATH"; exit 1; }

log "ensuring python $PYVER is available (uv managed)"
uv python install "$PYVER"

log "creating venv at $VENV"
if [[ ! -x "$VENV/bin/python" ]]; then
  uv venv --python "$PYVER" "$VENV"
fi
PY="$VENV/bin/python"

log "installing runtime deps (numpy / pandas / pyarrow / tqdm / loguru)"
# --no-cache keeps the shared uv cache from growing another copy of these
# wheels: the disk on this host is contended by the other workers.
uv pip install --no-cache --python "$PY" \
  "numpy>=1.24" "pandas>=2.0" "pyarrow>=12" "tqdm>=4.66" "loguru>=0.7"

if [[ "$WITH_TORCH" == "1" ]]; then
  log "installing torch ${TORCH_VERSION} (CPU wheel, ~1.3 GB unpacked)"
  PY_TAG="${PYVER/./}"
  case "$PYVER" in
    3.10) PY_TAG=310 ;;
    3.11) PY_TAG=311 ;;
    3.12) PY_TAG=312 ;;
    3.13) PY_TAG=313 ;;
  esac
  # NOTE: the wheel file name encodes the local version as %2B ("+"), so the
  # needle must use the URL-encoded form, not a literal "+".
  NEEDLE="torch-${TORCH_VERSION/+/%2B}-cp${PY_TAG}-cp${PY_TAG}-manylinux_2_28_x86_64.whl"
  INDEX_HTML="$(curl -sL --max-time 60 "$TORCH_INDEX/torch/" || true)"
  # `grep -m1` (not `grep | head -1`): with `set -o pipefail` head closes the
  # pipe early, grep dies with SIGPIPE and the whole script aborts.
  WHEEL_URL="$(printf '%s' "$INDEX_HTML" | grep -m1 -oE "https://[^\"]*${NEEDLE}" || true)"
  if [[ -z "$WHEEL_URL" ]]; then
    WHEEL_URL="${ALPHAGPT_TORCH_WHEEL_URL:-}"
  fi
  if [[ -z "$WHEEL_URL" ]]; then
    log "could not resolve a torch ${TORCH_VERSION} cp${PY_TAG} cpu wheel URL"
    log "set ALPHAGPT_TORCH_WHEEL_URL=<url> and retry"
    exit 1
  fi
  log "wheel: $WHEEL_URL"
  uv pip install --no-cache --python "$PY" "$WHEEL_URL"
fi

log "verifying"
"$PY" - <<'PY'
import sys, importlib
print("python", sys.version.split()[0])
for m in ("numpy", "pandas", "pyarrow", "tqdm"):
    mod = importlib.import_module(m)
    print(f"  ok  {m:10s} {getattr(mod, '__version__', '?')}")
PY

log "smoke test: import the patched AlphaGPT DSL"
"$PY" - <<'PY'
import os, sys
from pathlib import Path
here = Path(__file__).resolve().parent if "__file__" in dir() else Path.cwd()
root = Path.cwd()
sys.path.insert(0, str(root / "alphagpt" / "vendor" / "AlphaGPT"))
os.environ["ALPHAGPT_FEATURE_NAMES"] = ",".join(f"f{i}" for i in range(60))
try:
    from model_core.vm import StackVM
    from model_core.vocab import FORMULA_VOCAB
    print("  ok  model_core.vm imported; vocab size =", FORMULA_VOCAB.size)
except Exception as exc:
    print("  --  model_core.vm import failed:", exc)
PY

log "done. Activate with: source $VENV/bin/activate"
