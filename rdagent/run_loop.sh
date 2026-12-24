#!/usr/bin/env bash
# Run the RD-Agent factor loop against our crypto dataset.
#
#   bash rdagent/run_loop.sh --iterations 3
#
# Writes, per run:
#   rdagent/runs/<timestamp>/iteration_<n>.json   the round record (Credal contract)
#   rdagent/runs/<timestamp>/state.json           incumbent + trial history
#   rdagent/runs/<timestamp>/driver.log           the full RD-Agent log
#   rdagent/runs/<timestamp>/workspaces/...       the factor code the coder wrote
#
# Options:
#   --iterations N     number of loop iterations            (default: config, 3)
#   --config PATH      scenario config json                 (default: rdagent/config/scenario.json)
#   --data-root PATH   dataset root                         (default: $RDAGENT_DATA_ROOT or the config)
#   --symbol SYM       instrument, e.g. BTCUSDT             (default: $RDAGENT_SYMBOL or the config)
#   --run-dir PATH     where to write the records           (default: rdagent/runs/<timestamp>)
#   --skip-data-prep   reuse the existing factor data folder
#
# Environment:
#   RDAGENT_VENV       python env with RD-Agent   (default /home/da/.cache/venvs/rdagent)
#   RDAGENT_WORK_DIR   scratch dir for the run    (default /home/da/.cache/rdagent/run)
#                      MUST be on a filesystem that supports symlinks: RD-Agent
#                      symlinks the data files into each factor workspace.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RDAGENT_VENV="${RDAGENT_VENV:-/home/da/.cache/venvs/rdagent}"
PY="$RDAGENT_VENV/bin/python"
WORK_DIR="${RDAGENT_WORK_DIR:-/home/da/.cache/rdagent/run}"

ITERATIONS=""
CONFIG=""
DATA_ROOT="${RDAGENT_DATA_ROOT:-}"
SYMBOL="${RDAGENT_SYMBOL:-}"
RUN_DIR=""
SKIP_DATA_PREP=0

while [ $# -gt 0 ]; do
  case "$1" in
    --iterations) ITERATIONS="$2"; shift 2 ;;
    --config) CONFIG="$2"; shift 2 ;;
    --data-root) DATA_ROOT="$2"; shift 2 ;;
    --symbol) SYMBOL="$2"; shift 2 ;;
    --run-dir) RUN_DIR="$2"; shift 2 ;;
    --skip-data-prep) SKIP_DATA_PREP=1; shift ;;
    -h|--help) sed -n '2,25p' "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done

[ -x "$PY" ] || { echo "no python at $PY -- run: bash rdagent/env/setup.sh" >&2; exit 1; }

if [ -z "$RUN_DIR" ]; then
  RUN_DIR="$REPO_ROOT/rdagent/runs/$(date +%Y%m%d-%H%M%S)"
fi
mkdir -p "$RUN_DIR"
mkdir -p "$WORK_DIR"

export RDAGENT_RUN_DIR="$RUN_DIR"
[ -n "$DATA_ROOT" ] && export RDAGENT_DATA_ROOT="$DATA_ROOT"
[ -n "$SYMBOL" ] && export RDAGENT_SYMBOL="$SYMBOL"
export PYTHONPATH="$REPO_ROOT/rdagent/src:$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
# litellm/httpx cannot speak the socks5 proxy in ALL_PROXY
unset ALL_PROXY all_proxy

# Load the layered RD-Agent environment (chat, reviewer, embedding, data,
# local overrides).  00-common.env is skipped because our scenario config
# freezes history-only QLIB_FACTOR_* windows.
ENV_DIR="${RDAGENT_ENV_DIR:-}"
if [ -z "$ENV_DIR" ]; then
  for cand in "/home/da/桌面/iflow/rdagent-crypto (副本)/env" "/home/da/桌面/iflow/rdagent-crypto/env"; do
    if [ -d "$cand" ]; then ENV_DIR="$cand"; break; fi
  done
fi
if [ -n "$ENV_DIR" ] && [ -d "$ENV_DIR" ]; then
  : "${RDAGENT_ROOT:=/home/da/.cache/rdagent}"
  : "${RDAGENT_WORK:=${RDAGENT_ROOT}/git_ignore_folder}"
  : "${QLIB_DATA_ROOT:=${HOME}/.qlib/qlib_data}"
  : "${QLIB_CRYPTO_DATA:=${QLIB_DATA_ROOT}/crypto_hft}"
  export RDAGENT_ROOT RDAGENT_WORK QLIB_DATA_ROOT QLIB_CRYPTO_DATA
  set -a
  for f in "$ENV_DIR"/10-llm-primary.env "$ENV_DIR"/11-llm-reviewer.env "$ENV_DIR"/12-llm-embedding.env "$ENV_DIR"/2*.env "$ENV_DIR"/90-local.env; do
    [ -f "$f" ] && . "$f"
  done
  set +a
fi

ARGS=(--run-dir "$RUN_DIR")
[ -n "$ITERATIONS" ] && ARGS+=(--iterations "$ITERATIONS")
[ -n "$CONFIG" ] && ARGS+=(--config "$CONFIG")
[ "$SKIP_DATA_PREP" = "1" ] && ARGS+=(--skip-data-prep)

echo "== run dir : $RUN_DIR"
echo "== work dir: $WORK_DIR"
echo "== python  : $PY"

cd "$WORK_DIR"
if ! command -v conda >/dev/null 2>&1; then
  export PATH="$REPO_ROOT/rdagent/env/conda-shim:$PATH"
fi
# RD-Agent logs its litellm settings object, which includes the API key, so the
# driver log is redacted before it is written.
"$PY" -m yuka_rdagent.loop "${ARGS[@]}" 2>&1 \
  | perl -pe 's/(?<![A-Za-z0-9])(sk-[A-Za-z0-9_-]{4})[A-Za-z0-9_-]+/$1***REDACTED***/g' \
  | tee "$RUN_DIR/driver.log"

echo
echo "== records"
ls -1 "$RUN_DIR"/iteration_*.json 2>/dev/null || echo "(none -- check $RUN_DIR/driver.log)"
