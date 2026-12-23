#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Run the AlphaGPT factor-mining loop against our crypto 60-minute data.
#
#   bash alphagpt/run_loop.sh                       # 5 iterations x 6 proposals
#   bash alphagpt/run_loop.sh --iterations 3 --proposals 4
#   bash alphagpt/run_loop.sh --proposer random     # offline control group
#   bash alphagpt/run_loop.sh --symbol ETHUSDT
#
# Output: alphagpt/runs/<timestamp>/{summary.json,iteration_XXX.json,...}
#
# The interpreter is the isolated AlphaGPT venv (see alphagpt/env/setup.sh);
# it falls back to the project venv when the isolated one does not exist yet.
# ---------------------------------------------------------------------------
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/.." && pwd)"
cd "$REPO"

VENV="${ALPHAGPT_VENV:-/home/da/.cache/venvs/alphagpt}"
if [[ -x "$VENV/bin/python" ]]; then
  PY="$VENV/bin/python"
else
  echo "[run_loop] isolated venv $VENV not found; falling back to the project venv" >&2
  echo "[run_loop] (run 'bash alphagpt/env/setup.sh' to create it)" >&2
  PY="${YUKA_PYTHON:-/home/da/.cache/venvs/yuka/bin/python}"
fi

# The crypto bars live in <repo>/data/<SYMBOL>/1h.parquet.  In a git worktree
# that directory is gitignored and therefore only present in the main
# checkout, so fall back to it explicitly.
if [[ -z "${YUKA_DATA_DIR:-}" ]]; then
  if [[ -d "$REPO/data" ]]; then
    export YUKA_DATA_DIR="$REPO/data"
  elif [[ -d "/home/da/桌面/iflow/yukaCTA/data" ]]; then
    export YUKA_DATA_DIR="/home/da/桌面/iflow/yukaCTA/data"
    echo "[run_loop] using shared dataset at $YUKA_DATA_DIR" >&2
  fi
fi

echo "[run_loop] repo    : $REPO"
echo "[run_loop] python  : $PY ($("$PY" -V 2>&1))"
echo "[run_loop] data    : ${YUKA_DATA_DIR:-<repo>/data}"

exec "$PY" -m alphagpt.mine_loop "$@"
