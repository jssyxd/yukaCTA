#!/usr/bin/env bash
# Recreate the RD-Agent environment for the yukaCTA crypto factor loop.
#
#   bash rdagent/env/setup.sh
#
# What it does:
#   1. clones microsoft/RD-Agent (shallow) into $RDAGENT_SRC
#   2. applies the patches in rdagent/patch/ to that clone
#   3. creates a python 3.11 venv in $RDAGENT_VENV (outside the repo: the
#      repo mount does not support symlinks)
#   4. installs rdagent (editable) + the minimal runtime requirements
#   5. runs a smoke test
#
# Environment overrides:
#   RDAGENT_SRC   clone location        (default /home/da/.cache/src/rd-agent)
#   RDAGENT_VENV  venv location         (default /home/da/.cache/venvs/rdagent)
#   UV_CACHE_DIR  uv cache              (default /home/da/.cache/uv)
#   RDAGENT_PY    python version        (default 3.11)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RDAGENT_SRC="${RDAGENT_SRC:-/home/da/.cache/src/rd-agent}"
RDAGENT_VENV="${RDAGENT_VENV:-/home/da/.cache/venvs/rdagent}"
RDAGENT_PY="${RDAGENT_PY:-3.11}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-/home/da/.cache/uv}"

echo "== repo        : $REPO_ROOT"
echo "== rd-agent src: $RDAGENT_SRC"
echo "== venv        : $RDAGENT_VENV"
echo "== uv cache    : $UV_CACHE_DIR"

command -v uv >/dev/null || { echo "uv not found: https://docs.astral.sh/uv/"; exit 1; }

# ---------------------------------------------------------------- 1. clone
if [ ! -d "$RDAGENT_SRC/.git" ]; then
  echo "== cloning microsoft/RD-Agent"
  mkdir -p "$(dirname "$RDAGENT_SRC")"
  git clone --depth 1 https://github.com/microsoft/RD-Agent.git "$RDAGENT_SRC"
fi
cd "$RDAGENT_SRC"
echo "== rd-agent HEAD: $(git log --oneline -1)"

# ---------------------------------------------------------------- 2. patch
for patch_file in "$REPO_ROOT"/rdagent/patch/*.patch; do
  [ -e "$patch_file" ] || continue
  name="$(basename "$patch_file")"
  if git apply --reverse --check "$patch_file" >/dev/null 2>&1; then
    echo "== patch already applied: $name"
  else
    echo "== applying $name"
    git apply "$patch_file"
  fi
done

# ---------------------------------------------------------------- 3. venv
if [ ! -x "$RDAGENT_VENV/bin/python" ]; then
  echo "== creating venv (python $RDAGENT_PY)"
  uv python install "$RDAGENT_PY" || true
  uv venv --python "$RDAGENT_PY" "$RDAGENT_VENV"
fi
PY="$RDAGENT_VENV/bin/python"
"$PY" -V

# ---------------------------------------------------------------- 4. install
echo "== installing runtime requirements"
uv pip install --python "$PY" -r "$REPO_ROOT/rdagent/env/requirements-rdagent.txt"
echo "== installing rd-agent (editable, no deps: the deps are pinned above)"
uv pip install --python "$PY" --no-deps -e "$RDAGENT_SRC"

# ---------------------------------------------------------------- 5. smoke test
echo "== smoke test"
PYTHONPATH="$REPO_ROOT/rdagent/src:$REPO_ROOT/src" "$PY" - <<'PY'
import rdagent
from rdagent.app.qlib_rd_loop.factor import FactorRDLoop
import yuka_rdagent
from yuka_rdagent.config import load_config

cfg = load_config()
print("rdagent          :", rdagent.__file__)
print("yuka_rdagent     :", yuka_rdagent.__file__)
print("symbol / data    :", cfg["symbol"], cfg["data_root"])
PY

cat <<EOF

== done.

Next:
  export RDAGENT_DATA_ROOT=<dataset root>          # e.g. /home/da/桌面/iflow/yukaCTA/data
  bash $REPO_ROOT/rdagent/run_loop.sh --iterations 3

The run writes $REPO_ROOT/rdagent/runs/<timestamp>/iteration_<n>.json
EOF
