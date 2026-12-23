#!/usr/bin/env bash
# ==============================================================================
# WSL 内一键安装：conda + RD-Agent + Qlib 构建环境
#
#   bash scripts/bootstrap.sh
#
# 为什么必须装 conda：RD-Agent 用 `conda run -n rdagent4qlib qrun conf.yaml`
# 跑 Qlib 回测（MODEL_CoSTEER_ENV_TYPE=conda，默认值）。没有 conda 时它会
# 静默跳过环境准备，回测直接失败。
# ==============================================================================
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# 默认取脚本自身所在目录（代码根）。若 env 层已设置 RDAGENT_ROOT，则以它为准。
RDAGENT_ROOT="${RDAGENT_ROOT:-$ROOT}"
# 运行时目录一律放在本机 ext4 上：网络盘上读 parquet/bin 会慢一个数量级。
RDAGENT_WORK="${RDAGENT_WORK:-$HOME/rdagent-work}"
RDAGENT_LOG="${RDAGENT_LOG:-$RDAGENT_WORK/logs}"
RDAGENT_CACHE="${RDAGENT_CACHE:-$RDAGENT_WORK/cache}"
QLIB_PIN="2fb9380b342556ddb50a4b24e4fe8655d548b2b8"   # 与 RD-Agent 内置版本一致

log() { printf '\n\033[1;36m==> %s\033[0m\n' "$*"; }

# --- 1. conda ---------------------------------------------------------------
if ! command -v conda >/dev/null 2>&1; then
  log "未检测到 conda，安装 Miniconda 到 \$HOME/miniconda3"
  curl -fsSL https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -o /tmp/miniconda.sh
  bash /tmp/miniconda.sh -b -p "$HOME/miniconda3"
  echo 'source $HOME/miniconda3/etc/profile.d/conda.sh' >> "$HOME/.bashrc"
  # shellcheck disable=SC1091
  source "$HOME/miniconda3/etc/profile.d/conda.sh"
  conda init bash
fi
conda --version

# --- 2. RD-Agent 主环境 ------------------------------------------------------
if ! conda env list | grep -qE '^rdagent\s'; then
  log "创建 conda 环境 rdagent (python 3.10)"
  conda create -y -n rdagent python=3.10
fi
conda run -n rdagent python -m pip install -U pip setuptools wheel
log "安装 rdagent + 数据栈"
conda run -n rdagent python -m pip install rdagent cryptohftdata pyarrow pandas numpy scipy scikit-learn

# --- 3. Qlib 构建/回测环境（RD-Agent 期望的名字）----------------------------
if ! conda env list | grep -qE '^rdagent4qlib\s'; then
  log "创建 conda 环境 rdagent4qlib (python 3.10) —— RD-Agent 回测就跑在这里"
  conda create -y -n rdagent4qlib python=3.10
  conda run -n rdagent4qlib python -m pip install -U pip cython
  conda run -n rdagent4qlib python -m pip install "git+https://github.com/microsoft/qlib.git@${QLIB_PIN}"
  conda run -n rdagent4qlib python -m pip install catboost xgboost tables torch fire
fi

# --- 4. 目录 ----------------------------------------------------------------
# 运行时目录全部在 ext4 上；仓库（代码根）只读，不写入。
mkdir -p "$RDAGENT_WORK"/{git_ignore_folder,chd_data,tools}
mkdir -p "$RDAGENT_LOG" "$RDAGENT_CACHE"
mkdir -p "$HOME/.qlib/qlib_data"

# --- 5. qlib 的 dump_bin.py（生成二进制库用，wheel 里不带）--------------------
# 放在运行时目录而不是代码根：它是下载来的构建工具，不该污染仓库。
DUMP_BIN="$RDAGENT_WORK/tools/dump_bin.py"
if [ ! -f "$DUMP_BIN" ]; then
  log "下载 qlib dump_bin.py（pinned ${QLIB_PIN:0:8}）"
  curl -fsSL "https://raw.githubusercontent.com/microsoft/qlib/${QLIB_PIN}/scripts/dump_bin.py" -o "$DUMP_BIN"
fi

# --- 6. 自检 ----------------------------------------------------------------
log "自检"
conda run -n rdagent python -c "import rdagent, litellm; print('rdagent ok, litellm', litellm.__version__)"
conda run -n rdagent python -c "import cryptohftdata; print('cryptohftdata ok')"

cat <<'EOF'

下一步：
  1) cp env/90-local.env.example env/90-local.env && 填 MiniMax key / CHD key / embedding key
  2) bash scripts/env.sh python scripts/doctor.py --llm
  3) bash scripts/env.sh rdagent health_check --no-check-env
  4) bash scripts/env.sh python scripts/build_qlib_crypto.py --api --symbols XYZ:AAPL,BTCUSDT --start 2025-07-01 --end 2025-08-01
EOF
