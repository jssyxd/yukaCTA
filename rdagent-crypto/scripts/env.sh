#!/usr/bin/env bash
# ==============================================================================
# 分层 env 加载器（bash / WSL / Git Bash）
#
#   bash scripts/env.sh                     打印合并后的环境（密钥已脱敏）
#   bash scripts/env.sh <cmd> [args...]     在合并后的环境里执行命令
#
# 加载顺序： env/0*.env（编号序）→ env/90-local.env（本机覆盖，最后）
# RD-Agent 自己的 load_dotenv(".env") 不会覆盖已存在的环境变量，所以这里赢。
# ==============================================================================
set -eo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

_load_env() {
  local f
  set +u
  for f in "$ROOT"/env/[0-8]*.env; do
    [ -e "$f" ] || continue
    set -a; . "$f"; set +a
  done
  if [ -f "$ROOT/env/90-local.env" ]; then
    set -a; . "$ROOT/env/90-local.env"; set +a
  fi
  set -u
}

_load_env

if [ "$#" -eq 0 ]; then
  # 打印时脱敏（含 passphrase / api key / token / 私钥）
  env | grep -vE '(_KEY|_SECRET|_TOKEN|_PASSWORD|_PASSPHRASE|PRIVATE_KEY|_CREDENTIALS?)=' | sort
  exit 0
fi

exec "$@"
