# 01 · 安装（Linux + conda + RD-Agent）

## 0. 本机现状（2026-12-13 实测）

| 项 | 状态 | 处理 |
|---|---|---|
| Linux (Ubuntu 24.04) | ✅ | **RD-Agent 装在这里**（官方只支持 Linux） |
| 代码位置 | CIFS 网络盘 `//192.168.1.6/iflow` | 只放代码/env/configs；**不支持 symlink**，读写慢 |
| 运行时目录 | 本机 ext4 (`/dev/sda2`) | WORK/LOG/CACHE/parquet 一律放这里 |
| Docker | ❌ 未安装 | 不装也能跑：默认 `MODEL_CoSTEER_ENV_TYPE=conda` |
| conda | ❌ 未安装 | **必须装**：RD-Agent 用 `conda run -n rdagent4qlib qrun conf.yaml` 跑回测 |
| Python 3.13（项目 venv） | ✅ | **不用于 RD-Agent**（要求 3.10/3.11） |
| Git / uv / node | ✅ | 仅用于辅助 |

## 1. 为什么必须用 Linux + conda

RD-Agent 的 README 第一句就是 "RD-Agent currently only supports Linux"。
原生装会卡在：conda 环境创建、Qlib 的 `qrun`、以及因子代码执行环境。
**唯一正确做法**：Linux 里跑，由 `conda` 提供 `rdagent` / `rdagent4qlib` 两个隔离环境。

## 2. 一键安装

在 WSL 里（Windows 终端执行 `wsl -d Ubuntu-24.04`）：

```bash
cd /home/da/桌面/iflow/yukaCTA/rdagent-crypto
bash scripts/bootstrap.sh
```

脚本会依次做：

1. 检测 conda；没有就装 Miniconda 到 `~/miniconda3` 并写进 `.bashrc`；
2. 建 conda 环境 `rdagent`（python 3.10），装 `rdagent` + `cryptohftdata` + `pyarrow/pandas/numpy/scipy/scikit-learn`；
3. 建 conda 环境 `rdagent4qlib`（python 3.10），装 **qlib（pinned 到 RD-Agent 用的那个 commit）** + `catboost xgboost tables torch fire`；
4. 建目录 `~/rdagent-crypto/{logs,cache,git_ignore_folder,tools}`、`~/.qlib/qlib_data`；
5. 下载 `qlib/scripts/dump_bin.py`（构建 Qlib 二进制库用，wheel 里不带）；
6. 自检导入。

> `rdagent4qlib` 这个名字不能改：RD-Agent 的 `QlibCondaConf.conda_env_name` 默认就是它，
> 它会自动检测到已存在就跳过重建。

## 3. 目录规划（重要）

| 放哪 | 内容 | 为什么 |
|---|---|---|
| `/home/da/桌面/iflow/yukaCTA/rdagent-crypto` | 代码、env、configs、docs | 在仓库里，随仓库一起版本化 |
| `/home/da/rdagent-work/git_ignore_folder` | 因子/模型代码、实验产物 | 排除在版本库外；本机 ext4 |
| `/home/da/rdagent-work/cache` | prompt cache | 同上 |
| `/home/da/rdagent-work/logs` | 运行日志 | 同上 |
| `~/.qlib/qlib_data/crypto_hft` | Qlib 二进制库 | 网络盘上读 parquet/bin 会慢一个数量级 |
| `/home/da/rdagent-work/chd_data` | CryptoHFTData 下载的 parquet | 同上（单个 orderbook 文件 500MB+） |

> **本机布局**：仓库在 CIFS 网络盘 `//192.168.1.6/iflow` 上（`/home/da/桌面/iflow/...`），
> 该挂载**不支持 symlink**，读写也慢；而 `/home/da` 与 `/tmp` 是本机 ext4 (`/dev/sda2`)。
> 所以代码留在网络盘（方便编辑），而 WORK/LOG/CACHE 全部指向本机 ext4。

`env/00-common.env` 里 `RDAGENT_ROOT` / `RDAGENT_WORK` / `RDAGENT_LOG` / `RDAGENT_CACHE`
就是这条规则的单点开关。

## 4. 填密钥

```bash
cp env/90-local.env.example env/90-local.env
$EDITOR env/90-local.env
```

本机已经实测过的 key 已经写进 `env/90-local.env`（该文件在 `.gitignore` 里）。

**研发阶段不需要任何交易所密钥**：因子挖掘、模型演进、回测、复核门禁都只读本地
Qlib 数据与公开行情接口。整个包里也不含任何下单通道。

## 5. 体检

```bash
bash scripts/env.sh python scripts/doctor.py --llm     # 变量 + 端点 + 真发一次模型请求
bash scripts/env.sh python scripts/verify_credentials.py  # 凭据最小探测
```

`doctor.py` 全绿 → 再进下一步。

## 6. RD-Agent 自检

```bash
bash scripts/env.sh rdagent health_check --no-check-env
```

`--no-check-env` 是因为本机没有 Docker；健康检查里的 Docker 探测对本方案无意义。

## 7. 可选：改成 Docker 模式

若以后想让因子代码跑在容器里：

```bash
# WSL 内装 Docker Engine（无需 Docker Desktop GUI）
sudo apt-get install -y docker.io && sudo usermod -aG docker $USER
# 然后在 env/00-common.env 里：
# MODEL_CoSTEER_ENV_TYPE=docker
```

代价：每个实验多一层容器启动开销；收益：与本机 Python 环境彻底隔离。

## 8. 常见坑

| 现象 | 原因 | 处理 |
|---|---|---|
| `rdagent: command not found` | 没激活 conda 环境 | `conda activate rdagent` |
| 回测报 `qrun: command not found` | `rdagent4qlib` 没建好 | 重跑 `bootstrap.sh`，或看 RD-Agent 日志里 "Failed to prepare conda env" |
| 因子代码生成后不执行 | `FACTOR_CoSTEER_*` 路径不存在 | 先 `mkdir -p` 脚本里写的目录 |
| 嵌入模型 404 | `EMBEDDING_MODEL` 少了 `litellm_proxy/` 前缀 | 见 `env/12-llm-embedding.env` |
| `.env` 改了没生效 | RD-Agent 的 `load_dotenv(".env")` 只读 CWD 的单个文件 | 一律用 `bash scripts/env.sh <cmd>` 启动 |
