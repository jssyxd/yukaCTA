# RD-Agent × Crypto / RWA-HIP3 低耦合部署包

在本机（Linux；代码在 CIFS 网络盘 `//192.168.1.6/iflow` 上，运行时目录在本机 ext4）
部署 RD-Agent 量化研究工作流，
主模型 **MiniMax M3.1-Flash**，复核模型 **DeepSeek V4.1 Flash**（官方 API `deepseek-flash`），
embedding 用 **Gemini gemini-embedding-001**；全部已用最小请求实测通过。
数据以 **CryptoHFTData 免费档** 为主，Binance / OKX / Hyperliquid 官方源为辅。

## 为什么是"低耦合"

RD-Agent **一行代码都不改、不 fork、不打补丁**。全部耦合收敛到三个接缝：

| 接缝 | 机制 | 换一个东西要动什么 |
|---|---|---|
| 模型 | 环境变量（LiteLLM 约定） | 只改 `env/1*.env` 一个文件 |
| 数据 | Qlib 数据目录 + csv→bin | 只改 `env/2*.env` + 跑一次 build 脚本 |
| 执行 | 交易所 REST/WS 端点 | 只改 `env/3*.env` |

RD-Agent 官方只认 `CHAT_MODEL` / `EMBEDDING_MODEL` / `OPENAI_API_BASE` 这类变量，
所以"换模型"永远是改 env，不会牵动代码。分层 env 由 `scripts/env.sh`（或 `env.ps1`）
按编号顺序 source 进进程环境；RD-Agent 自己的 `load_dotenv(".env")` 不会覆盖已存在的
环境变量，所以我们的分层值优先。

## 目录

```
rdagent-crypto/
├── env/                     # 分层环境变量（唯一需要你填密钥的地方）
│   ├── 00-common.env        #   运行时：路径 / RD-Agent 场景切分
│   ├── 10-llm-primary.env   #   主 Agent：MiniMax M3.1-Flash
│   ├── 11-llm-reviewer.env  #   复核：DeepSeek 官方 deepseek-flash（= V4.1 Flash）
│   ├── 12-llm-embedding.env #   向量：Gemini gemini-embedding-001
│   ├── 20-data-cryptohftdata.env
│   ├── 21-data-binance.env
│   ├── 22-data-okx.env
│   ├── 23-data-hyperliquid.env
│   ├── 24-data-alpaca.env
│   └── 90-local.env.example #   本机私有覆盖（复制成 90-local.env，不入库）
├── scripts/
│   ├── env.sh / env.ps1     #   分层 env 加载器
│   ├── bootstrap.sh         #   WSL 内一键安装
│   ├── doctor.py            #   全链路体检（变量 + 端点 + 模型）
│   ├── build_qlib_crypto.py #   CryptoHFTData parquet → Qlib binary
│   ├── pull_alpaca_reference.py # Alpaca 现货日线 → 同目录 CSV（基差因子底座）
│   ├── selftest.py          #   数据聚合逻辑自检
│   ├── verify_credentials.py#  凭据最小探测台
│   └── review_gate.py       #   复核门禁（DeepSeek 结构化打分）
├── configs/crypto/          #   标的池 / 风控 / 成本参数
├── docs/                    #   安装、变量手册、数据链路、日常流程、服务清单
└── .gitignore
```

## 5 分钟跑通（Linux 内）

```bash
cd /home/da/桌面/iflow/yukaCTA/rdagent-crypto
cp env/90-local.env.example env/90-local.env      # 填密钥
bash scripts/bootstrap.sh                          # 装 conda + rdagent + qlib
bash scripts/env.sh python scripts/doctor.py       # 体检：变量/端点/模型
bash scripts/env.sh python scripts/build_qlib_crypto.py --help
```

> `env/90-local.env` 是**本机私有覆盖**，已被 `.gitignore` 排除，不会入库。
> 密钥只写这一个文件；`env/[0-8]*.env` 是可入库的模板与开关。

## 与教程（chcc.blog 第四章）的差异校准

教程里的示例是**示意代码**，不是上游 RD-Agent 的真实接口。按上游 `microsoft/RD-Agent`
（PyPI `rdagent` 1.0.0，2026-12 拉取）核对后，真实用法是：

| 教程写法 | 上游真实写法 |
|---|---|
| `rdagent fin_factor --config factor_mining_config.yaml` | `rdagent fin_factor [path] --step-n --loop-n --all-duration`；**没有 `--config`**，场景参数走环境变量（`QLIB_FACTOR_*` / `FACTOR_CoSTEER_*` / `MODEL_CoSTEER_*`） |
| yaml 里写 `llm.chat_model` + `api_key` | `CHAT_MODEL` / `EMBEDDING_MODEL` / `OPENAI_API_BASE` / `OPENAI_API_KEY`（LiteLLM 约定） |
| `pip install rdagent` + `conda create -n rdagent python=3.10` | 正确；且**必须装 conda**：RD-Agent 用 `conda run -n rdagent4qlib qrun conf.yaml` 跑 Qlib 回测（`MODEL_CoSTEER_ENV_TYPE=conda`），没有 conda 会静默失败 |
| 中证800 / yfinance / tushare | 换成加密：`provider_uri` 指向自建 Qlib 库，标的池换成 HIP-3 `XYZ:AAPL` 一类 |

教程里的因子工程/风控/回测/归因 Python 类写得不错，可以直接复用；**要替换的只有数据层
和标的池**，见 `docs/03-DATA-PIPELINE.md`。

## 关键事实（均已对线上接口实测）

- MiniMax OpenAI 兼容端点 `https://api.minimaxi.com/v1` + `MiniMax-M3.1-Flash`：
  `/v1/models`、`/v1/chat/completions`、json_object、json_schema 全部 200。
- MiniMax **没有** OpenAI 兼容的 embedding（`/v1/embeddings` 报 `missing required parameter: texts`），
  所以 embedding 必须另配一家（默认 Gemini gemini-embedding-001，OpenAI 兼容）。
### 模型分工（已实测）

- 主模型 `MiniMax-M3.1-Flash`：`/v1/chat/completions` + json_schema 全部 200，$0.1494/$0.5976 每 M token。
- 复核模型 `deepseek-flash`（DeepSeek 官方）：官方返回 name = **DeepSeek-V4.1-Flash**，1M 上下文，
  json_schema 严格生效；官方两把 key 都实测可用。
- embedding `gemini-embedding-001`（Google AI Studio，OpenAI 兼容端点）：实测出向量，
  **不需要再注册硅基流动**。
- `MiniMax-M3` 会把 `<think>…</think>` 混进 content（实测），若拿它当复核模型
  必须保留 `REASONING_THINK_RM=True`，否则结构化 JSON 解析会失败。
- 原计划的阿里云百炼 Token Plan 已随订阅到期停用 → 改用 DeepSeek **官方** API，
  同样是 V4.1 Flash；换供应商只需改 `env/11-llm-reviewer.env` 一个文件。
- CryptoHFTData `hyperliquid_futures` **已覆盖 HIP-3**：`/v1/symbols` 实测 484 个符号，
  含 `XYZ:AAPL`、`CASH:AMZN`、`FLX:COIN` 这类 `{dex}:{coin}` 命名。
- Alpaca Market Data API（免费 Basic 档实测）：股票日线**可回溯到 2016-01-04**，
  `feed=sip` 给全市场成交量（同日 AAPL：iex 197 万股 vs sip 6497 万股），
  逐笔/报价/快照/新闻/公司行动/股票筛选都可用，**加密历史数据免鉴权**；
  但 15 分钟内的数据取不到，交易日历/期权/竞价端点 404。
  → 用来把 `XYZ:AAPL` 永续和真股票 AAPL 放在同一张日历上，做基差因子。
- Hyperliquid HIP-3 资产 id = `100000 + perp_dex_index * 10000 + index_in_meta`；
  主网当前 10 个 dex：`xyz(149) flx(15) vntl(15) hyna(24) km(22) cash(15) para(36) mkts(5) io(23) abcd(0)`。
- 本机现状：**无 Docker**（不影响，conda 模式即可）、**无 conda**（要装）、
  Linux 已就绪；代码在 CIFS 网络盘（不支持 symlink），运行时目录放本机 ext4；
  Python 3.13 是项目 venv 的版本，RD-Agent 另装 3.10/3.11 的 conda 环境。

## 需要你补办的服务

**研发阶段（只研究、不上线交易）不需要再注册任何服务，也不需要任何交易所密钥。**
RD-Agent 的因子/模型场景只读本地 Qlib 数据跑回测，不碰交易所私有接口。
LLM（MiniMax + DeepSeek 官方 + Gemini embedding）与数据（CryptoHFTData 免费档 +
Binance/OKX/Hyperliquid 公开数据 + Alpaca TradFi 参考行情）已全部实测打通。
服务清单见 `docs/05-SERVICES-TO-REGISTER.md`；
凭据实测结果见 `docs/06-CREDENTIAL-STATUS.md`。

## 风险提示

- HIP-3 各 dex 的**手续费由部署方在 0–300% 区间分成**，实际 taker 费率必须逐 dex 实测，
  不能沿用 Hyperliquid 主网的 0.045%；回测成本参数见 `configs/crypto/risk.yaml`。
- RD-Agent 会生成并执行 Python 代码（因子/模型实现）。默认在 conda 环境里跑，
  `MODEL_CoSTEER_ENV_TYPE=docker` 可换成容器隔离，但本机没有 Docker。
- 本包只做研究，不含任何下单通道，也不需要任何交易所凭据。
