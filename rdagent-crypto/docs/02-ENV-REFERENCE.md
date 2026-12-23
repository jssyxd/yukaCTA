# 02 · 环境变量手册

加载顺序：`env/0*.env`（编号序）→ `env/90-local.env`（最后，可覆盖任何值）。
用 `bash scripts/env.sh <cmd>` 或 `.\scripts\env.ps1 <cmd>` 启动即可，无需手动 export。

## LLM 层

### env/10-llm-primary.env —— 主 Agent

| 变量 | 必填 | 当前值 | 说明 |
|---|---|---|---|
| `CHAT_MODEL` | ✅ | `openai/MiniMax-M3.1-Flash` | LiteLLM 模型串；`openai/` 前缀 = 走任意 OpenAI 兼容端点 |
| `OPENAI_API_BASE` | ✅ | `https://api.minimaxi.com/v1` | 实测 200 |
| `OPENAI_API_KEY` | ✅ | 本机已配 | MiniMax 开放平台 key（与 pi 的 minimax-cn 同一个） |
| `CHAT_TEMPERATURE` | ⬜ | `0.2` | 研究要可复现，别调高 |
| `CHAT_MAX_TOKENS` | ⬜ | `8192` | 因子代码生成较长，值别太小 |
| `CHAT_STREAM` | ⬜ | `False` | 关流式，结构化输出更稳 |
| `REASONING_THINK_RM` | ✅ | `True` | MiniMax 会返回 reasoning_content，开了才剥得干净 |
| `ENABLE_RESPONSE_SCHEMA` | ⬜ | `True` | MiniMax 实测支持 json_schema；报错就改 False |
| `MAX_RETRY` / `RETRY_WAIT_SECONDS` | ⬜ | `5` / `10` | 网络抖动容错 |

### env/11-llm-reviewer.env —— 复核/讨论

| 变量 | 必填 | 当前值 | 说明 |
|---|---|---|---|
| `REVIEW_MODEL` | ✅ | `deepseek-flash` | 官方返回的 id 就是它，`name` = **DeepSeek-V4.1-Flash**，1M 上下文 |
| `REVIEW_API_BASE` | ✅ | `https://api.deepseek.com` | DeepSeek 官方（百炼 Token Plan 已停用） |
| `REVIEW_API_KEY` | ⬜ | 回退 `DEEPSEEK_API_KEY` | 两个官方 key 实测都通 |
| `REVIEW_TEMPERATURE` / `REVIEW_MAX_TOKENS` / `REVIEW_TIMEOUT` | ⬜ | `0.1` / `8192` / `180` | 复核要稳、要慢一点也行 |

> 想改成 MiniMax-M4 复核：把这三行改成 `REVIEW_MODEL=MiniMax-M4` /
> `REVIEW_API_BASE=https://api.minimaxi.com/v1` / `REVIEW_API_KEY=`（留空回退主 key）。
> 注意 MiniMax-M3 会把 `<think>` 混进 content（实测），M4 与 M3.1-Flash 不会。

### env/12-llm-embedding.env —— 向量（RD-Agent 必需）

| 变量 | 必填 | 当前值 | 说明 |
|---|---|---|---|
| `EMBEDDING_MODEL` | ✅ | `litellm_proxy/gemini-embedding-001` | **必须带 `litellm_proxy/` 前缀**，否则 embedding 会误发到 chat 的 base |
| `LITELLM_PROXY_API_BASE` | ✅ | `https://generativelanguage.googleapis.com/v1beta/openai` | Gemini 的 OpenAI 兼容端点，实测 200 |
| `LITELLM_PROXY_API_KEY` | ✅ | 本机已配 | Google AI Studio key |
| `EMBEDDING_MAX_STR_NUM` / `EMBEDDING_MAX_LENGTH` | ⬜ | `50` / `8192` | 批量与截断长度 |

## 数据层

### env/20-data-cryptohftdata.env —— 主数据源

| 变量 | 必填 | 当前值 | 说明 |
|---|---|---|---|
| `CRYPTOHFTDATA_API_KEY` | ⬜ | 本机已配 | 无 key = 60 files/min 限流；有 key = 无限速 + S3 直连 |
| `CRYPTOHFTDATA_API_BASE` | ⬜ | `https://api.cryptohftdata.com` | 实测 `/v1/status` 200 |
| `CRYPTOHFTDATA_DATA_DIR` | ⬜ | `${RDAGENT_WORK}/chd_data` | parquet 落盘位置（放 WSL 本地盘） |
| `CRYPTOHFTDATA_EXCHANGE` | ⬜ | `hyperliquid_futures` | HIP-3 资产在这里（`XYZ:AAPL` 等 484 个符号） |
| `CRYPTOHFTDATA_DATASETS` | ⬜ | `trades,mark_price,open_interest` | hyperliquid 无 liquidations |
| `CHD_START_DATE` / `CHD_END_DATE` | ⬜ | `2025-07-01` / `2026-12-01` | CHD 历史从 2025 起 |
| `CHD_RATE_LIMIT` / `CHD_MAX_WORKERS` / `CHD_TIMEOUT` | ⬜ | `10` / `4` / `120` | 别把免费档打爆 |

### env/21~23-data-*.env —— 辅助源

| 变量 | 说明 |
|---|---|
| `BINANCE_BULK_BASE` | `https://data.binance.vision`（月度 zip，实测 200） |
| `BINANCE_BULK_LISTING` | S3 XML 目录列表，用来枚举可用月份 |
| `BINANCE_REST_BASE` / `BINANCE_WS_BASE` | 回补与实时校验用（公开接口，免密钥） |
| `OKX_REST_BASE` / `OKX_WS_BASE` | 实测 candles 200 |
| `OKX_HISTORY_DOWNLOAD_URL` | 官方批量下载页（无稳定公开直链） |
| `HYPERLIQUID_INFO_URL` / `HYPERLIQUID_WS_URL` | `POST /info` 拿 dex/行情/资金费 |
| `HYPERLIQUID_PRIMARY_DEX` | `xyz`（149 个 TradFi/RWA 永续） |
| `HYPERLIQUID_DEXES` | 全部 10 个 dex 的名单 |
| `HL_ARCHIVE_DIR` | Hyperliquid 没有历史批量下载，必须自己抓 |

### env/24-data-alpaca.env —— TradFi 现货参考

| 变量 | 必填 | 当前值 | 说明 |
|---|---|---|---|
| `ALPACA_API_KEY` / `ALPACA_API_SECRET` | ✅ | 本机已配 | Trading API Basic 免费档；历史加密数据免鉴权 |
| `ALPACA_DATA_BASE` | ⬜ | `https://data.alpaca.markets` | **不是** `api.alpaca.markets`（后者很多行情端点 404） |
| `ALPACA_FEED` | ⬜ | `sip` | `sip`=全市场成交量（CTA+UTP），`iex`=仅 IEX |
| `ALPACA_TIMEFRAME` | ⬜ | `1Day` | 也支持 1Min / 1Hour |
| `ALPACA_ADJUSTMENT` | ⬜ | `raw` | `raw` / `split` / `dividend` |
| `ALPACA_HISTORY_START` | ⬜ | `2016-01-01` | 实测 Basic 档日线可回溯到 2016-01-04 |
| `ALPACA_SYMBOL_MAP` | ⬜ | 26 条映射 | `XYZ:AAPL=AAPL` 形式；商品/外汇用 ETF 代理（GLD/BNO/CPER/EUSA/SPY/QQQ/TLT/IWM） |
| `ALPACA_REFERENCE_DIR` / `ALPACA_REFERENCE_QLIB_DIR` | ⬜ | WSL 本地盘 | 落地位置 |

已知边界（实测）：15 分钟内的数据取不到；交易日历、期权、竞价、固定收益端点不可用。
要全市场实时 + 期权 OPRA → Algo Trader Plus $99/月。

## 运行时（RD-Agent 场景参数）

| 变量前缀 | 作用 | 关键项 |
|---|---|---|
| `QLIB_FACTOR_*` | 因子场景 | `EVOLVING_N`、`TRAIN_START/END`、`VALID_START/END`、`TEST_START/END` |
| `QLIB_MODEL_*` | 模型场景 | 同上 |
| `QLIB_QUANT_*` | 联合优化场景 | 同上 + `ACTION_SELECTION`（bandit/llm/random） |
| `FACTOR_CoSTEER_*` | 因子代码执行 | `DATA_FOLDER`、`FILE_BASED_EXECUTION_TIMEOUT`、`SELECT_METHOD`、`CODER_USE_CACHE` |
| `MODEL_CoSTEER_*` | 模型代码执行 | `ENV_TYPE`（conda/docker）、`DATA_FOLDER` |
| `QLIB_DATA_ROOT` / `QLIB_CRYPTO_DATA` | 数据位置 | `~/.qlib/qlib_data/crypto_hft` |
| `PROMPT_CACHE_PATH` / `USE_CHAT_CACHE` | 缓存 | 省钱加速 |

时间切分默认（加密数据 2025-07 起）：
train `2025-07-01~2026-03-31` → valid `2026-04-01~2026-06-30` → test `2026-07-01~2026-11-30`。

## 一句话速查

| 我要…… | 改哪里 |
|---|---|
| 换主模型 | `env/10-llm-primary.env` 的 `CHAT_MODEL` + `OPENAI_API_BASE` |
| 换复核模型 | `env/11-llm-reviewer.env` 的 `REVIEW_MODEL` + `REVIEW_API_BASE` |
| 换 embedding | `env/12-llm-embedding.env`（保留 `litellm_proxy/` 前缀） |
| 换数据供应商 | `env/2*.env` + `scripts/build_qlib_crypto.py` 的取数段 |
| 改标的池/风控 | `configs/crypto/*.yaml` |
| 加本机私有密钥 | `env/90-local.env`（永不入库） |
