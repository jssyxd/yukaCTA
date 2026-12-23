# 凭据实测状态表

**探测时间**：2026-12-12　**方式**：每个凭据只发 1 个最小 HTTP 请求（不写文件、不下单）
**复现**：`bash scripts/env.sh python scripts/verify_credentials.py`

> 只列与本项目（研究：因子/模型/回测/复核 + 数据）相关的服务。
> 结论只认探测结果：✅ = 这次真的通了，❌ = 这次真的没过。
> 密钥内容一律不落本文档。

## 一、研究链路必需（全部已通）

| 服务 | 凭据 | 结果 | 探测证据 |
|---|---|---|---|
| MiniMax（主 Agent） | `OPENAI_API_KEY` | ✅ | `POST /v1/chat/completions` 200；json_object / json_schema 均 200；模型 `MiniMax-M3.1-Flash` |
| MiniMax M4（复核备选） | 同上 key | ✅ | 200，json_schema 严格生效、无 `<think>` 泄漏 |
| DeepSeek 官方（复核） | `DEEPSEEK_API_KEY` | ✅ | `/models` 200 → `deepseek-flash` = **DeepSeek-V4.1-Flash**，1M 上下文；chat 200、json_schema 200。两把 key 都通 |
| Gemini embedding | `LITELLM_PROXY_API_KEY` | ✅ | `gemini-embedding-001` → 200，返回向量（OpenAI 兼容端点） |
| CryptoHFTData（主数据源） | `CRYPTOHFTDATA_API_KEY` | ✅ | `/v1/status` 200；带 key 与不带 key 都 200（key 只用于去限流 + 开 S3） |
| Binance 公开归档 | 免密钥 | ✅ | `data.binance.vision` 月度 zip 200 |
| OKX 公开行情 | 免密钥 | ✅ | `/api/v5/market/candles` 200 |
| Hyperliquid / HIP-3 | 公开接口 | ✅ | `POST /info {"type":"perpDexs"}` 200 → 10 个 dex；`{"type":"meta","dex":"xyz"}` 200 → 149 资产 |
| Alpaca TradFi 参考行情 | `ALPACA_API_*` | ✅ | `/v2/stocks/AAPL/bars` 200，真实日线（2016 年起）+ `feed=sip` 全市场成交量；`/v1beta1/news`、`/v1beta1/screener`、`/v1beta1/corporate-actions` 均 200；加密端点免鉴权。边界：15 分钟内无数据，calendar/options/auctions 不可用 |
| Etherscan V2 | `ETHERSCAN_API_KEY` | ✅ | V2 端点 200（V1 已废弃） |

## 二、备用与周边（可用）

| 服务 | 凭据 | 结果 | 备注 |
|---|---|---|---|
| OpenRouter | `OPENROUTER_API_KEY` | ✅ | `/models` 200；也能做 embedding（`openai/text-embedding-3-small` 实测 200） |
| xAI grok | `XAI_API_KEY` | ✅ | `/v1/models` 200（grok-4.20-*） |
| Cerebras | `CEREBRAS_API_KEY` | ✅ | `/v1/models` 200；无 embedding 端点（404） |
| NVIDIA NIM | `NVIDIA_API_KEY` | ✅ | `/v1/models` 200；`nvidia/nv-embedqa-e5-v5` 已 EOL（410） |
| xiaomi mimo | `MIMO_API_KEY` | ✅ | `/v1/models` 200；无 `/embeddings`（404） |
| Exa | `EXA_API_KEY` | ✅ | `POST /search` 200 |
| GitHub PAT | `GITHUB_TOKEN` | ✅ | `/user` 200，login=jssyxd |
| Kaggle | `KAGGLE_TOKEN` | ✅ | `/api/v1/competitions/list` 200 |
| Supabase / Render / YouTube | 各自 key | ✅ | 三个接口都 200 |

## 三、已失效（别再配，省得重测）

| 服务 | 结果 | 证据 |
|---|---|---|
| 阿里云百炼 Token Plan | ❌ | 订阅到期，Token Plan 停用 → 已由 DeepSeek 官方 API 替代 |
| SiliconFlow | ❌ | 无本机 key；需要时再注册（RD-Agent 官方文档推荐 BAAI/bge-m3） |
| Groq | ❌ | `401 invalid_api_key` |
| HuggingFace token | ❌ | `401 User Access Token "opclown1" is expired` |
| deepseek polyhermes 两个 key | ❌ | 端点未知；相关域名在本机被解析到 198.18.0.x（DNS sinkhole），TLS 直接 EOF |

## 四、结论

研究链路上的每一个依赖都已实测可用，**不需要新增注册、不需要新增付费**。
本包不含任何交易所私有凭据，也不含任何下单通道。
