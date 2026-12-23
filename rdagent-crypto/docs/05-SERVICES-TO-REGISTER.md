# 05 · 服务清单：还需要你注册 / 购买什么

> 状态来自 2026-12-12 的实测（`scripts/verify_credentials.py`）。

## 结论先行

**研发阶段（当前：只做因子/模型研究与回测，不上线交易）——不需要再注册任何服务。**

RD-Agent 的 `fin_factor` / `fin_model` / `fin_quant` 三个场景做的是：
生成代码 → 在**本地 Qlib 数据**上回测 → 读回测结果 → 下一轮假设。
全程不访问交易所私有接口、不下单、不需要任何交易所密钥。

你手上的凭据已经覆盖全部依赖：

| 依赖 | 用谁 | 状态 |
|---|---|---|
| 主 Agent 模型 | MiniMax M3.1-Flash（你的 MiniMax plan） | ✅ 实测通 |
| 复核模型 | DeepSeek 官方 `deepseek-flash`（= V4.1 Flash） | ✅ 实测通 |
| Embedding | Google AI Studio `gemini-embedding-001` | ✅ 实测通 |
| 历史行情（主） | CryptoHFTData 免费档（含 HIP-3 `XYZ:*`） | ✅ 实测通 |
| 历史行情（辅） | Binance 公开归档 / OKX 公开行情 / Hyperliquid 公开 info | ✅ 免密钥 |
| 运行环境 | conda + RD-Agent（`scripts/bootstrap.sh`） | 待执行 |
| TradFi 参考价 | Alpaca Basic 免费档（可选） | ✅ 实测通：日线回溯到 2016、`feed=sip` 全市场量、加密历史免鉴权 |
| 链上数据 | Etherscan V2（可选） | ✅ 实测通 |

## A. 现在唯一要做的（不是注册，是执行）

```bash
cd /home/da/桌面/iflow/yukaCTA/rdagent-crypto
bash scripts/bootstrap.sh          # 装 conda + RD-Agent + qlib 环境
bash scripts/env.sh python scripts/doctor.py --llm
bash scripts/env.sh rdagent health_check --no-check-env
```

## B. 建议（按需要，不急）

| 服务 | 用途 | 价格 | 什么时候值得买 |
|---|---|---|---|
| **Tardis.dev** | 更长历史（2025 前）+ 更多交易所 + 分钟级聚合 | 有免费额度，付费按量 | 你要回测 2023–2024 的加密段，或 CHD 缺某个交易所 |
| **Kaiko** | 机构级 tick/orderbook、衍生品定价 | 年费（贵） | 需要稳定 SLA、要做盘口级研究或对外交付 |
| **Amberdata** | 衍生品历史 + 期权 | 年费 | 要期权/期货跨期数据 |
| **Dune / Flipside** | HIP-3 链上持仓、清算、RWA 流向 | 免费额度 + 付费 | 要做链上持仓因子 |
| **CryptoPanic / Santiment** | 新闻与社媒情绪 | 免费档 / 月费 | 做情绪因子（RD-Agent 很吃这类可解释的新假设） |
| **rwa.xyz / DefiLlama** | RWA 规模、桥接资金 | 免费 | RWA 叙事因子的宏观输入 |
| **Hypurrscan** | HIP-3 链上持仓与 OI | 免费 | 校验 Hyperliquid 侧持仓数据 |

## C. 可以不用买

| 服务 | 原因 |
|---|---|
| 阿里云百炼 | 订阅已到期；DeepSeek 官方覆盖同样的 V4.1 Flash，已实测可用 |
| 硅基流动 | Gemini 已顶掉 embedding（OpenAI 兼容端点，实测出向量） |
| Tardis.dev（若不需要 2025 前历史） | CHD 免费档 2025-06-28 起已覆盖 HIP-3 TradFi 永续，够跑一整轮研究 |

## D. 一句话

**研发阶段：零新增注册、零新增付费、零交易所密钥。**
把 `scripts/bootstrap.sh` 跑起来，用 `docs/04-RUNBOOK.md` 的日循环跑
因子挖掘 → 模型演进 → DeepSeek 复核 → 归因。
