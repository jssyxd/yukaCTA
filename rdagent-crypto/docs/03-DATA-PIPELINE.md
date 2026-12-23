# 03 · 数据链路：CryptoHFTData → 因子/特征 → Qlib → RD-Agent

## 全景

```
CryptoHFTData（免费档，小时级 parquet）
   ├── trades        ─┐
   ├── mark_price     ├─► 日线/特征聚合 ─► CSV ─► qlib dump_bin ─► ~/.qlib/qlib_data/crypto_hft
   ├── open_interest  │                                   │
   └── orderbook(L2)  ┘                                   ▼
                                              RD-Agent 因子/模型场景（provider_uri 指过去）
Binance 公开归档 / OKX / Hyperliquid  ─► 交叉校验（价格、成交、资金费对齐）
Alpaca 模拟盘 / Etherscan ────────────► TradFi 参考价与链上因子（外部数据）
```

## 1. 选型：为什么主数据源是 CryptoHFTData

实测（2026-12-12）它覆盖 14 个交易所，其中 `hyperliquid_futures` **已经包含 HIP-3**：

```
GET /v1/symbols?exchange=hyperliquid_futures&data_type=trades
→ count 484，含 XYZ:AAPL / XYZ:AMZN / CASH:AMZN / FLX:COIN / XYZ:BRENTOIL …
```

也就是说：**你要做的 RWA TradFi HIP-3 标的，和加密 perp 在同一个数据源里**，
schema 统一（13 个标准列），不用自己拼 Binance + Hyperliquid 两套口径。

| 数据类型 | 字段 | 用途 |
|---|---|---|
| `trades` | received_time(ns), event_time, trade_id, price, quantity, trade_time, is_buyer_maker, order_type | 日线、成交额、主动买卖比、大单冲击 |
| `mark_price` | mark_price, index_price, funding_rate, next_funding_time | 资金费因子、基差（TradFi 永续的 index vs 现货） |
| `open_interest` | sum_open_interest, sum_open_interest_value | 持仓量因子 |
| `orderbook` | 每档一行 + update id 序列 | 微观结构因子（不平衡、microprice、深度斜率）——**文件巨大**：BTCUSDT 单日 orderbook ≈ 556MB 压缩 parquet、1.5 亿行 |
| `liquidations` | side, price, average_price, quantity | 强平压力因子（**hyperliquid 无此类型**，binance/okx 有） |

尺寸参考（CHD 官方实测，BTCUSDT 单日）：trades 36.6MiB / orderbook 555.8MiB /
mark_price 2.3MiB / open_interest 51KiB / liquidations 127KiB。
→ **先用 trades + mark_price + open_interest 做日频因子**；orderbook 留给专门的微观结构课题，
   单独下载、单独落盘、只对少数标的做。

## 2. 下载

```bash
# CLI（SDK 自带，无需写代码）
uvx cryptohftdata bulk --exchange hyperliquid_futures --data-type trades \
  --symbols XYZ:AAPL XYZ:NVDA BTCUSDT --start 2025-07-01 --end 2026-12-01 \
  --dest ~/rdagent-crypto/chd_data
```

落盘布局（官方 hive 结构）：

```
<exchange>/<YYYY-MM-DD>/<HH>/<SYMBOL>_<datatype>.parquet
例：hyperliquid_futures/2026-09-02/12/BTCUSDT_orderbook.parquet
```

批量模式走 R2 S3 并发流式落盘，内存恒定；`_chd_bulk_manifest.jsonl` 记录断点续传。
重跑会跳过已下载文件。

## 3. 建 Qlib 二进制库（RD-Agent 的入口）

```bash
bash scripts/env.sh python scripts/build_qlib_crypto.py \
  --source ~/rdagent-crypto/chd_data \
  --out ~/.qlib/qlib_data/crypto_hft
```

脚本做三件事：

1. 扫 `*_trades.parquet` → 按 (symbol, day) 聚合成日线
   （`open=first, high=max, low=min, close=last, volume=sum(quantity), factor=1`）；
   价格/数量是**十进制字符串**，必须 `pd.to_numeric`；
2. 写 CSV 到 `~/rdagent-crypto/qlib_csv/<SYM>.csv`，列 `date,symbol,open,high,low,close,volume,factor`，
   同时产出 `symbol_map.csv`（`XYZ:AAPL` ↔ `XYZ_AAPL`；Qlib 标的代码不能带 `:`）；
3. 调 qlib 官方 `dump_bin.py dump_all` 生成 binary（`calendars/ features/ instruments/all.txt`）。

标的代码映射规则：`:` → `_`，全大写。`XYZ:AAPL` → `XYZ_AAPL`；`BTCUSDT` → `BTCUSDT`。

## 4. 让 RD-Agent 用上它

RD-Agent 的 Qlib 回测靠 `provider_uri` 定位数据。做法（不改 RD-Agent 源码）：

1. 把 Qlib 场景模板拷到本地工作目录：
   `FACTOR_CoSTEER_DATA_FOLDER` / `MODEL_CoSTEER_DATA_FOLDER` 下的 `factor_template`、`model_template`；
2. 在模板 `conf.yaml` 里改三处：
   ```yaml
   provider_uri: ~/.qlib/qlib_data/crypto_hft     # 原本是 cn_data
   market: crypto_hip3                            # 自定义市场名
   benchmark: XYZ_BTC                             # 基准（改成一个稳定标的）
   ```
3. 时间切分用 `env/00-common.env` 里的 `QLIB_FACTOR_*` 覆盖（不要留在 yaml 里写死日期）。

`market` 的定义在 `~/.qlib/qlib_data/crypto_hft/instruments/all.txt`：
每行 `<symbol>\t<start>\t<end>`，由 dump_bin 自动生成；要做子集就自己写一份 all.txt。

## 5. 交叉校验（三个辅助源干什么用）

| 源 | 用法 | 频率 |
|---|---|---|
| Binance 公开归档 | 拿官方月度 klines/aggTrades，与 CHD 同日同标的对比（容差 `BINANCE_CROSSCHECK_TOLERANCE_BPS=5`），确认 CHD 没缺小时 | 每周 |
| OKX `/api/v5/market/candles` | 与 CHD `okx_futures` 对齐价格/成交 | 每周 |
| Hyperliquid `/info` | `candleSnapshot`（含 `xyz:AAPL` 这种 HIP-3 标的）、`fundingHistory`、`l2Book`；**Hyperliquid 没有历史批量下载，必须自建归档**（`HL_ARCHIVE_DIR`） | 每日（盘中） |

三方对不上时，优先怀疑：时区（UTC）、资金费结算时刻、合约乘数（OKX 数量是张数，要乘 `ctVal`）、
以及"逐笔"与"聚合"的口径差异（OKX 2026-09 之前一笔成交是一行 taker 委托聚合，不是逐笔成交）。

## 6. TradFi 参考数据：Alpaca Market Data API

### 它提供什么（官方文档 + 本机实测）

`https://docs.alpaca.markets/us/docs/about-market-data-api`
两种接入形态：Trading API（个人/自建应用）与 Broker API（券商合作）。
数据源是 CTA（NYSE 管理的合并行情带）+ UTP（Nasdaq 合并行情带）→ 全市场成交量。

| 数据类别 | 端点 | 本机实测（Trading API Basic 免费档） |
|---|---|---|
| 股票 K 线 | `/v2/stocks/bars`、`/v2/stocks/{symbol}/bars` | ✅ 1Min / 1Hour / 1Day，**历史可回溯到 2016-01-04**（实测 AAPL 2016 首日日线） |
| 行情源 | `feed=iex` / `feed=sip` | ✅ 两者都通；`sip` 是全市场成交量（同一日 AAPL：iex 197 万股 vs sip 6497 万股）→ **用 sip** |
| 复权 | `adjustment=raw/split/dividend` | ✅ 三种都返回 |
| 逐笔成交 | `/v2/stocks/trades` | ✅ 含成交条件码与交易所标识 |
| 买卖价 | `/v2/stocks/quotes` | ✅ bid/ask 价量 |
| 快照 | `/v2/stocks/{symbol}/snapshot`、`/v2/stocks/snapshots` | ✅ 单标的与多标的；**全市场无参查询不支持**，必须给 symbols |
| 最新行情 | `/v2/stocks/quotes/latest`、`/trades/latest` | ✅ |
| 新闻 | `/v1beta1/news` | ✅ 真实标题与正文 |
| 股票筛选 | `/v1beta1/screener/stocks/most-actives` | ✅ |
| 公司行动 | `/v1beta1/corporate-actions` | ✅ 拆股/分红（types 只能取 forward_split/reverse_split/unit_split/stock_dividend/cash_dividend/spin_off/cash_merger/stock_merger/stock_and_cash_merger/redemption/name_change） |
| 加密 | `/v1beta3/crypto/us/{bars,quotes,orderbooks,snapshots}` | ✅ **历史数据免鉴权**；orderbook 也能取 |
| 交易日历 | `/v2/stocks/calendar` | ❌ 404 |
| 期权 | `/v2/options/contracts`、`/v1beta1/options/contracts` | ❌ 404（api 主机上 401 未授权） |
| 开盘/收盘竞价 | `/v2/stocks/auctions` | ❌ 403 Basic 档不允查近期 SIP 竞价 |
| 固定收益 | fixed income | ❌ 404 |

**Basic 档的关键限制（实测确认）**：*15 分钟内的数据取不到* ——
1Min bar 昨天能取，但请求最近 15 分钟窗口返回空 `bars`。
历史（日线及以上）反而不受限，可回溯到 2016 年。

想要全市场实时 + 期权 OPRA + 无限历史调用 → **Algo Trader Plus $99/月**。
本阶段（研究）不需要，Basic 够用。

### 在研究里怎么用

HIP-3 的 `XYZ:AAPL` 是把美股 AAPL 做成了永续。它的因子有三类来源：

1. **永续自身的交易行为**（CryptoHFTData）：成交、盘口、资金费、持仓量；
2. **真股票的现货价格**（Alpaca）：判断永续是溢价还是折价 → 基差因子；
3. **两者之差**（最有价值）：基差 = 永续隐含收益率 − 现货收益，
   配合资金费就能拆出"永续定价偏离"因子。

落地方式（脚本已写好）：

```bash
# 拉现货日线（默认用 ALPACA_SYMBOL_MAP 里的全部映射）
bash scripts/env.sh python scripts/pull_alpaca_reference.py

# 与 CHD 的永续日线一起 dump 成同一个 Qlib 库
bash scripts/env.sh python scripts/build_qlib_crypto.py \
  --source ~/rdagent-crypto/chd_data --out ~/.qlib/qlib_data/crypto_hft
```

产物落在同一个 CSV 目录 → 同一个 Qlib 库、同一张日历上同时有：

| qlib 标的 | 来源 |
|---|---|
| `XYZ_AAPL` | CryptoHFTData 的 HIP-3 永续 |
| `AAPL` | Alpaca 的真股票（`feed=sip` 全市场量） |

映射表在 `env/24-data-alpaca.env` 的 `ALPACA_SYMBOL_MAP`（含商品/外汇代理：
`XYZ:GOLD→GLD`、`XYZ:BRENTOIL→BNO`、`XYZ:COPPER→CPER`、`XYZ:EUR→EUSA`、
`XYZ:USA500→SPY`、`XYZ:USTECH→QQQ`、`XYZ:USBOND→TLT`、`XYZ:SMALL2000→IWM`），
实测过一遍并写进 `qlib_csv/alpaca_symbol_map.csv`。

### 其余 TradFi / 链上补充

| 数据 | 工具 | 状态 |
|---|---|---|
| 链上数据（RWA 持仓、流动性、桥接量） | Etherscan V2（`ETHERSCAN_API_KEY`，实测 200）；更大的要 Dune | 可用 |
| RWA 市场规模 | rwa.xyz / DefiLlama 免费 API | 可用 |
| 新闻/情绪 | Alpaca `/v1beta1/news` 已能取美股新闻（免费档）；加密情绪要 CryptoPanic/Santiment（付费） | 部分可用 |

## 7. 增量更新

```bash
# 每天：只下前一天
uvx cryptohftdata bulk --exchange hyperliquid_futures --data-type trades \
  --symbols <你的标的池> --start $(date -d yesterday +%F) --end $(date +%F) \
  --dest ~/rdagent-crypto/chd_data

# 重建 Qlib 库（dump_bin 全量重跑即可，分钟级）
bash scripts/env.sh python scripts/build_qlib_crypto.py \
  --source ~/rdagent-crypto/chd_data --out ~/.qlib/qlib_data/crypto_hft
```

要点：**任何特征只能用 t 时刻及之前的数据**。mark_price 的 `funding_rate` 有结算时刻，
orderbook 的 `received_time` 与 `event_time` 不等（前者是采集侧时钟）——做因子时统一用
`event_time`，回测时统一右移一期。
