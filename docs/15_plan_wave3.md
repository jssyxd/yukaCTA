# Wave 3 方案：yukaCTA 特征模板 × TradingView 开源策略 × Kaggle LightGBM × Bybit 1h / Nautilus

状态：**方案已按评审意见修订；数据/工具/策略抓取等不依赖用户决策的部分已落地，训练与 K 线策略执行仍待用户确认 Gate 0**。

> 本方案已由 3 个只读 reviewer 从量化统计、工程/数据/Kaggle/Herdr、策略/特征三个视角评审；P0 级意见已吸收进正文，评审摘要见 §11。

## 0.1 本轮已处理的评审问题（2026-12-22）

- TradingView 抓取：已实现 `tools/fetch_tradingview.py` 并保存到 `strategies/tradingview/<slug>/`。共 9 个候选：6 个源码公开可取得并各保存一个 `.pine` + `meta.json`（BTC 4h Volume Breakout、Market Regime Transition Map、Bitcoin Momentum Strategy、Smart Trend Candles、Stair Reversal Ladder、BTC Mean Reversion RSI+Bollinger）；另 3 个页面虽公开但源码受保护（AG BTC Momentum-48、Crypto Momentum Rotation、BTC Volatility Aligned Momentum Engine），Pine Facade 返回 401 / `has_access=false`，已记录不可得证据，不绕过权限。用户提供的候选 #2 与已抓取的 BTC 4h Volume Breakout 为同一脚本，未重复建目录。
- 数据：1h 已补到 43,843 行/标的（2021-12-21 20:00 ～ 2026-12-22 14:00 bar-open），4h 已补到 10,960 行/标的（2021-12-21 20:00 ～ 2026-12-22 08:00 bar-open）；已新增 `src/yuka/data.py::load_governed_bars`（bar-close 索引、funding/OI 对齐、只允许已完成 bar）；`tools/lookahead_guard.py` 默认改为治理湖来源；`tools/check_data_contract.py` 对 1h+4h 运行通过（4 标的 0 gaps；4h 与 1h roll-up OHLC 完全一致，早期 volume 最大差 0.28%；SOL 保留 2h funding 间隔，ETH 0 值 OI 已剔除）。
- funding/OI：`tools/update_bybit_aux.py` 已补齐到 2026-12-22（funding 4 标的到 08:00 UTC，OI 到 15:00 UTC），不再截断在 2026-12-13。
- Kaggle：SSLEOFError/认证问题定位为环境变量 `KAGGLE_API_TOKEN` 中的旧 token 覆盖了 `~/.kaggle/access_token`；已用用户新 token 更新文件并验证 `kaggle kernels list --mine` 可用（执行时需取消旧环境变量或导出新 token）。
- 秘密与 git：`可能用到的资源和可能用到的工作流.md` 已从 git 索引移除并加入 `.gitignore`；历史提交仍含旧 token，必须轮换三组凭据。
- trial ledger：`tools/trial_ledger.py` 已支持 failed/timeout 无指标行（`status`、`error`、kernel slug/version 等），新增测试通过。
- split/purge：新增 `tools/split_guard.py` 与测试，按信息跨度 `execution_lag + max(horizon, holding, triple_barrier)` 加 embargo 建折/校验。
- D0/D1：用户已确认方案 B（12 个月 holdout，2025-12-20～2026-12-20；豁免“仅三窗口用于训练”）。
- 仍待处理：Kaggle 正式 kernel/dataset 烟测、Nautilus 适配与对账、策略 SPEC/移植、holdout 物理隔离实测、三组凭据轮换（必须由用户完成）。

## 0. 目标与最小改动

目标：把 `yukaCTA.txt` 的中国商品期货 60 分钟“学生模型”思路迁到加密永续合约，先用 BTC/ETH，遵守 `1.role-and-rules.txt`、`2.tools-and-frames.txt`、`3.data-timeframe.txt`、`6.output-requirements.txt` 的约束，产出可审计、可复现、能通过 Credal 审查的 1h CTA 研究结果。

最小改动路线：

1. 不再尝试把原 `yukaCTA` 权重直接搬到加密。Wave 1/2 已证明：85–93% 叶质量挂在 `F56`（品种 ID）后，`F57`（距离交割天数）无加密对应；净 Sharpe 为负，Credal 拒绝（见 `docs/12_STATUS.md`、`docs/13_wave2_crypto_native.md`）。保留可移植的**因果特征模板** `src/yuka/features.py` 与现成验证工具。
2. 本轮新增的不是“重写一套系统”，而是在现有 `src/yuka`、`tools/`、`qlib_workflow/`、`alphagpt/`、`rdagent/` 上增加四个面：
   - TradingView 开源策略收割、许可审查与因果移植；
   - 以 **Kaggle CLI** 为唯一正式训练入口的 LightGBM 滚动训练管线；
   - 以 **NautilusTrader** 为正式回测引擎的适配器，并与旧 `src/yuka/backtest.py` 做分层对账；
   - 每个优化轮次的 **Credal 审查 + 全局 trial ledger** 门禁。
3. 全部交付按“先冻结契约、再并行实现、最后单轮训练与审查”的顺序推进，不跳门禁。任何“无 edge / insufficient_evidence / Credal reject”都是可接受且必须如实报告的结果。

## 1. 需求收紧（/skill:sharpen）

- 专业做法还会多做一步：把“无 edge”当作可接受的正式结果，并在跑第一个候选前冻结 `n_trials`、数据窗口、成本模型、holdout 切分和统计功效要求，不让事后解释污染统计检验。
- 最原始材料：Bybit Linear 1h 原始/治理后 K 线（`/home/da/桌面/iflow/database`）、用户指定的 TradingView Pine 源码本身、`yukaCTA.txt` 原始公式与已解析的 `spec/yuka_model.json`。不先用二手结论或转述摘要。
- 具体方法与工具：NautilusTrader 回测、Kaggle CLI 上的 LightGBM、purged/embargo walk-forward、正则化/特征稳定性、SHAP 与分组消融、按月聚类 bootstrap、Deflated Sharpe / Credal 集合、look-ahead 截断证明、独立引擎对账、AlphaGPT / RD-Agent / qlib。
- 独立于“你或我”的对错证明：可重复运行的测试与 exit code、Nautilus 与旧引擎的分层对账、截断因果检查、预注册选择规则与全局 trial ledger、Credal 审查的负向测试（必须能拒绝注入泄漏/过拟合样例）。

## 2. 硬约束与待确认决策

### 2.1 已定硬约束

| 项 | 约束 |
|---|---|
| 训练入口 | LightGBM 正式训练只通过 **Kaggle CLI**（`kaggle` 2.2.4 已安装）。已定位并修复认证：环境变量 `KAGGLE_API_TOKEN` 里的旧 token 覆盖了 `~/.kaggle/access_token`；已用用户新 token 写入 `~/.kaggle/access_token` 并验证 `kaggle kernels list --mine` 返回真实列表。执行时需 `env -u KAGGLE_API_TOKEN` 或导出新 token；正式训练前仍需做 dataset+kernel 烟雾提交。 |
| 数据 | 训练与回测只用 Bybit 交易所 Linear 永续的 `1h` OHLCV；按 `3.data-timeframe.txt`，范围为 BTC/ETH/BNB/SOL 四标的，**禁止混用其它交易所 OHLCV**。BTC/ETH 为第一优先评估对象；BNB/SOL 仅作为允许的辅助标的，是否进池化训练必须由 selection_rule 明确，不得默认混入。 |
| 数据位置 | 以 `/home/da/桌面/iflow/database/03_governed_lake/v2_parquet_lake/crypto/bybit_perpetuals/<SYM>/1h/<SYM>_1h.parquet` 为唯一规范来源；旧 `data/`（Binance 主源）降级为历史参考，不得进入正式训练/回测。已新增 `load_governed_bars`（`src/yuka/data.py`，bar-close 索引、funding/OI 对齐、只允许已完成 bar），`tools/lookahead_guard.py` 默认来源已切换为 governed 并保留 `--source legacy` 兼容旧 Wave 2；`tools/check_data_contract.py` 已通过。 |
| 回测引擎 | **NautilusTrader** 为正式回测框架（本机已装 1.221.0）；策略必须写成 Nautilus Strategy 格式；遇卡点查官方文档。 |
| 因子挖掘 | AlphaGPT + RD-Agent + qlib（微软因子库）优先复用已有集成，不重复造轮子；工具优先从 `quantskills` / RD-Agent / qlib 选。 |
| 反过拟合 | 每轮策略优化必须通过 Credal 审查；未通过不得进入下一轮或成为 incumbent。审查通过定义为 verdict=`accept`；`accept_with_caution` 需人工复核，不得自动晋升。 |
| 输出 | 每个切片（标的 × fold × 窗口）必须给出 `6.output-requirements.txt` 六项：IS/OOS 指标、消融、蒙特卡洛（按月聚类 bootstrap 95% CI）、Credal 结论、优化版本说明、最终结论。 |
| 秘密 | Kaggle/HF/cryptohftdata token 只从环境或本地秘密文件读取，绝不写入 git、报告或 prompt。**已做**：`可能用到的资源和可能用到的工作流.md` 已 `git rm --cached` 并加入 `.gitignore`。**仍需用户**：轮换三组凭据（历史提交已含旧 token）；gatekeeper 需扫描跟踪历史与未跟踪文件。 |

### 2.2 待用户确认的决策项（Gate 0 阻断）

| ID | 问题 | 选项 / 说明 |
|---|---|---|
| **D0** | `3.data-timeframe.txt` 的“仅三窗口”与“最后 12 个月 holdout”不能同时满足。 | **用户已确认选 B（2026-12-22）**：sealed holdout = `2025-12-20T00:00Z` ～ `2026-12-20T00:00Z`（12 个月），训练/验证使用 `2021-12-21 20:00Z` 起的 Bybit 治理湖数据做 12–24 个月滚动/扩展窗口，所有切分用 `tools/split_guard.py` 验证 purge+embargo。三个窗口（2026-11-20～12-20、2026-09-20～11-20、2025-09-20～2026-09-20）改为 holdout 内分层评估/报告窗口，不再作为训练样本权重来源；这是对“仅允许三窗口用于训练”的显式豁免。 |
| **D1** | 三窗口如何“按权重加权”？ | **用户已确认按建议执行（2026-12-22）**：训练样本仅在非 holdout 上按相对验证起点的确定性衰减权重加权；公式冻结在 `spec/wave3/selection_rule.md`（半衰期 180 天、下限 0.25、每折均值归一化为 1）；验证/OOS/holdout 指标一律不加权；三窗口只用于 holdout 分层报告。 |
| **D2** | 资金费率 / OI 数据源与补采。 | **已做**：`tools/update_bybit_aux.py` 通过 Bybit V5 补齐 funding（4 标的到 2026-12-22 08:00 UTC）和 OI（到 2026-12-22 15:00 UTC）；已剔除 ETH 的 1 条 0 值 OI；SOL 保留 480 个 2h 结算间隔，加载与计费必须事件驱动。`data/MANIFEST.json` 仍是旧 Binance 主源语义，Wave 3 以治理湖 + 独立 aux summary 为准；覆盖不足特征按 fold 覆盖率门槛标 untested。 |
| **D3** | Credal Transformer 论文（arXiv 2510.12137）与现有 `src/yuka/credal.py` 的关系。 | **方案已交付（2026-12-22）**：映射写入 `spec/wave3/credal_review_v2.md`；保留 `credal.py` 为唯一 reviewer，不训练 CAM、不冒充论文复刻；新增 Beta/Dirichlet vacuity（`2/(a+b)`，实现于 v0.2.1）与 advisory `feature_drift`（PSI/KS，OOD 代理）；`test_credal.py` 39/39 通过，`--fail-on-reject` 对 overfit 返回 3。 |
| **D4** | TradingView 源码访问/许可。 | **已核实**：9 个候选中 6 个源码已保存（`strategies/tradingview/<slug>/<slug>.pine`），含用户新增的 Bitcoin Momentum、Smart Trend Candles、Stair Reversal Ladder、BTC Mean Reversion；另 3 个页面公开但源码受保护（Pine Facade 401 / `has_access=false`，其中 Crypto Momentum Rotation 有付费访问条款），已记录 `status=unavailable` 与证据。许可证禁止再分发时不在 git 提交 Pine 原文；初评置信度仅作排序线索，用 rubric 复评。 |
| **D5** | 明文 token 已进入 git 跟踪文件。 | **用户表态（2026-12-22）：轮换由用户在研究完毕后自行处理，不阻塞后续研究**。技术侧已完成：`git rm --cached` + `.gitignore`；Kaggle 新 token 已写入 `~/.kaggle/access_token`。用户处理后需清除历史里的旧 token 并更新环境变量 `KAGGLE_API_TOKEN`。 |

## 3. 数据契约

规范文件（本地已核实存在）：

```
/home/da/桌面/iflow/database/03_governed_lake/v2_parquet_lake/crypto/bybit_perpetuals/
  BTCUSDT/1h/BTCUSDT_1h.parquet
  ETHUSDT/1h/ETHUSDT_1h.parquet
  BNBUSDT/1h/BNBUSDT_1h.parquet
  SOLUSDT/1h/SOLUSDT_1h.parquet
  <SYM>/defects.json
```

已核实事实（2026-12-22 读盘）：

- 4 个标的的 1h parquet 已更新为 **43,843 行**，`timestamp`（int64 ms，bar-open）从 `2021-12-21 20:00 UTC` 到 `2026-12-22 14:00 UTC`（最后一根已完成 bar 收盘 `15:00 UTC`）；4h parquet 已更新为 **10,960 行**，从 `2021-12-21 20:00 UTC` 到 `2026-12-22 08:00 UTC`（最后一根已完成 bar 收盘 `12:00 UTC`）。更新工具：`tools/update_bybit_klines.py`。
- `03_governed_lake/v2_parquet_lake/reports/audit_report_bybit_linear_ohlcv.json`：整体 `PASS`，时间戳单调、去重、价格包络、正值、成交量非负、网格对齐均 0 违例；缺口保留不插值。执行时仍须由 `lake-audit` 逐标的复算 1h 行数、区间与 sha256。
- 治理层时间语义：`timestamp` 为 **左开时间**（bar open，UTC ms），列为 `timestamp, datetime, open, high, low, close, volume, quote_volume`。
- 旧 `data/` 是 Binance 主源、Bybit 交叉源，**不作为 Wave 3 正式数据**；旧 `data/_raw` 的 Bybit funding/OI 已通过 `tools/update_bybit_aux.py` 补齐（funding 到 2026-12-22 08:00 UTC，OI 到 2026-12-22 15:00 UTC），并剔除 ETH 的 1 条 0 值 OI；SOL 保留 480 个 2h funding 间隔。`reports/wave3/bybit_aux_update.json` 记录更新结果。
- 治理湖 loader 已实现为 `src/yuka/data.py::load_governed_bars`：`timestamp + timeframe` 转 bar-close 索引，附加 funding/OI，只返回已完成 bar；`tools/check_data_contract.py` 已对 4 标的 1h+4h 运行通过（1h 43,843 行、4h 10,960 行、0 gaps、OHLC 有效、4h roll-up 一致）。
- Nautilus 时间语义：`ts_event = open_ms`，`ts_init = open_ms + 3600s`（interval close），否则 bar 提前 1 小时可见；现有旧 loader 默认 index 为 bar-close，已在 governed loader 中显式适配。

数据契约要点（由 `lake-audit` 产出 `spec/wave3/data_contract.md`）：

1. 读入后统一 tz-aware UTC，明确 bar-open 与 bar-close（close = open + 1h），yuka 特征计算使用**已完成 bar 的 close 时间**；不得出现同一根 bar 既做特征又做成交。所有窗口边界用 ISO UTC 时间戳 + 半开区间 `[start, end)` 写死，并做边界 bar 归属测试。
2. 禁止对缺口做填充；保留真实缺口。所有特征/标签/信号按 UTC 时间戳对齐（不是按行号 shift），缺口处产生 NaN 并在规则中定义 drop/保留行为；多标的按 `(timestamp, symbol)` 对齐。
3. 数据检查脚本输出：每标的 1h/4h 行数（当前 43,843 / 10,960，按网格推导预期）、首尾 UTC、重复数、单调性、缺口数、OHLC 几何有效性、4h roll-up 一致性、sha256；测试入口退出码 0 才能进入后续。加载器强制读取治理湖（如 `YUKA_LAKE_DIR`）；若回退到旧 `data/` 或 Binance provenance 直接失败，并加 guard test。
4. funding / OI：对齐到同一 UTC 小时；funding 按实际结算时间事件驱动（可能 1h/2h/4h/8h，不硬编码）；OI 取小时内最后一个可用快照并保证 point-in-time（bar 收盘已知）；拒绝 0/负 OI。缺失值按 fold 覆盖率门槛处理（建议 <80% 覆盖的特征不进入该 fold 模型或单列 untested，不得静默填 0）。若区间覆盖不足，报告显式列为“未测试/覆盖不足”，不得用其它交易所 OHLCV 填空。
5. 特征列 `volume`（base volume）为 yuka 量能特征的默认列；`quote_volume` 仅用于横截面流动性/审计特征；两者不得互换或混用，在 data_contract 固定。
6. 数据集冻结与物理隔离：构建两个独立 artifact——(a) train/val dataset（物理剔除 holdout 行，上传 Kaggle）；(b) holdout dataset（单独保存，仅最终评估解锁一次）。`train.py` 启动时断言 dataset 最大时间戳 < holdout.start；holdout 评估写出前后哈希与 manifest。
7. 每个 fold 的 train/val/test 归属与 purge/embargo 作为 split artifact 生成并写入 manifest，`train.py` 启动时断言边界与标签跨度，失败非零退出。

## 4. 特征、标签与模型

### 4.1 特征分组

| 组 | 内容 | 来源 / 边界 |
|---|---|---|
| A. yuka 移植特征 | F0–F27 价格/动量/均值回归/通道/ATR/量能；F28–F55 日线序列、多日收益、波动率、OI/量比等；F58/F59 季节性。 | `src/yuka/features.py` 作为 F0–F59 的**唯一实现**；`src/yuka/ml/features.py` 只做拼接/派生，不复制公式。每轮在 selection_rule 冻结 `pid_mode / f57_mode / seasonal`（F57 有 5 个 mode；F58/F59 默认 `seasonal=False` 或仅诊断性保留，单独消融，防止重现 Wave 2 的日历月伪信号）。 |
| B. 加密替换/新增 | **禁止使用 symbol ID 当特征**（避免重演 F56 的品种特化）。默认逐标的建模或池化但只用横截面 rank/z-score 与市场共同因子；池化/逐标的与 BNB/SOL 角色在 selection_rule 中互斥选定。新增 funding rate、funding z-score、OI 变化、小时/星期效应、已实现波动率 regime；基差在核实 Bybit 指数/现货数据源与对齐规则前**不写入特征清单**。 | 新实现 `src/yuka/ml/features.py` |
| C. TradingView 策略特征 | 5 个候选策略经因果化后的连续分数/状态/过滤条件（见 §5）。 | 新实现 |
| D. 挖掘因子 | AlphaGPT / RD-Agent / qlib 生产并通过 trial ledger + Credal 的因子。 | 既有集成扩展 |

所有特征须在多个截断点做 `lookahead_guard`：UTC 日界/月界、缺口两侧、4h 窗口边界内部，以及每个交易日随机点；覆盖特征矩阵、标签、TV 信号与最终模型输入全链路。

### 4.2 标签

- 主标签：未来 `horizon` 根 1h K 线（按 UTC 时间戳对齐，缺口处 NaN）收益方向/幅度，默认 horizon ∈ {1, 4, 24}；最终 horizon 与阈值在预注册规则中选定，避免同时扫太多。
- 成本感知阈值：标签阈值按 ATR 或固定 bp 标注（规则写死），避免把不可交易噪声当正样本；分类三分类（跌/平/涨）或回归后阈值化由规则决定。
- 可选辅助：triple-barrier / meta-labeling 用于把 TradingView 规则信号作为主信号、LightGBM 学“是否执行/仓位大小”；必须先冻结 vertical barrier/最大持有 bars，并决定是否计入 trial。
- 标签因果测试：单独实现“label(t) 只依赖 t+1..t+H 且不越界”的测试；不能直接套用特征列的截断相等测试。

### 4.3 训练窗口、切分与 holdout 隔离

- 按 Gate 0 决定的 D0 写入 `spec/wave3/selection_rule.md`，冻结后才运行。若 Gate 0 选择 A（3 个月 holdout），必须在规则中写明这是对“12 个月 holdout”的显式豁免，并接受 Credal 可能返回 `insufficient_evidence`。
- 滚动/扩展训练：训练窗口 6–12 个月（用户另要求过去 12–24 个月滚动/扩展，按 D0 覆盖），验证窗口为训练尾部最后 1–2 个月用于选参，测试窗口为紧接其后的 1 个月；步长 2–4 周。
- **信息跨度与 purge/embargo**：对每个标签/策略冻结 $L = \text{execution lag (1)} + \max(\text{label horizon}, \text{triple-barrier 上限}, \text{实测最大持仓})$。所有边界（train/val、val/test、相邻 fold 的 test/train）强制间隔 ≥ L + embargo（默认 embargo 24 bars）；splitter 内置断言与单测，保证任意两集合不存在标签区间重叠。rolling test 窗口不得与 holdout 相交。
- 禁止使用当月 H1 同时训练 + 选参 + 评估；`oos_period.start` 必须晚于 `is_period.end` 且间隔由 reviewer 校验。
- 最终 holdout 物理隔离、打开一次，只做最终报告，不参与选参、特征筛选、重训触发判断；holdout 期间冻结模型。§8.3 的事件触发重训只适用于解锁后的 paper/live 监控，或明确排除 holdout 的并行监控流。
- 样本权重（D1）只作用于每个 fold 的训练样本，按当前 fold validation 起点计算确定性衰减；验证/OOS 指标不加权。

## 5. TradingView 开源策略收割与研究

### 5.1 候选清单（来自用户对话；初始置信度为会话内排序线索，不是证据，读源码后用 rubric 复评）

| # | 候选策略 | URL | 初评 /100 | 对应 yuka 特征 | Kaggle 训练中的候选角色 |
|---|---|---|---|---|---|
| 1 | Bitcoin Momentum Strategy (ZenAndTheArtOfTrading) | tradingview.com/script/Tce7SnL7-Bitcoin-Momentum-Strategy/ | 65 | HTF EMA + ATR 动态 ratchet trailing | **已抓取**（78 行，MPL-2.0） |
| 2 | BTC 4h Volume Breakout Momentum [ATR Trail] | tradingview.com/script/bdncbD5T-BTC-4h-Volume-Breakout-Momentum-ATR-Trail/ | 63 | F18/F19/F23/F27 量能/ATR/实体/冲击 | **已抓取**（209 行） |
| 3 | Smart Trend Candles Strategy | tradingview.com/script/30IluTI7-Smart-Trend-Candles-Strategy-tradewsamet-X-PineIndicators/ | 58 | ATR 自适应趋势翻转 + 无效化止损 | **已抓取**（492 行，MPL-2.0） |
| 4 | Stair Reversal Ladder Strategy | tradingview.com/script/iyNAS66o-Stair-Reversal-Ladder-Strategy-BullByte-X-PineIndicators/ | 55 | ATR ladder、动量衰竭转向 | **已抓取**（521 行，MPL-2.0） |
| 5 | BTC Mean Reversion - RSI + Bollinger | tradingview.com/script/95JBkzXV-BTC-Mean-Reversion-RSI-Bollinger/ | 48 | RSI + BB 均值回归 baseline | **已抓取**（55 行，open source） |
| 6 | Market Regime Transition Map Strategy | tradingview.com/script/sC964a3T-Market-Regime-Transition-Map-Strategy-BOSWaves-PineIndicators/ | 68 | F15 路径效率、F16/F17 ATR、趋势 | regime 特征/过滤器；**已抓取**（470 行，MPL-2.0 头） |
| 7 | AG \| BTC Momentum-48 \| H1 v2 | in.tradingview.com/script/tzuBDghI-AG-BTC-Momentum-48-H1-v2/ | 63 | F0–F6 多尺度动量、ATR、RSI/BB 宽度 | 特征 / 信号；**源码受保护**（has_access=false，401） |
| 8 | Crypto Momentum Rotation Strategy | tradingview.com/script/lqVKZssy-Crypto-Momentum-Rotation-Strategy/ | 58 | 多标的动量、波动率调整排名 | 横截面特征（BNB/SOL 辅助）；**源码付费/受保护**（access=3，401） |
| 9 | BTC Volatility Aligned Momentum Engine | tradingview.com/script/K0LVfw5K-BTC-Volatility-Aligned-Momentum-Engine/ | 55 | 波动率对齐动量 + ATR 风险 | 特征 / 过滤；**源码受保护**（has_access=false，401） |

可计算 rubric（替代拍脑袋分数；每项 0/1/2 分并附证据）：源码完整可取得、许可允许研究/再分发、规则可因果实现、无外部非 Bybit 数据依赖、默认参数可直接复现、与 yuka 特征组映射清晰、在 1h 数据可执行、状态机/成交语义可表达。复评 <50/100 淘汰并保留记录。

### 5.2 本地目录与每策略研究卡

```
strategies/tradingview/
  README.md
  index.json                    # 5 条记录：id, title, url, license, status, confidence_rubric, source_sha256
  <slug>/
    <slug>.pine                 # 仅当源码公开可取得时保存；否则仅保留 meta.json 与不可得证据
    meta.json                   # url, author, license/terms, fetched_at, source_sha256, access_status, status
    SPEC.md                     # 见下；属于 strategy-ports 的独占路径（tv-fetch 不写）
    confidence.md               # rubric 逐项得分 + 贴合点/不支持点（由 strategy-ports 写）
```

每张研究卡（`SPEC.md`）必须回答：

1. **规则与状态机**：入场/出场/过滤/参数/时间框架/画线逻辑；明确区分“信号纯函数”和“状态机/成交语义”（`strategy.position_size`、挂单、跟踪止损、pyramiding、`process_orders_on_close`、intrabar stop/limit 优先级、同 bar 同时触发 stop 与 target 的假设）。规则基线必须走同一 Nautilus 引擎与成本模型。
2. **因果/重绘审计 checklist**：`request.security` / `security()`、`barmerge.lookahead_on`、HTF 表达式是否用 `[1]` 防重绘、`ta.pivothigh/pivotlow` 的右偏确认 offset、`varip`/intrabar、`calc_on_every_tick`、取当前未完成 HTF bar、`ta.vwap`/`ta.highest`、时区/会话过滤（`timezone`、session、dayofweek）、外部符号/数据引用、`%equity` 仓位语义归一化、滑点/佣金/`pyramiding`、默认参数是否冻结。逐条写结论/修复；无法在 Bybit 1h + 治理湖复现的依赖标 `unsupported`。
3. **翻译与测试**：Python 纯函数信号 + 合成 bar 序列测试向量（长/短/边界/缺口/4h 重采样）。4h 特征只能在 4h bar 收盘后的下一根 1h bar 起可见；`lookahead_guard` 增加 4h 窗口内部截断点证明。Pine 默认参数冻结；调参即计入 trial。
4. **yuka/加密映射**：上表对应关系 + F56/F57/F58/F59 处理 + 数据依赖说明，写进 `SPEC.md` 一节。
5. **Kaggle 模型训练用法**：预先冻结矩阵（5 策略 × 角色 {特征, meta-label 主信号过滤} × 固定参数 × fold 数），明确一次 kernel 内多少配置算 1 个 trial（多 fold 同一配置记 1 次 trial，写入规则），每个角色有自己的预注册配置与 trial 账本条目。无法取得的策略不进入矩阵。
6. **证据口径**：TradingView 页面自带回测数字只作参考，**不得进入报告/门禁**；所有表现数字必须在 Bybit 治理数据 + Nautilus 上重算，并与 buy-and-hold、turnover-matched null 对比。
7. **结论**：每策略给出 `accepted / rejected / unavailable`、独立基线结果、纳入 ML 后结果、原因；失败记录保留不删。

### 5.3 抓取与许可规则

- 仅抓公开开源脚本；不绕过邀请制/付费墙；若页面无源码权限，记录 `unavailable` 与证据（页面状态/时间）。
- 逐脚本记录 license；许可证不允许再分发时只在本地工作目录/临时处分析，不把源码提交到 git（只提交 URL/sha256/抓取时间/自写 SPEC）。
- 抓取使用既有技能/浏览器能力（`agent-reach` / 浏览器工具），保存原始源码、作者、许可、抓取时间；不抓取个人隐私或登录 Cookie 到仓库。

## 6. Kaggle CLI + LightGBM 训练契约

正式生产路径：

```
本地特征构建（python/pandas，治理湖 loader）
   └─ 生成 kaggle/dataset/ 下的 parquet + dataset-metadata.json（仅 train/val，物理剔除 holdout）
   └─ kaggle datasets create / version   （上传私有数据集版本，固定版本号）
   └─ kaggle kernels push                （提交训练 kernel；仅上传单个 code_file）
   └─ kaggle kernels status / output     （等待完成，按版本下载 artifacts）
   └─ 解析指标 → 写入 spec/wave3/rounds/<round>.json
```

约束与细节：

1. **W1 预检可执行性**：`kaggle-preflight` 已定位认证问题（旧环境变量 `KAGGLE_API_TOKEN` 覆盖 `~/.kaggle/access_token`），新 token 更新后 `kaggle kernels list --mine` 正常返回列表；正式训练前仍需在 `env -u KAGGLE_API_TOKEN` 或导出新 token 的环境下验证 `kaggle quota` 与 dataset+kernel 烟雾提交。若再次出现网络错误，记录证据并交 Gate 0 决定，不得静默改为本地训练。
2. **唯一正式训练入口**：`kaggle kernels push` 运行 `kaggle/kernel/train.py`。本地只做特征/标签构造、schema 校验和不含 LightGBM fit 的纯函数测试；禁止本地跑正式 LightGBM 训练/调参。本地烟雾验证只能用 `--dry-run` 在 fit 前退出或合成小样例；合成/烟雾运行在 ledger 中标记非评估，不接触评估区间。
3. Kernel 元数据最小完整字段（提交前按 Kaggle CLI 2.2.4 校验）：
   - `id`、`title`、`code_file`、`language: "python"`、`kernel_type: "script"`、`is_private: true`、`enable_internet: false`（数据随 dataset 上传）、`enable_gpu` 按需（默认 false）、`dataset_sources`（指定 `owner/slug/version`）、`competition_sources: []`、`kernel_sources: []`、`model_sources: []`。
   - `kaggle kernels push` 只上传单个 `code_file`；依赖的 `src/yuka/ml` 代码必须打包进 dataset 或做成单文件，并在 kernel 内校验 import 来源/版本。
4. Dataset 元数据：`id`、`title`、`licenses`（恰好一个）；上传时用 `-t`/`--keep-tabular` 或 `-r zip` 避免 CSV 转换/子目录丢失；`datasets version -m "<message>"`。每次训练记录 dataset slug+version、文件 sha256、行数、区间、git commit。
5. `train.py` 职责：
   - 启动断言：dataset 最大时间戳 < holdout.start；行数/sha256 与 manifest 一致；每个 fold 的 train/val/test 无标签重叠、purge/embargo 满足 L+E；特征列顺序/dtype 与推理契约一致；否则非零退出。
   - 固定版本与确定性：记录 `pip freeze`/Kaggle 镜像依赖版本，固定 `LightGBM/NumPy/Pandas` 版本（本机验证环境 pandas 2.3.3 / numpy 2.4.6 / lightgbm 4.7.0），设置 `deterministic=True`、seed、num_threads；同一配置重复运行一次核对模型/指标一致性或记录数值差异。
   - 按冻结 walk-forward 切分循环训练 LightGBM；参数空间在规则中限定；每个 fold 输出模型、feature list、metrics（IS/validation/test 分离）、特征重要性、SHAP；汇总 `/kaggle/working/results.json` 与模型文件。
   - 特征选择只能在训练 fold 内拟合或使用预注册固定清单，并计入 trial；不得用 OOS/holdout 选特征。最终“30–50 个稳定特征”只是报告目标，不是事后选择依据。
6. 输出校验：下载后检查文件存在、JSON schema、模型可被本地 LightGBM 4.7.0 加载、与本地推理的 golden prediction 一致（误差阈值固定）；失败计为失败 trial 并重跑（`n_trials` 只增不减）。
7. 凭据：使用 `~/.kaggle/kaggle.json` 或 `KAGGLE_USERNAME/KAGGLE_KEY` 环境变量；不得把用户文件中明文 token 写入 kernel、git 或本计划。
8. 配额与失败：记录 kernel slug、版本、运行时间、状态、错误；超时/失败也写入全局 trial ledger（schema 扩展支持 `status=failed|running`、null 指标、kernel slug/version/error，并有单测）。

## 7. NautilusTrader 回测契约

1. 数据层：治理湖 Bybit 1h parquet 构造 NautilusTrader Bar 数据，保持 `ts_event = open_ms`、`ts_init = open_ms + 3600s`（interval close）、`bar_execution=True`、L1 book/外部聚合设置；加载后做 bar 数/缺口对账。加 3-bar 测试证明 `on_bar(t)` 只见已完成 bar t，成交时间/价格与旧 `run_backtest` 的 `O[t+1]` 一致。
2. 策略层：`src/yuka/nautilus/strategy.py` 实现 `Strategy` 子类，`on_bar` 只读已完成 bar；信号产生于 bar t 收盘，订单在 t+1 开盘成交。ML 模型加载冻结 LightGBM 模型与特征顺序，特征计算调用 `src/yuka/ml/features.py` 的同一纯函数（增量/批量一致性测试）。
3. 执行路径：为“规则基线 / ML 直接信号 / ML meta-label 过滤”三种路径分别定义 Nautilus 契约与对账测试；旧引擎不支持的部分改为逐信号事件对账并记录豁免原因。仓位按规则归一化（含 vol-target 与 leverage 上限），明确每标的最小价格变动/数量步长/保证金 fixture。
4. 成本层：Bybit Linear 手续费（baseline taker 5.5 bps + slippage 2 bps one-way；同时保留旧 5+2 bps 口径做历史对比），按成交名义收取；资金费按 funding history 中**真实结算时间戳**事件驱动计费，不硬编码 00/08/16；成本阶梯 0.5×/1×/1.5×/2×/3× 必须输出。
5. 对账分两层：
   - (a) 单元 tape 测试：对齐 lot、关闭 vol overlay，验证成交时间/价格/手续费/资金费差异 ~1e-6；
   - (b) 完整策略对比：比较净收益、净 Sharpe、换手、交易次数、日均收益差；目标 Sharpe 差 ≤1e-3（或使用规则中冻结的合理容差），任何残差必须解释引擎差异（vol-target 连续名义 vs 量化手数、L1 合成盘口等）。旧引擎不作为最终结果来源。
6. 回测产出：walk-forward 各 fold 的 IS/validation/OOS 指标、聚合指标、子窗口收益、MC bootstrap（按月聚类，固定种子/重采样次数 95% CI）、消融、白帽测试；按标的 × fold × 窗口切片输出，格式匹配 `6.output-requirements.txt`。
7. 回测指标口径：Net Expectancy（扣费后）、PnL、Profit Factor、Sharpe / Calmar、Max Drawdown、胜率（仅诊断）、turnover、交易数、资金费成本、滑点成本。

## 8. 评估、门禁与持续改进

### 8.1 统计功效与验收门槛（写入 selection_rule 后冻结）

- **先做 power analysis**：按 D0 选定的 OOS 长度、`n_trials` 与 `credal.py` 的 `MIN_OOS_BARS_DEFAULT = 2190` 计算 MDE（例如 3 个月约 2,208 bars 只有约 3 个整月簇，置信区间极宽；12 个月约 8,760 bars 但仍受多试验 deflation 影响）。若门槛高于 MDE，不强行以固定 Sharpe 作为 pass/fail，而以 Credal verdict、DSR、MDE 与报告置信区间为准；样本不足时明确输出 `insufficient_evidence / 未判定`。
- 月度聚类 bootstrap 需预声明最小月簇数（建议 ≥24 个独立月簇用于正式结论，或至少 12–24 个；不足时同时报告 bar-level block bootstrap 并标注退化）；固定种子、固定重采样次数（如 5000）。

| 门槛 | 建议阈值（最终数值按 power analysis 冻结） |
|---|---|
| 样本外 Net Sharpe | 报告 MDE；目标 ≥1.2（stretch ≥1.8），不得在 OOS 不足时强行当硬门槛 |
| Deflated Sharpe / Credal | 按 `spec/credal_review_contract.md`：DSR ≥0.95 且 adjusted p ≤0.05；verdict=`accept` 才通过（`accept_with_caution` 人工复核；`reject` 阻断；`insufficient_evidence` 如实报告） |
| Credal 下界 | `credal_sharpe_lower > 0`（且 S_worst > 0） |
| Max Drawdown | 单品种 ≤ 15%（硬上限 20%） |
| Profit Factor | ≥ 1.4 |
| 交易频率 | 不能低到只有极少数交易；每月若干次以上，turnover 合理 |
| 特征稳定性 | 相邻训练选择频率 / bootstrapped Jaccard 与 fold 间方差综合报告；不用“Top20 重叠 ≥60%”单独当门禁 |
| 成本敏感性 | 1.5×/2× 成本下仍不崩；成本假设公开 |
| 稳健性 | 子窗口多数盈利；市场中性 alpha 对 turnover-matched null 显著；月度聚类 bootstrap 95% CI 下界 > 0（或注明功效不足） |
| 审查 | Credal verdict = `accept`；reject 不得进入下一轮/不得成为 incumbent |

### 8.2 必须做的诊断

- **消融**：按特征组（动量 / 均值回归 / 通道 / ATR 结构 / 量能 / 日线序列 / funding+OI / TradingView 策略特征 / 挖掘因子）逐组移除，记录 OOS 指标下降幅度 + 按月聚类 bootstrap CI + 预注册最小材料性阈值。
- **替换方案消融**：单列 `pid_mode`、`f57_mode`（funding / month_end / fixed 等各 mode vs baseline）、`seasonal=False`、F58/F59 单独报告的消融，防止替换项制造噪声。
- **逐策略消融**：leave-one-strategy-out；每策略独立特征/仅 meta-label 的结果分别报告，并配 ΔSharpe 的 bootstrap CI。
- **标签/权重/成本敏感性**：horizon（1/4/24）、标签阈值定义、D1 权重方案、成本假设作为预注册对照纳入消融。
- **特征分析**：LightGBM gain/split importance + SHAP；不同 regime（牛/熊/震荡，按波动率/趋势定义）排名稳定性；相关性矩阵 + VIF 去冗余。**所有重要性/VIF/特征选择只在每个 fold 的训练折计算**，OOS 只做冻结模型解释；用 bootstrapped 选择频率/Jaccard 评估稳定性。最终压到 30–50 个稳定特征的过程必须计入 trial 计数。
- **蒙特卡洛**：按月聚类 bootstrap（固定种子、固定次数）95% CI；报告每个 cluster 数与退化情况。
- **白帽测试**：在多个截断点（UTC 日界/月界、缺口两侧、4h 窗口内部、随机交易日）对全链路运行 `lookahead_guard`；信号前移/后移注入、符号翻转 run-preserving null、特征置换、turnover sanity、暴露集中度、成本阶梯、子窗口稳定性。
- **Credal 负向测试**：每轮 gatekeeper 必须运行一次注入泄漏/过拟合样例，确认 `review_round.py --fail-on-reject` 能非零退出，并保存证据；否则审查器本身不可信。

### 8.3 全局 trial 账本与优化循环边界

- 建立**全局 append-only trial ledger**，按 dataset sha256 + symbol + window hash 索引；所有 wave/round/角色（特征 vs meta-label）/horizon/阈值/超参数/特征子集/消融选择都写入。
- `n_trials` 取跨 wave/round 并集；Wave 2 已在 BTCUSDT 上记录 348 + 14 + 1 = 363 个假设，Wave 3 必须显式继承并填写 `n_rounds_on_same_data` / `same_bars_reused_across_rounds`（若历史 trial Sharpe 缺失按保守 fallback 并注明）；不得把 Wave 3 当作“从零开始”。
- 每轮预注册固定整数上限（如候选数 ≤32、超参配置 ≤24、总 fit ≤某值），搜索脚本在超限时以退出码强制中止；AlphaGPT/RD-Agent/qlib 生成的候选也必须先登记后评估，且只在训练/验证 fold 评估，禁止通过 OOS 反馈筛选。
- 固定最大轮数（建议 5 轮）与 hypothesis budget；所有失败/超时/重跑都计入 trial。
- 训练时机与触发条件：
  - 固定周期：每 2 周或每月滚动重训一次（按 D0 确定）。
  - 事件触发（任一满足则重训，仅作用于非 holdout 监控流或 holdout 解锁后的 paper/live）：最近 30 天 OOS Sharpe 跌破 0.5；连续回撤超过历史最大回撤 70%；特征分布漂移（PSI > 0.2 或 KS 显著）；市场 regime 切换（波动率/趋势强度突变）；新币种加入或流动性/资金费率结构明显变化。
  - 训练方式：Kaggle CLI 推新 dataset version + kernel，记录模型版本、feature list、指标、依赖版本；通过验证与 Credal 后才晋升 incumbent；失败自动回退上一版。

## 9. 多 Agent / Herdr 工作流设计

### 9.1 角色

- **Captain（本会话，pane `w2:p1`）**：拆解、冻结契约、调度、合并、最终裁决；不直接写业务代码（按 `herdr-swarm` / `herdr-dispatch`）。
- **Gatekeeper / 监工 Agent**：独立只读审计角色，按门禁检查交付物并写审计报告，拥有**否决权**；不派发、不实现、不改代码。
- **Worker Agents**：每叶一个交付，写入路径互斥；仅靠文件与 captain 传递信息。
- **Human（用户）**：Gate 0 方案确认、D0–D5 决策与凭据轮换；最终结果验收。

### 9.2 Herdr 运行前提（已核实与待修复）

- `HERDR_ENV=1`，`herd-dispatch doctor` 返回 `ok: true`、captain pane `w2:p1`、herdr 可用、verbs 齐全。
- 可用 kind 包含 `omp`、`pi` 等。按 `.field-guide/README.md`：`pi` 与 `omp` 已认证；`codex` / `claude` 在本机未登录，不用。Worker 首选 `--kind omp`（与 captain 同源，无需猜测模型）；若用 `pi` 先 `python3 .../herd-dispatch models --kind pi` 并传 `--model`。
- 仓库在 CIFS 上不支持 symlink，venv 不放仓库内；Python 用 `/home/da/.local/bin/python`（已验证 Python 3.11.14 / pandas 2.3.3 / numpy 2.4.6 / lightgbm 4.7.0；Nautilus 1.221.0 已安装）。`.field-guide` 中旧 `/home/da/.cache/venvs/yuka/bin/python` 路径已不存在，执行前追加 dated correction。
- **派发前清理**：当前 `docs/15_plan_wave3.md`、`1.role-and-rules.txt` 等为未跟踪文件，`herd-dispatch --worktree` 从 HEAD 建 worktree，worker 看不到它们；必须先提交冻结的 PR1 契约文件（并移除含 token 文件），brief 中给主树绝对路径供只读引用；`rdagent/` 存在未提交修改，`factor-loop` 动 `rdagent/**` 前须由用户决定保留/提交/避开，避免覆盖用户改动。
- 实施型 worker 一律 `--worktree`；只读审计可共享主树。合并串行，同一时间不合并两个 worker。re-dispatch 前明确 worktree reset/cleanup 规则。

### 9.3 工作流命令模板（方案通过后执行）

```bash
D=/home/da/.agents/skills/herdr-dispatch/scripts/herd-dispatch

# 预检（只读）
python3 "$D" doctor

# 分发（以 tv-fetch 为例；message-file 内含完整 brief）
python3 "$D" assign --kind omp --role worker --name tv-fetch --worktree \
  --message-file .herd-dispatch/jobs/wave3-tv-fetch/input.md

# 同时监视多 worker
python3 "$D" watch --name tv-fetch --name lake-audit --name baseline-audit --name credal-spec --name kaggle-preflight --timeout 30000

# 收取 settled worker 的 deliverable（勿对 unconfirmed 重发）
python3 "$D" collect --name tv-fetch

# 交付并确认后关闭 worker pane（人类 pane 不受影响）
python3 "$D" stop --name tv-fetch --yes
```

- 每个 brief 第一行必须是：`Read skill://poteto-mode/worker.md before anything else.`（OMP 映射），并写明目标、owned paths、输入文件、验收命令、硬约束、禁止派发/禁止写他人文件、把 surprise 写进 deliverable。
- 监工 cadence：captain 用 `watch` 30–60s 轮询；发现 `blocked`/`unknown`/stalled 按 herdr-dispatch 规则 inspect，不自动重发 unconfirmed prompt；怀疑宿主机重启时检查 `uptime`/`ps`，再收尸/重启。
- 工作区状态文件：`.herd-swarm/decisions.md`（captain 只写）、`.herd-swarm/tree.md`、`.audit/wave3.tsv`（决策 trail，按 `show-me-your-work` 的 TSV 格式）、`.field-guide/`（surprises，append-only）。

### 9.4 Worker 名单与并行顺序（写入路径互斥）

| Job | Wave | 依赖 | 独占写入路径 | 交付物 | 验收 |
|---|---|---|---|---|---|
| `tv-fetch` | W1 | 无 | `strategies/tradingview/**`（仅原文/`meta.json`/`index.json`/`confidence.md`） | 5 策略源码或不可得记录、许可与复评表 | 5 条记录齐全；源码或不可得证据；无 secret；不提交禁止再分发源码 |
| `lake-audit` | W1 | 无 | `spec/wave3/data_contract.md`, `spec/wave3/dataset_manifest.json`, `tools/check_data_contract.py` | Bybit 1h 数据契约、覆盖率、funding/OI 可得性、检查脚本 | 脚本 exit 0；43,823 行/区间/缺口与治理报告一致；旧 `data/` 被 guard 拒绝 |
| `kaggle-preflight` | W1 | 无 | `reports/wave3/kaggle_preflight.md` | Kaggle CLI/auth/network/quota 探测结果与元数据模板 | 记录命令与输出；`SSLEOFError` 状态明确；不写凭据 |
| `baseline-audit` | W1 | 无 | `docs/16_wave3_gap_analysis.md` | 现有 `src/yuka`/tools 与 Nautilus/Kaggle 差距清单（file:line） | 只读不改代码；覆盖所有接口点 |
| `credal-spec` | W1 | 无 | `spec/wave3/credal_review_v2.md` | 论文 2510.12137 到现有 credal gate 的映射与增补字段 | 每项检查有对应实现位置或明确缺口 |
| `strategy-ports` | W2 | `tv-fetch` | `src/yuka/strategies/**`, `src/yuka/test_strategies.py`, `spec/wave3/strategies/*.md` | 5 策略因果规则/特征 + SPEC 实现说明 | 单测通过；`lookahead_guard` exit 0；5 个策略均有结论 |
| `ml-pipeline` | W2 | `lake-audit`, `baseline-audit`, `credal-spec`, `kaggle-preflight` | `src/yuka/ml/**`, `kaggle/**`（模板）, `tools/kaggle_run.py`, `tools/split_guard.py` | 治理湖 loader、特征矩阵、标签、purge/embargo split、Kaggle dataset/kernel 模板与 CLI 封装 | 本地纯函数测试通过；split 断言通过；Kaggle 烟雾提交成功；正式训练无本地 fit |
| `nautilus-adapter` | W2 | `lake-audit`, `baseline-audit` | `src/yuka/nautilus/**`, `tools/run_nautilus.py` | Nautilus 策略、Bybit wrangler、成本/资金费模型、两层对账工具 | bar-closing 测试、tape 对账、完整策略容差说明；因果检查通过 |
| `factor-loop` | W3 | `ml-pipeline`, 规则冻结 | `alphagpt/**`, `rdagent/**`, `qlib_workflow/**`（先解决主树 dirty 状态） | AlphaGPT/RD-Agent/qlib 接入统一 round record 与全局 trial ledger | round schema 校验通过；候选上限生效；Credal 可消费 |
| `trainer` | W3（每轮） | `ml-pipeline`, `strategy-ports`, 规则冻结 | `reports/wave3/<round>/kaggle/**` | Kaggle 训练结果、模型、指标、SHAP | kernel 完成；outputs 已下载并 schema 校验；golden prediction 一致 |
| `evaluator` | W3 | `trainer`, `nautilus-adapter` | `reports/wave3/<round>/backtest/**`, `spec/wave3/rounds/**` | Nautilus WF 回测、MC、消融、白帽、round record；holdout 单次解锁记录 | `6.output-requirements.txt` 全项齐全；切片输出；holdout hash manifest |
| `gatekeeper-w1` / `gatekeeper-w2` / `gatekeeper-w3` | 各波末 | 对应波交付物 | `reports/wave3/audit_<wave>.md`（只读其他路径） | 独立审计报告、Credal verdict、违规/风险清单、负向测试证据 | 逐项核对通过；否决项阻断；`BLOCKED: independent review` 如实记录 |
| `reporter` | W4 | 全部 | `docs/17_wave3_results.md`, `docs/12_STATUS.md` 更新 | 最终报告与状态 | 每条结论有 artifact/命令证据；含剩余过拟合风险 |

明确禁止：任何 worker 运行 `herd-dispatch`/`herdr agent start`/`pane split`；任何 worker 修改 `decisions.md`；并发写入路径重叠。`trainer` 不修改 `kaggle/**` 模板（只读取并写入自己 round 的报告目录）。

### 9.5 依赖与并行图

```mermaid
flowchart LR
  G0[Gate 0 用户确认 D0-D5] --> W1A[tv-fetch]
  G0 --> W1B[lake-audit]
  G0 --> W1C[baseline-audit]
  G0 --> W1D[credal-spec]
  G0 --> W1E[kaggle-preflight]
  W1A --> W2A[strategy-ports]
  W1B --> W2B[ml-pipeline]
  W1B --> W2C[nautilus-adapter]
  W1C --> W2B
  W1C --> W2C
  W1D --> W2B
  W1E --> W2B
  W2A --> W3T[trainer / Kaggle CLI]
  W2B --> W3T
  W2B --> W3F[factor-loop]
  W3T --> W3E[evaluator / Nautilus]
  W2C --> W3E
  W3F --> W3E
  W3E --> G1[gatekeeper 审计 + Credal]
  G1 -->|pass| W4[reporter]
  G1 -->|reject| W2B
  W4 --> G0B[Gate 0B 用户确认结果]
```

### 9.6 监工（Gatekeeper）检查清单

每次 wave 结束或每个 round 结束，向一个新的 gatekeeper worker 发送只读 brief，要求它：

1. 校验交付物存在、JSON schema 合法、对应测试/lint 命令退出码为 0；
2. 运行/核对 `tools/lookahead_guard.py`（含日/月界、缺口、4h 窗口截断），禁止仅看文件 mtime 或口头声称；
3. 检查数据来源：正式训练/回测只引用 Bybit governed lake，未混入 Binance/OKX OHLCV；检查上传 Kaggle dataset 是否物理剔除 holdout（断言 max timestamp < holdout.start）；holdout 前后哈希只用于**完整性校验**，不得声称能审计读取；
4. 检查全局 trial ledger：`n_trials` 与 ledger 行数/候选总数一致（含 Wave 2 继承的 363 及所有失败/超时/重跑），`n_rounds_on_same_data`/`same_bars_reused_across_rounds` 已填写；
5. 运行 Credal reviewer，输出 verdict JSON；列出所有 blocking reasons；运行一次负向测试（注入泄漏/过拟合 record 必须被拒且非零退出）；
6. 检查 git diff/跟踪历史/未跟踪文件无 token/秘密（含旧的已跟踪文件是否已清理）；无数据文件误入、worktree 路径未越权；
7. 检查 splitter 断言：train/val/test 与相邻 fold 的 purge/embargo 覆盖 L+E；rolling test 不与 holdout 相交；
8. 检查 worker 状态与 pane 交付后是否关闭；发现 `blocked`/`unknown`/stalled 报告 captain，不自行重发；
9. 写 `reports/wave3/audit_<wave>.md`，明确 `PASS / REJECT / BLOCKED`，并给出对下轮的具体 gate 条件。

Gatekeeper 是独立审计，不算“你或我自己的自审”；若无法派发独立 reviewer，按规则记为 `BLOCKED: independent review`，不得伪装通过。

## 10. 可验证单元（PR 切片）

每个切片结束必须有自己的验证，前一刀不绿不进入下一刀。

- [ ] **PR0 Gate 0 清理与契约**：轮换凭据、移除跟踪的 secret 文件、提交 `docs/15_plan_wave3.md` 与约束文件、冻结 D0–D5；验证：`git ls-files` 无 secret；规则 JSON 可解析；用户书面确认豁免项。
- [ ] **PR1 数据/审查契约**：`spec/wave3/data_contract.md`、`spec/wave3/selection_rule.md`、`spec/wave3/credal_review_v2.md`、`spec/wave3/dataset_manifest.json`；验证：链接可解析、规则可解析、power analysis 与 MDE 写入。
- [ ] **PR2 TradingView 收割**：`strategies/tradingview/**`；验证：`index.json` 5 条记录齐全，源码/不可得证据、许可、rubric 评分齐全；禁止再分发源码未入 git。
- [ ] **PR3 策略因果移植**：`src/yuka/strategies/**`、`src/yuka/test_strategies.py`、`spec/wave3/strategies/*.md`；验证：单测 + 多截断点 `lookahead_guard` exit 0 + 每个策略 SPEC/confidence 完成。
- [ ] **PR4 数据契约工具**：`tools/check_data_contract.py` + `tools/split_guard.py`；验证：脚本 exit 0，43,823 行/区间/缺口与治理报告一致，旧 `data/` 被拒，split 断言单测通过。
- [ ] **PR5 ML 管线 + Kaggle CLI**：`src/yuka/ml/**`、`kaggle/**`、`tools/kaggle_run.py`；验证：本地纯函数测试通过（不含 LightGBM fit）、Kaggle preflight/烟雾 kernel 成功并按版本下载结果、依赖版本与 golden parity 校验、global trial ledger 记录。
- [ ] **PR6 Nautilus 回测适配**：`src/yuka/nautilus/**`、`tools/run_nautilus.py`；验证：`ts_init` 3-bar 测试、tape 对账 ~1e-6、完整策略容差说明、成本/资金费口径测试、因果检查通过。
- [ ] **PR7 Round 1 预注册训练与回测**：`spec/wave3/rounds/round1.json`、`spec/wave3/trials/*.jsonl`、`reports/wave3/round1/**`；验证：Kaggle 训练完成、Nautilus WF 回测完成、holdout 未触碰、Credal verdict 与负向测试产出。
- [ ] **PR8 诊断与输出六项**：消融（含 F56/F57/F58/F59、逐策略）、SHAP、MC、白帽、特征稳定性；验证：`6.output-requirements.txt` 六项逐条对应 artifact（按切片），Credal 审查通过/或如实记录 reject/insufficient。
- [ ] **PR9 因子挖掘/优化循环**：`alphagpt/`、`rdagent/`、`qlib_workflow/` 与统一 round record；验证：schema 校验 + 全局 trial ledger + 候选上限 + Credal。
- [ ] **PR10 最终报告**：`docs/17_wave3_results.md`、`docs/12_STATUS.md`；验证：所有数字可回溯到报告/命令，无未验证声明；剩余过拟合风险与下一步建议。

## 11. 方案评审（多 Agent 讨论记录）

本轮用 3 个只读 reviewer 评审本方案，结论已并入正文：

| 视角 | 主要 P0 发现 | 本方案的吸收位置 |
|---|---|---|
| 量化/统计 | D0 选项 A 违反 12 个月 holdout 且三窗口权重落在 holdout；3 个月 holdout 统计功效不足（低于/接近 `MIN_OOS_BARS_DEFAULT=2190`，月簇约 3 个）；holdout 隔离仅靠流程/哈希不可执行；trial 账本未继承 Wave 2 的 363；purge/embargo 未覆盖 val/test、相邻 fold 和真实持仓期；Credal verdict 语义与 DSR 门槛未写清 | §2.2 D0/D1；§4.3；§8.1；§8.3；§9.6；§10 |
| 工程/数据/Kaggle/Herdr | Nautilus `ts_event`/`ts_init` 必须为 close；完整策略 ≤1e-4 Sharpe 对账目标不可达需分层容差；token 文件已被 git 跟踪；Kaggle 网络 `SSLEOFError` 与元数据不完整；holdout 通过 Kaggle dataset 泄漏；`src/yuka/data.py`/`lookahead_guard.py` 默认读旧 Binance 数据；governed lake 实际 43,823 行；funding/OI 截断到 12-12/13、SOL 有 2h 间隔；worktree 看不到未跟踪契约文件；worker 路径冲突；ledger 不能记录失败 kernel | §2.1；§2.2 D5；§3；§6；§7；§9.2；§9.4；§9.6 |
| 策略/特征 | 不应默认用 A 且需用户书面豁免；门槛与 MDE 不匹配；禁止 symbol ID 替代 F56；必须冻结 F57 mode/F58/F59 并以 `features.py` 为唯一实现；`volume` vs `quote_volume` 未定；funding/OI 覆盖率与 point-in-time 未定；TV 许可/再分发；纯函数无法表达策略状态机；缺少 repaint/lookahead 强制 checklist 与 4h 重采样窗口内前视；TV 页面回测数字不能当证据；特征选择/SHAP/VIF 的泄漏与 trial 计数 | §3；§4.1–§4.3；§5；§8.2；§8.3 |

评审完整摘要与逐条处理见 `reports/wave3/plan_review.md`。未完成 Gate 0 与上述契约冻结前，不进入 W1。

## 12. 风险与未决项

- **D0 已用户确认采用方案 B**；后续以 `2025-12-20T00:00Z` ～ `2026-12-20T00:00Z` 为 sealed holdout。
- **凭据已出现在 git 历史**；已移除跟踪文件并更新 Kaggle access token；用户确认在研究完毕后自行轮换三组凭据（研究阶段不阻塞，但发布/长期使用前必须完成）。
- Bybit 治理数据现覆盖 1h 43,843 行（到 2026-12-22 14:00 bar open）、4h 10,960 行（到 2026-12-22 08:00 bar open）；D0 选 B 可满足 12 个月 holdout。
- funding/OI 已补齐到 2026-12-22；SOL 仍存在 2h 结算间隔，ETH 0 值 OI 已剔除；计费/特征必须按真实事件时间处理。
- Kaggle 认证已定位并修复（旧环境变量 token 覆盖 access_token）；正式训练前仍需烟雾提交并确保命令不读到旧 `KAGGLE_API_TOKEN`。
- TradingView 5 个候选中 2 个源码已抓取，3 个源码受保护（401/has_access=false）；仅存元数据与证据，不绕过访问控制，许可禁止再分发时不提交源码。
- Credal Transformer 论文与现有 `src/yuka/credal.py` 的差异由 `credal-spec` 先核对。
- 现有仓库有未提交的 `rdagent/` 修改和未跟踪的约束/计划文件；worktree 派发前须处理，避免覆盖用户改动或 worker 看不到契约。
- CIFS 不支持 symlink；venv/临时目录放 ext4；worktree 合并由 captain 串行执行。
- 既有 `data/` 与 `可能用到的资源和可能用到的工作流.md` 含旧数据/明文凭据，不得作为新训练输入或提交物。

## 13. Gate 0 确认清单（等用户）

- [x] 确认 D0（用户确认方案 B：12 个月 holdout 2025-12-20～2026-12-20，豁免“仅三窗口用于训练”）。
- [x] 确认 D1 训练样本衰减权重公式与作用范围（已写入 `spec/wave3/selection_rule.md`）。
- [x] D2 funding/OI 已用 Bybit V5 补齐，SOP 写入 `tools/update_bybit_aux.py`。
- [x] D3 Credal 映射方案已写入 `spec/wave3/credal_review_v2.md` 并实现 vacuity + `feature_drift`。
- [x] D4 TradingView 6 个开源源码已抓取（含用户新增 4 个公开替代），3 个受限证据已记录。
- [x] D5 用户确认：三组凭据轮换由用户在研究完毕后自行处理，不阻塞研究；已移除跟踪文件并更新 Kaggle token。
- [ ] 确认 W1 并行 worker 清单与 kind（默认 `omp`）。
- [ ] 批准后才启动 `lake-audit` / `baseline-audit` / `credal-spec` / `kaggle-preflight` 的后续执行（`tv-fetch` 与数据补齐已完成）。
