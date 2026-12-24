# yukaCTA: 从中国商品期货学生模型到加密永续的迁移研究

把 `yukaCTA.txt` 的中国商品期货 60 分钟“学生模型”思路迁移到加密永续合约（BTCUSDT、ETHUSDT 先行），用可审计的因子、规则策略、LightGBM、NautilusTrader 回测、RD-Agent 因子循环和 Credal 反过拟合门禁做研究。

> 当前状态：Wave A/B/C/D、Wave 5/5b 与 Wave 6 已产出矩阵结果，但**没有任何切片通过 Credal 晋升门禁**。这是如实结果，不是失败。Holdout `[2025-12-20T00:00Z, 2026-12-20T00:00Z)` 仍未解锁。

> 通用逆向开发 SOP、严格规范、playbooks 与 agent skill 在 `reverse/`；Wave 4 长出样本滚动矩阵在 `reports/wave4/`。

## 1. 已完成的工程

### 1.1 数据治理层

- 数据源：`/home/da/桌面/iflow/database/03_governed_lake/v2_parquet_lake/crypto/bybit_perpetuals/`（Bybit linear perpetuals）。
- 1h：4 个标的各 43,843 行，`2021-12-21 20:00 UTC` 到 `2026-12-22 14:00 UTC` bar-open；4h：各 10,960 行。
- `src/yuka/data.py::load_governed_bars` 负责 bar-open → bar-close 索引、只返回已完成 bar、funding 按真实结算时间事件驱动、OI 取 bar 内最后有效快照。
- funding/OI 通过 `tools/update_bybit_aux.py` 补齐到 2026-12-22；SOL 保留 2h funding 结算间隔。
- 数据契约检查：`python3 tools/check_data_contract.py` → `DATA CONTRACT PASS (1h + 4h)`。报告在 `reports/wave3/data_contract.json`。
- 旧 `data/`（Binance 来源）不进入 Wave 3 模型训练；Kaggle 数据集物理剔除 holdout。

### 1.2 特征、标签与切分

- `src/yuka/features.py` 保留 `F0..F59` 特征模板，`src/yuka/ml/features.py` 提供 Wave 3 ML 特征矩阵。
- `src/yuka/ml/labels.py` 生成 forward return 标签（`H in {1, 4, 24}`）；标签区间与 purge/embargo 约束由 `tools/split_guard.py` 校验。
- D0：用户确认方案 B，holdout 为 2025-12-20 至 2026-12-20。
- D1：训练样本按相对 validation 起点半衰期 180 天、下限 0.25 衰减权重，验证/OOS/holdout 不加权。
- `kaggle/trainval_dataset/folds.json` 冻结 3 个 fold（12m train / 2m val / 1m test / gap 49 bars）。

### 1.3 TradingView 策略收割与移植

已保存到 `strategies/tradingview/<slug>/<slug>.pine`，一个策略一个文件夹一个脚本：

| 策略 | 来源 | 状态 |
|---|---|---|
| Bitcoin Momentum Strategy by ZenAndTheArtOfTrading | TradingView | 已抓取，MPL-2.0，78 行 |
| BTC 4h Volume Breakout Momentum [ATR Trail] by Algonney | TradingView | 已抓取，209 行 |
| Market Regime Transition Map Strategy | TradingView | 已抓取，MPL-2.0，470 行 |
| Smart Trend Candles Strategy | TradingView | 已抓取，MPL-2.0，492 行 |
| Stair Reversal Ladder Strategy | TradingView | 已抓取，MPL-2.0，521 行 |
| BTC Mean Reversion - RSI + Bollinger | TradingView | 已抓取，55 行 |
| AG BTC Momentum-48 H1 | TradingView | 页面公开但源码受保护，401/has_access=false |
| Crypto Momentum Rotation Strategy | TradingView | 页面公开但需付费订阅，401/has_access=false |
| BTC Volatility Aligned Momentum Engine | TradingView | 页面公开但源码受保护，401/has_access=false |

许可状态和不可得证据在 `strategies/tradingview/README.md` 与 `index.json`。移植实现位于 `src/yuka/strategies/`，SPEC 在 `spec/wave3/strategies/`。

### 1.4 Kaggle LightGBM 训练

- 数据集：`opclown1/yukacta-wave3-trainval`，70,038 行，train/val 物理剔除 holdout。
- Kernel：`opclown1/yukacta-wave3-train`，版本 5 COMPLETE。
- 3 个 fold 的测试命中率/相关系数：

| fold | test hit_rate | test pearson | val hit_rate | val pearson |
|---|---:|---:|---:|---:|
| 0 | 0.5250 | -0.0190 | 0.4319 | 0.0401 |
| 1 | 0.5549 | 0.0764 | 0.4767 | -0.1167 |
| 2 | 0.4840 | 0.1265 | 0.5532 | 0.1403 |

结果、模型和预测在 `reports/wave3/kaggle/run2/`。当前模型只是 `ret_h24` 探索基线，未做 validation-only 选参、4h 训练和 SHAP/消融，不能作为晋升依据。

### 1.5 NautilusTrader 回测与对账修复

- `src/yuka/nautilus/` 实现 bar wrangler、成本/资金费、策略适配器和矩阵执行。
- 修复：旧引擎按连续仓位比例免费再平衡，Nautilus 持有量化 base-asset 数量，两者在价格漂移时产生模型差异；新增独立 `src/yuka/nautilus/ledger.py` share-accounting 参考账本，Nautilus 对其对账达到数值一致。
- 修复后：
  - Wave A 30/30 切片 unit tape 通过，30/30 full-strategy 对账通过。
  - Wave C 36/36 切片重建对账通过。
  - legacy fraction engine 与 Nautilus 的差异仍保留在 `reconciliation.full_strategy.legacy_diffs` 中，不再冒充对账失败。

### 1.6 4h 多 fold 成本阶梯 + Credal 审查

`tools/run_wave3_4h_wave.py` 对 6 个规则策略 × BTC/ETH × 3 个冻结 fold 运行 36 个 4h 切片，输出 Nautilus 指标、0.5x–3x 成本阶梯和 `reports/wave3/rounds_4h/` 下的 Credal round records。

- 结果表：`reports/wave3/matrix/stage_table_wave_c.csv`。
- Credal verdicts：`reports/wave3/rounds_4h_verdicts.json` / `.md`。
- 36 个记录中 **22 reject、14 insufficient_evidence**；没有 `accept`。
- 主要原因：每个 fold 只有 179–180 根 4h bar，低于 Credal 默认的 2190 bar 样本门槛；同时 deflated Sharpe / Credal lower bound 未通过。30 天窗口、仅 1–17 笔交易，统计功效不足以支持晋升。
- 负向测试：`python3 tools/review_round.py --input spec/examples/overfit.json --fail-on-reject` 返回 exit 3，审查器本身有效。

### 1.7 Wave 4 长样本滚动矩阵（4h，6 folds，滚动重训）

`tools/run_wave4_rolling.py` 将 4h 研究从 3×30 天扩展到 6 个滚动 fold：270 天训练（1,620 bars）→ 45 天验证（270 bars）→ 120 天测试（720 bars），gap 49 bars；测试窗口为 half-open `[start, end)`，全部位于 holdout 之前。标的扩展为 BTC/ETH/BNB/SOL；6 个开源规则策略 + Kaggle 6-fold 滚动重训 LightGBM。

- 修复 4h 年化：`periods_per_year_for_timeframe("4h") = 2190`。此前 4h 使用 1h 常量 8760，Sharpe 被高估约 `sqrt(6) ≈ 2.45`；Wave D 全部使用正确年化，旧 Wave C 的绝对 Sharpe 不可直接与此对比。
- 修复信号变化率口径：Credal `signal_change_rate_per_bar` 使用 `mean(abs(diff(side)))`（名义换手单位），避免 -1→+1 被误报为 look-ahead。
- 结果表：`reports/wave4/matrix/stage_table_wave_d.csv`（168 行；167 ok，1 blowup；167/167 对账通过）。
- 观测：`reports/wave4/matrix/observation.md`；Credal：`reports/wave4/rounds/verdicts.json` / `.md`。
- Trial ledger：`spec/trials/wave4_4h.jsonl`（28 个 pooled strategy/asset trials，`n_trials_total=457`）。
- Kaggle：`opclown1/yukacta-wave4-4h-trainval` + `opclown1/yukacta-wave4-4h-train`，6 个 rolling model，结果在 `reports/wave4/kaggle/`。
- 28 个 pooled Credal verdict 全部 `reject`（均因 selection-bias / DSR / `S_worst <= 0`）；没有可晋升策略。
- 唯一 `blowup`：`yuka_lgbm__SOLUSDT__4h__ml_direct__fold_00`，SOL 上涨 66.6% 时模型持续做空，funding 后净权益为负，记录为 `status=blowup`，不静默丢弃。

### 1.8 RD-Agent 因子循环

RD-Agent 运行环境已安装到 `/home/da/.cache/venvs/rdagent`（uv + Python 3.11 + 最小依赖），并通过 `rdagent/env/conda-shim/conda` 适配本机无 conda 的情况。`rdagent/run_loop.sh` 自动加载 `rdagent-crypto (副本)/env/` 的 LLM/embedding/数据环境，并只读取 `2025-12-19T23:00:00Z` 之前的历史数据。

- 数据准备：`rdagent/src/yuka_rdagent/data_prep.py` 已改为使用 `load_governed_bars`，不再读旧 Binance `data/`。
- 当前限制：Google Gemini embedding 端点在本网络 TLS 被阻断，OpenRouter embedding 返回区域限制 403；RD-Agent 知识库 embedding 可通过 `YUKA_RDAGENT_LOCAL_EMBEDDING=1` 使用确定性本地哈希向量回退。该回退只影响知识检索，不改变因子评估。
- RD-Agent 已完成一轮真实循环（`iteration_001.json`）：提出并评估 `f_vwap_dev_24`、`f_vol_ratio_6_24`、`f_volume_z_24`，OOS Sharpe -4.75，IC 0.0089，反馈为不替换基线。运行证据在 `reports/wave3/rdagent/`（`iteration_001.json`、`state.json`、脱敏 `driver.log`、`summary.json`）；原始日志不进入仓库。

### 1.9 Wave 5 / 5b / 6 研究结果（2026-12-24）

- **数据**：新增 9 个 Bybit 永续标的（BTC/ETH/BNB/SOL/XRP/DOGE/ADA/LINK/AVAX）× 1h/4h/1d 的 pre-holdout 治理数据、funding/OI，严格排除 holdout；数据契约 `WAVE 5 DATA CONTRACT PASS`；Nautilus 1h/4h 对账通过，见 `reports/wave5/data/`、`reports/wave5/nautilus/`。
- **Wave 5 滚动矩阵**：1h 12 folds / 4h 9 folds，4 个原资产，6 个 TradingView 规则策略 + Kaggle LightGBM。1h 335/336、4h 250/252 切片有效且全部对账，3 个 SOL ML 爆仓；56 个 pooled Credal verdict 全部 reject。见 `reports/wave5/matrix/`。
- **Wave 5b 迁移**：新增 5 资产 XRP/DOGE/ADA/LINK/AVAX 上仅规则策略，1h 360/360、4h 270/270 全部对账；60 个 pooled 判决全部 reject。`btc-4h-volume-breakout` 在新资产上明显失效。见 `reports/wave5b/observation.md`。
- **Wave 6 优先级矩阵（9 资产）**：对 4 个优先级族做 validation-only 参数选择，并比较 `full` 与 `vol_target`。`market_regime_1h` 平均 point Sharpe 从 0.7539 提升到 0.8242（9/9 正，3/9 正 LCB）；`smart_trend_1h` 从 0.4708 提升到 0.8120（9/9 正，4/9 正 LCB），是提升最大的族；`smart_trend_4h` 基本持平，`market_regime_4h` 回退。vol_target 显著降低回撤（例如 1h market-regime 平均 maxDD -0.2385 → -0.0353），但不统一提升 Sharpe。72 个 pooled verdict 仍全部 reject；756 个 fold 切片全部 ok/reconciled，27 个 market-regime 4h 零交易 fold 保留可见。见 `reports/wave6/priority/observation.md`。
- **Wave 6 九资产 Kaggle ML**：通过 Kaggle CLI 重新训练 9 资产 1h/4h 数据集/核（`opclown1/yukacta-wave6-9assets-{1h,4h}-*`）；1h 105/105、4h 76/76 ok 对账，8 个 slice 爆仓（SOL/LINK/AVAX 等）；18 个 pooled 判决全部 reject，仅 1h SOL LCB +0.287、AVAX +0.105 为正。见 `reports/wave6/ml/observation.md`。
- **RD-Agent**：Wave 5 在 pre-holdout Bybit 1h 上产出 10 个 round records、50 个 trial，全部 Credal reject；修复了 feedback `KeyError`、OOS 选择标记与 secret redaction 等治理问题。见 `reports/wave5/rdagent/observation.md`。
### 1.10 会话记录

`docs/conversation.html` 是本项目 OMP session 的完整用户/助手对话导出（含工具调用摘要，省略思考块和原始工具输出），已脱敏，见 `tools/export_session_html.py`。

## 2. 目录结构

```text
yukaCTA/
├── src/yuka/                  # 数据、特征、回测、Credal、Nautilus、策略移植、ML
├── tools/                     # 数据更新、TradingView 抓取、Kaggle、矩阵、Credal CLI
├── strategies/tradingview/    # 每个策略一个目录 + 一个 .pine + meta.json
├── spec/wave3/                # 数据契约、选择规则、策略 SPEC、Credal 映射
├── kaggle/                    # dataset 构建脚本、kernel 模板、metadata
├── rdagent/                   # RD-Agent 桥接、scenario、conda shim
├── reports/wave3/             # Wave 3 矩阵 stage_table、Kaggle 输出、Credal verdict、round records
├── reports/wave4/             # Wave 4 长滚动 4h 矩阵、folds、Kaggle 6-fold、Credal verdict、观测
├── kaggle/wave4_4h/           # Wave 4 4h 数据集与 6-fold Kaggle kernel
├── reverse/                   # 通用逆向开发 SOP、SPEC、skill、references、playbooks、checklists
├── tools/rolling_splits.py    # 滚动 walk-forward fold 构建/校验
├── tools/build_wave4_dataset.py
├── tools/run_wave4_rolling.py
├── docs/                      # 设计、状态、会话 HTML、历史研究文档
├── alphagpt/                  # AlphaGPT 因子挖掘集成（既有）
└── qlib_workflow/             # Qlib 资产与 comparing tools（既有）
```

## 3. 复现命令

```bash
# 数据契约
python3 tools/check_data_contract.py
python3 tools/lookahead_guard.py

# Wave A（1h/4h 单窗口矩阵 + ML 预测回测）
python3 tools/run_wave3_matrix.py
python3 tools/run_wave3_ml_backtest.py

# Wave 4（4h 长出样本滚动 fold + 数据集）
python3 tools/build_wave4_dataset.py

# Wave 4 Kaggle 6-fold 滚动重训（需本机 Kaggle 凭据）
env -u KAGGLE_API_TOKEN kaggle datasets create -p kaggle/wave4_4h/dataset -t -r zip
env -u KAGGLE_API_TOKEN kaggle kernels push -p kaggle/wave4_4h/kernel
env -u KAGGLE_API_TOKEN kaggle kernels output opclown1/yukacta-wave4-4h-train -p reports/wave4/kaggle

# Wave 4 矩阵：规则策略 + LightGBM，成本阶梯 + Credal
python3 tools/run_wave4_rolling.py

# Wave C（4h 多 fold + 成本阶梯，旧 3-fold 设计）
python3 tools/run_wave3_4h_wave.py
python3 tools/review_round.py --batch reports/wave3/rounds_4h \
  --out reports/wave3/rounds_4h_verdicts.json \
  --report reports/wave3/rounds_4h_verdicts.md
python3 tools/apply_credal_verdicts.py \
  --stage-table reports/wave3/matrix/stage_table_wave_c.csv \
  --verdicts reports/wave3/rounds_4h_verdicts.json

# Nautilus 冒烟与对账
python3 src/yuka/test_nautilus.py

# RD-Agent（使用本地环境）
YUKA_RDAGENT_LOCAL_EMBEDDING=1 RDAGENT_VENV=/home/da/.cache/venvs/rdagent \
  bash rdagent/run_loop.sh --iterations 1 --skip-data-prep

# 导出会话 HTML
python3 tools/export_session_html.py \
  --session ~/.omp/agent/sessions/-桌面-iflow-yukaCTA/<session>.jsonl \
  --out docs/conversation.html
```

## 4. 验证状态

- `src/yuka/test_nautilus.py`：7/7 通过。
- `src/yuka/test_credal.py`：39/39 通过。
- `src/yuka/test_timeframe_annualization.py`：1h/4h/1d 年化与 ledger 回归通过。
- `tools/test_rolling_splits.py`：滚动 fold、gap、half-open 边界、holdout 检查通过。
- ML 测试：`src/yuka/ml/test_*.py` 配合 `pytest`（Wave 3 41 passed）。
- `tools/split_guard.py`、`tools/trial_ledger.py`、`tools/lookahead_guard.py` 测试通过。
- `tools/check_data_contract.py`：PASS。
- Wave 4 矩阵：168 切片，167 ok / 1 blowup，167/167 对账通过。
- Credal 负向测试：overfit 样例被拒绝，exit 3。

## 5. 矩阵结论（不下单建议）

- **4h 年化修正**：Wave C 的 4h Sharpe 使用 8760 年化，绝对数值被高估 `sqrt(6)`；Wave D 起使用 2190。旧 Wave C 数字仅保留为历史记录，不能与 Wave D 直接比大小。
- **Wave D 长滚动**：6 folds × 120 天测试，每个策略/标的 pooled OOS 4,320 bars（720 天）。28 个 pooled Credal verdict 全部 `reject`；最强的 raw pooled Sharpe 是 volume-breakout BNB +1.991、smart-trend BNB +1.524、stair-reversal BTC +1.507、smart-trend SOL +1.318，但 fold 范围跨负值，且 `S_worst` 为 -1.14 到 -2.67。
- **成本阶梯**：volume-breakout BNB 在 3x 成本下仍 +1.728，smart-trend BNB +1.292，stair-reversal BTC +1.266；但多重检验与稳定性门禁未通过，不能晋升。
- **LightGBM 4h**：6-fold 滚动重训测试 hit rate 0.417–0.555、pearson -0.105–+0.128；pooled Sharpe -0.751（BTC）、-0.580（ETH）、+0.371（BNB）、-0.454（SOL，5 folds；fold0 blowup）。当前无稳定优势。
- **所有切片均未通过 Credal 晋升门禁；holdout 未读；不要据此实盘。** 详见 `reports/wave4/matrix/observation.md`。Wave 5/6 结论见 `reports/wave5/matrix/observation.md`、`reports/wave6/priority/observation.md`、`reports/wave6/ml/observation.md`。

## 6. 之后待深入

1. **下一代 OOS 与统计功效**：Wave 4 已完成 6-fold/720 天 pooled OOS；下一步应报告 MDE，并在新资产/新 timeframe/未触碰 holdout 上做预注册验证，而不是继续在这 6 折上调参。
2. **交易程序架构**：把 `tools/run_wave4_rolling.py` 的 pooled Credal、cost ladder、round record 与 trial ledger 自动化串起来；每轮继承 `n_trials=457+`。
3. **Credal 反过拟合深化**：接入按月聚类 bootstrap、feature drift 记录、随机符号置换基线；所有调参进入全局 trial ledger，保持 `--fail-on-reject` 门禁。
4. **ML 模型改进**：`ml_direct`/`ml_meta` 双路径、validation-only 选参、SHAP/importance、F56/F57/F58/F59 与 funding/OI 消融；Kaggle dataset version 与 kernel 版本化；修复 ML 高换手与 SOL fold0 爆仓暴露的风险控制问题。
5. **策略融合**：把 Wave 4 raw 较强的 volume-breakout、smart-trend、stair-reversal 做低自由度组合/元标签，先做消融，不直接调参堆策略。
6. **RD-Agent 因子闭环**：修复 embedding 网络后切回真实 embedding；将 RD-Agent 因子候选接入 `src/yuka/backtest.py`、trial ledger 和 Credal round record，候选上限预注册。
7. **白帽与稳健性**：截断点 lookahead、4h 重采样前视、cost ladder、Monte Carlo、regime 稳定性、数据源切换压力测试。
8. **Credential 管理**：仓库不含密钥；本机 private env 在 `rdagent-crypto (副本)/env/90-local.env`，已 `.gitignore`。上线前请自行轮换所有曾出现在本地笔记里的 token。
9. **Holdout 解锁**：只有在候选冻结、manifest/哈希记录齐全、独立 gatekeeper 审核通过后，单次解锁 holdout 评估。
10. **通用逆向 SOP**：按 `reverse/README.md` 把新策略/新资产/新 timeframe 纳入同一矩阵与 Credal 门禁；不要跳过 `reverse/SPEC.md` 的硬约束。

## 7. 安全与免责声明

- 仓库不包含交易所私钥、API key、token 或私有 env 文件；`docs/conversation.html` 已脱敏。
- 本研究仅用于研究与回测验证，不是投资建议；加密永续有资金费率、滑点、爆仓和流动性风险。
