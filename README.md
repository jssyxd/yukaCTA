# yukaCTA: 从中国商品期货学生模型到加密永续的迁移研究

把 `yukaCTA.txt` 的中国商品期货 60 分钟“学生模型”思路迁移到加密永续合约（BTCUSDT、ETHUSDT 先行），用可审计的因子、规则策略、LightGBM、NautilusTrader 回测、RD-Agent 因子循环和 Credal 反过拟合门禁做研究。

> 当前状态：Wave A/B/C 已产出矩阵结果，但**没有任何切片通过 Credal 晋升门禁**。这是如实结果，不是失败。Holdout `[2025-12-20T00:00Z, 2026-12-20T00:00Z)` 仍未解锁。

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

### 1.7 RD-Agent 因子循环

RD-Agent 运行环境已安装到 `/home/da/.cache/venvs/rdagent`（uv + Python 3.11 + 最小依赖），并通过 `rdagent/env/conda-shim/conda` 适配本机无 conda 的情况。`rdagent/run_loop.sh` 自动加载 `rdagent-crypto (副本)/env/` 的 LLM/embedding/数据环境，并只读取 `2025-12-19T23:00:00Z` 之前的历史数据。

- 数据准备：`rdagent/src/yuka_rdagent/data_prep.py` 已改为使用 `load_governed_bars`，不再读旧 Binance `data/`。
- 当前限制：Google Gemini embedding 端点在本网络 TLS 被阻断，OpenRouter embedding 返回区域限制 403；RD-Agent 知识库 embedding 可通过 `YUKA_RDAGENT_LOCAL_EMBEDDING=1` 使用确定性本地哈希向量回退。该回退只影响知识检索，不改变因子评估。
- RD-Agent 已完成一轮真实循环（`iteration_001.json`）：提出并评估 `f_vwap_dev_24`、`f_vol_ratio_6_24`、`f_volume_z_24`，OOS Sharpe -4.75，IC 0.0089，反馈为不替换基线。运行证据在 `reports/wave3/rdagent/`（`iteration_001.json`、`state.json`、脱敏 `driver.log`、`summary.json`）；原始日志不进入仓库。

### 1.8 会话记录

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
├── reports/wave3/             # 矩阵 stage_table、Kaggle 输出、Credal verdict、round records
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

# Wave C（4h 多 fold + 成本阶梯）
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
- ML 测试：`tests` 见 `src/yuka/ml/test_*.py`，配合 `pytest`。
- `tools/split_guard.py`、`tools/trial_ledger.py`、`tools/lookahead_guard.py` 测试通过。
- `tools/check_data_contract.py`：PASS。
- Credal 负向测试：overfit 样例被拒绝，exit 3。

## 5. 矩阵结论（不下单建议）

- Wave A 最新窗口：4h 较强的是 `btc-mean-reversion` 平均 Sharpe ~+2.93、`btc-4h-volume-breakout` ~+1.73、`market-regime` ~+1.90，但单窗口、少交易。
- Wave C 三 fold：4h `btc-4h-volume-breakout` BTC 平均 +6.65（-0.16 到 +12.52）、`btc-mean-reversion` BTC -6.33、`market-regime` BTC -0.01；波动极大，交易数 1–17。
- LightGBM `yuka_lgbm` 3 fold 测试 Sharpe 约 -4.90 到 +1.16，当前无稳定优势。
- **所有切片均未通过 Credal 晋升门禁；holdout 未读；不要据此实盘。**

## 6. 之后待深入

1. **延长 OOS 样本与 walk-forward**：4h fold 只有 30 天，下一步应使用更长的连续 OOS 窗口或扩展 fold 数，使 Credal 样本量达到统计功效要求；报告 MDE。
2. **滚动训练/滚动回测自动化**：把 `run_wave3_4h_wave.py` 扩展为按 `split_guard` 自动生成滚动 fold，训练、回测、round record、trial ledger 一体化；每轮继承 `n_trials=363+`。
3. **Credal 反过拟合深化**：接入按月聚类 bootstrap、cost break-even、subwindows、regime stats、feature drift；所有调参进入全局 trial ledger，保持 `--fail-on-reject` 门禁。
4. **ML 模型改进**：4h 数据集、`ml_direct`/`ml_meta` 双路径、validation-only 选参、SHAP/importance、F56/F57/F58/F59 与 funding/OI 消融；Kaggle dataset version 与 kernel 版本化。
5. **策略融合**：把 4h `btc-4h-volume-breakout`、`market-regime` 与 LightGBM meta-label 做低自由度组合，先做单品种/单参数消融，不直接调参堆策略。
6. **RD-Agent 因子闭环**：修复 embedding 网络后切回真实 embedding；将 RD-Agent 因子候选接入 `src/yuka/backtest.py`、trial ledger 和 Credal round record，候选上限预注册。
7. **白帽与稳健性**：截断点 lookahead、4h 重采样前视、cost ladder、Monte Carlo、regime 稳定性、数据源切换压力测试。
8. **Credential 管理**：仓库不含密钥；本机 private env 在 `rdagent-crypto (副本)/env/90-local.env`，已 `.gitignore`。上线前请自行轮换所有曾出现在本地笔记里的 token。
9. **Holdout 解锁**：只有在候选冻结、manifest/哈希记录齐全、独立 gatekeeper 审核通过后，单次解锁 holdout 评估。

## 7. 安全与免责声明

- 仓库不包含交易所私钥、API key、token 或私有 env 文件；`docs/conversation.html` 已脱敏。
- 本研究仅用于研究与回测验证，不是投资建议；加密永续有资金费率、滑点、爆仓和流动性风险。
