# 04 · 日常运行手册

## A. 每日流程（30~60 分钟）

```bash
cd /home/da/桌面/iflow/yukaCTA/rdagent-crypto

# 0) 环境体检（含真实模型请求）
bash scripts/env.sh python scripts/doctor.py --llm

# 1) 增量下载昨天数据
uvx cryptohftdata bulk --exchange hyperliquid_futures --data-type trades \
  --symbols XYZ:AAPL XYZ:NVDA BTCUSDT ETHUSDT --start $(date -d yesterday +%F) --end $(date +%F) \
  --dest ~/rdagent-crypto/chd_data

# 2) 重建 Qlib 库
bash scripts/env.sh python scripts/build_qlib_crypto.py \
  --source ~/rdagent-crypto/chd_data --out ~/.qlib/qlib_data/crypto_hft

# 3) 跑因子挖掘（上游真实 CLI，没有 --config）
bash scripts/env.sh rdagent fin_factor --loop-n 3 --all-duration 2h

# 4) 跑模型演进
bash scripts/env.sh rdagent fin_model --loop-n 3 --all-duration 3h

# 5) 复核（DeepSeek V4.1 Flash 当第二意见）
bash scripts/env.sh python scripts/review_gate.py \
  --in ~/rdagent-crypto/git_ignore_folder/factor_implementation_source_data/<最新实验>/report.md \
  --out ~/rdagent-crypto/logs/review/<日期>.json --strict
```

> 上游 CLI 的真实参数：`rdagent fin_factor [path] --step-n --loop-n --all-duration --checkout/--no-checkout`。
> 教程里写的 `rdagent fin_factor --config xxx.yaml` **不存在**。

## B. 联合优化（RD-Agent(Q)）

因子和模型一起迭代，最贴近你要的"策略研发工作流"：

```bash
bash scripts/env.sh rdagent fin_quant --loop-n 5 --all-duration 4h
```

参数走 `env/00-common.env`：`QLIB_QUANT_EVOLVING_N`、`QLIB_QUANT_TRAIN_START` 等，
`QLIB_QUANT_ACTION_SELECTION=bandit`（用 bandit 决定先改因子还是先改模型）。

## C. 看结果

```bash
# 实时看板（需要 streamlit，rdagent 依赖已带）
bash scripts/env.sh rdagent ui --port 19899 --log-dir ~/rdagent-crypto/logs

# 只看日志
tail -f ~/rdagent-crypto/logs/*.log
```

产物位置：`FACTOR_CoSTEER_DATA_FOLDER`（因子代码 + 回测结果 `qlib_res.csv`、`ret.parquet`）、
`MODEL_CoSTEER_DATA_FOLDER`（模型代码 + 预测信号）。

## D. 复核门禁（把 DeepSeek 用在刀刃上）

`scripts/review_gate.py` 把材料丢给 DeepSeek V4.1 Flash，要求它输出结构化 JSON：
数据泄漏 / 前视偏差 / 成本假设 / 样本稳健性 / 过拟合 / 可复现性 六个维度 + 严重度列表。

```bash
bash scripts/env.sh python scripts/review_gate.py --in <材料.md> --strict
# 退出码 0=pass / 2=需返工 / 1=调用失败
```

用法上把它当**闸门**：verdict 不是 pass，就别进下一步回测。
让它当**讨论对手**：把 RD-Agent 的假设和它的质疑一起喂回给主模型，让 MiniMax 重新改。

## E. 交叉验证对照组（不同厂商模型跑同一套）

```bash
REVIEW_MODEL=deepseek-flash bash scripts/env.sh \
  env CHAT_MODEL=openai/deepseek-flash \
      OPENAI_API_BASE=https://api.deepseek.com OPENAI_API_KEY=$DEEPSEEK_API_KEY \
      rdagent fin_factor --loop-n 3
```

同一份数据、同一个场景切分，两个厂商的模型各跑一遍：结论一致的部分才可信。

## F. 研究阶段的验收自检

- [ ] 回测含**手续费 + 滑点 + 资金费**（HIP-3 各 dex 费率不同，见 `configs/crypto/risk.yaml`）
- [ ] 样本内/样本外 + 滚动窗口 + 蒙特卡洛（教程章节 4 的风控/归因脚本可复用）
- [ ] 容量：策略容量 vs 该标的日成交额占比（HIP-3 新 dex 流动性很薄）
- [ ] 复核门禁 verdict = pass（`scripts/review_gate.py --strict`）
- [ ] 因子无前视偏差：`received_time` 与 `event_time` 口径统一，特征右移一期

## G. 故障速查

| 症状 | 多半是 | 处理 |
|---|---|---|
| 因子生成后回测报 `provider_uri` 找不到 | Qlib 库没建或路径错 | 检查 `~/.qlib/qlib_data/crypto_hft/instruments/all.txt` 是否存在 |
| 回测指标全是 NaN | 标的池与 all.txt 不匹配 | 对照 `qlib_csv/symbol_map.csv` |
| 模型返回 JSON 解析失败 | 模型返回了 `<think>` | `REASONING_THINK_RM=True`（已默认开） |
| 502/超时 | MiniMax 限流或上游抖动 | `MAX_RETRY`/`RETRY_WAIT_SECONDS` 调大，或换 `MiniMax-M3.1-Flash` |
| 因子结果不一致（两次跑） | `CHAT_TEMPERATURE` 太高 / 无缓存 | 温度 0.2 + `USE_CHAT_CACHE=True`（已默认） |
