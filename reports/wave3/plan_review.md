# Wave 3 方案评审记录（多 Agent 只读评审）

日期：2026-12-22
评审对象：`docs/15_plan_wave3.md`（草稿）
评审方式：3 个独立只读 reviewer 并行评审，分别从量化统计、工程/数据/Kaggle/Nautilus/Herdr、TradingView 策略与特征三个视角提出意见；captain 吸收后更新方案。
范围：只评审方案，不执行数据拉取、策略抓取、训练或回测；未修改任何源代码。

## 1. 量化/统计视角（PlanReviewQuant）

结论：草稿在统计纪律上有阻断级缺口，不建议直接进入 Gate 0/W1。主要发现：

1. **P0 D0 自相矛盾**：草稿默认 A（3 个月 holdout）直接违反“最后 12 个月 holdout”，且 D1 两个近期高权重窗口全在 holdout 内，剩余 12 个月不足以同时满足 rolling train/val 与 purge/embargo。修复：D0 不设默认，列出不可同时满足的约束，要求用户书面豁免一条；量化上优先 12 个月 holdout + 更早历史训练（需豁免三窗口）。
2. **P0 统计功效不足**：3 个月约 2,208 bars，刚过 `credal.py` 的 `MIN_OOS_BARS_DEFAULT=2190`，月簇约 3 个，CI 退化；12 个月仍有 MDE 问题，不能用固定 Sharpe 1.2/1.8 当硬门槛。修复：先做 power analysis，把 MDE/最小月簇数写进规则；功效不足时输出 `insufficient_evidence/未判定`。
3. **P0 holdout 隔离不可执行**：事件触发重训会反复读取 holdout；完整 lake 上传 Kaggle 会暴露 holdout；哈希不能证明未被读取。修复：物理分离 train/val dataset 与 holdout dataset；train.py 断言最大时间戳 < holdout.start；holdout 只解锁一次并冻结模型；哈希仅称完整性校验。
4. **P0 trial 账本**：未继承 Wave 2 的 363 个假设；无全局 append-only ledger 与硬上限；特征压缩、消融、策略角色都算试验。修复：按 dataset sha256 + symbol + window 索引全局 ledger，`n_trials` 取跨轮并集，预注册整数上限并由工具强制中止。
5. **P1 purge/embargo 覆盖不全**：需覆盖 train/val、val/test、相邻 fold，并按 L = lag + max(horizon, triple-barrier, 实测最大持仓) 计算；需专门 label 因果测试。
6. **P1 Credal 语义**：verdict 有 `accept / accept_with_caution / reject / insufficient_evidence`，草稿“pass”不清晰；DSR 门槛需按合同写清（DSR ≥0.95 且 adjusted p ≤0.05 才 accept；`accept_with_caution` 不自动晋升）。

处理：已并入 `docs/15_plan_wave3.md` §2.2、§4.3、§8.1、§8.3、§9.6、§10。

## 2. 工程/数据/Kaggle/Herdr 视角（PlanReviewEngineering）

主要发现：

1. **P0 Nautilus 时间语义**：bar 必须 `ts_event=open_ms`、`ts_init=open_ms+1h`（interval close），否则提前 1 小时可见；需 3-bar 测试与旧引擎 `O[t+1]` 对账。
2. **P0 对账目标不可达**：完整策略 ≤1e-4 Sharpe 不现实（资金费不自动、滑点/手数/vol-target 差异）；改为两层：tape 单元测试 ~1e-6 + 完整策略有文档容差（如 Sharpe 差 ≤1e-3）并解释残差。
3. **P0 secret 已被 git 跟踪**：`可能用到的资源和可能用到的工作流.md` 含明文 token 且被跟踪，必须轮换 + 移出跟踪 + 扫描历史；gatekeeper 检查需升级。
4. **P0 Kaggle 预检/元数据**：评审探测到 `kaggle datasets/kernels list --mine` 的 `SSLEOFError`；认证为 legacy API key 且存在 `~/.kaggle/access_token`；kernel/dataset metadata 字段不全；`kernels push` 只上传单个 `code_file`，依赖模块需打包 dataset；dataset 版本需固定。修复：增加 `kaggle-preflight` W1 任务、完整元数据、版本固定、smoke 非评估运行。
5. **P0 holdout 泄漏与旧数据默认**：`src/yuka/data.py` 与 `tools/lookahead_guard.py` 默认指向旧 `data/`（Binance）；Kaggle dataset 完整上传暴露 holdout。修复：治理湖 loader + guard 拒绝旧数据；train/val 与 holdout 物理分离。
6. **P0 funding/OI 与行数**：治理湖 1h 实际 **43,823 行**（原计划写 43,824）；旧 `bybit_*` funding/OI 止于 2026-12-12/13；SOL funding 存在 480 个 2h 间隔；ETH OI 有 0 值；OI 是 1h 不是 5m。修复：D2 重采/补采 Bybit 数据、按真实结算时间事件驱动、拒绝 0/负 OI、精确写入 manifest。
7. **P1 派发/worktree**：当前规划/约束文件未跟踪且 `rdagent/` 有 dirty 修改；worktree 从 HEAD 建，worker 看不到未跟踪契约；需先提交 PR1 契约、处理 dirty 状态/秘密文件；`.field-guide` 旧 venv 路径失效，需追加更正。
8. **P1 路径冲突**：`tv-fetch` 与 `strategy-ports` 的 SPEC/confidence 归属重叠；`ml-pipeline` 与 `trainer` 的 `kaggle/**` 重叠；已拆清独占路径。
9. **P1 trial ledger 失败记录**：现有 `tools/trial_ledger.py` 不支持 failed/timeout 无指标行；需扩展 schema + 单测。
10. **P1 验收门禁缺失**：需显式命令/退出条件：Nautilus 单测与 tape 对账、Kaggle golden prediction parity、dataset 版本挂载校验、Credal 负向测试、holdout 非包含检查、多 fold round-record 映射、preflight（HERDR_ENV/Kaggle/auth/旧数据拒绝）。

处理：已并入 §2.1、§2.2 D2/D5、§3、§6、§7、§9.2、§9.4、§9.6、§10。

## 3. 策略/特征视角（PlanReviewStrategies）

主要发现：

1. **P0 不可同时满足的约束与功效**：同量化视角；D0 不应默认 A。
2. **P0 F56 重演 / F57-F59 配置未冻结**：不能用 symbol ID 替代 F56；默认禁止 symbol ID，池化/逐标的与 BNB/SOL 角色互斥；冻结 `pid_mode/f57_mode/seasonal`，F58/F59 默认 `seasonal=False` 或仅诊断；`src/yuka/features.py` 为 F0–F59 唯一实现。
3. **P0 TradingView 许可**：公开脚本不等于可再分发；license 不允许时只存 URL/sha256/抓取时间/自写 SPEC，不提交源码。
4. **P0 纯函数 vs 状态机**：TV 策略依赖 position_size/挂单/trailing/pyramiding/intrabar 优先级；需明确“信号纯函数 + Nautilus 状态机”的分层与状态迁移/优先级假设；规则基线走同一 Nautilus 成本模型。
5. **P0 repaint/lookahead checklist**：强制检查 `barmerge.lookahead_on`、HTF `[1]`、`ta.pivothigh/pivotlow` 右偏确认、`varip`、`calc_on_every_tick`、`request.security` 未完成 HTF bar、`ta.vwap/highest`；4h 特征在 4h 收盘后的下一根 1h 起才可见，并在 4h 窗口内部截断证明。
6. **P1 策略研究卡缺项**：时区/会话/dayofweek、外部符号、默认参数冻结（调参计 trial）、%equity 仓位归一化、滑点/佣金/pyramiding、不可复现依赖标 `unsupported`；TV 自带回测数字不得作为证据；置信度需可计算 rubric。
7. **P1 每策略训练矩阵/trial 计数**：需冻结 5 策略 × 角色 × 参数 × fold 矩阵，定义什么算 1 个 trial；特征选择/SHAP/VIF 只在训练折计算并计入 trial。
8. **P1 消融不完整**：增加 F56/F57/F58/F59 配置消融、逐策略 leave-one-out + bootstrap CI、horizon/权重/成本敏感性。
9. **P1 白帽截断点**：需覆盖 UTC 日/月界、缺口两侧、4h 窗口内部、随机交易日，覆盖特征/标签/TV 信号/模型输入全链路。
10. **P1 funding 间隔假设**：不同标的/历史时期可能 1h/2h/4h/8h，必须按真实结算时间计费；窗口边界精确到 UTC 时间戳/半开区间。

处理：已并入 §3、§4、§5、§6、§7、§8.2、§8.3、§10。

## 4. 结论

三份评审一致认为：方案的价值与流程框架可行，但上述 P0 必须在 Gate 0/W1 前处理：
- D0–D5 由用户确认（尤其 D0 窗口豁免与 D5 凭据轮换）；
- 冻结契约与恢复 secret 清理；
- 物理隔离 holdout、建立全局 trial ledger 和 split 断言；
- Kaggle 预检与 Nautilus 时间/对账契约修正。

处理完成后重新复核本文件与 `docs/15_plan_wave3.md`，再由用户 Gate 0 批准执行。
