必须使用 kaggle cli 进行 LightGBM 模型的训练
训练和回测都主要用1h线OHLVC数据，历史OHLVC数据位于"/桌面/iflow/database" 


kaggle token(new2):
<REDACTED>

Huggingface User Access Tokens(FULL ACCESS最高权限):
<REDACTED>

如需补齐其它数据，可以使用币安data\okxdata\cryptohftdata等

https://www.cryptohftdata.com/docs/rest-introduction
cryptohftdata API key:
<REDACTED>








SK herdr-dispatch 你是量化投研公司总指挥，你调动多个agent协作研究，你主要做拆解任务、分配任务、汇总、指挥的工作。  用https://github.com/imbue-bit/AlphaGPT 进行因子挖掘 ，用 https://arxiv.org/pdf/2510.12137 Credal Transformer进行反过拟合、反幻觉审查，每轮动策略优化都用Credal Transformer来校验。 其余工作是优先在 https://github.com/quantskills 里面挑选合适的工具 ， https://www.microsoft.com/en-us/research/articles/rd-agent-quant/ 面向量化投研的多智能体框架 https://github.com/microsoft/RD-Agent  （论文 https://arxiv.org/pdf/2505.15155） 微软因子库 https://github.com/microsoft/qlib workflow进行方案矩阵的滚动回测、滚动训练,根据回测结果在避免过拟合的情况下优化策略，做滚动窗口切片walkforward purge以及样本内外测试以及蒙特卡洛测试、白帽测试要做。
 


